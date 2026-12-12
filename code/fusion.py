from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoTokenizer,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLImageProcessor,
)

from documents import View
from protocol import Protocol


@dataclass
class Batch:
    tokens: Tensor
    mask: Tensor
    endpoint: Tensor
    labels: Tensor
    site: Tensor
    target: Tensor
    pixels: Tensor | None
    grid: Tensor | None

    def device_copy(self, device: torch.device) -> "Batch":
        return Batch(
            self.tokens.to(device),
            self.mask.to(device),
            self.endpoint.to(device),
            self.labels.to(device),
            self.site.to(device),
            self.target.to(device),
            None if self.pixels is None else self.pixels.to(device),
            None if self.grid is None else self.grid.to(device),
        )


class Pack:
    def __init__(self, spec: Protocol) -> None:
        self.spec = spec
        fit = spec.engineering

        folder = Path(fit.weights)
        if not folder.is_dir():
            raise FileNotFoundError("Local Qwen2.5-VL weights required")
        self.config = Qwen2_5_VLConfig.from_pretrained(folder, local_files_only=True)
        self.processor = Qwen2VLImageProcessor.from_pretrained(
            folder, local_files_only=True
        )
        self.tokenizer: Any = AutoTokenizer.from_pretrained(
            folder, local_files_only=True
        )
        self.pad = int(self.tokenizer.pad_token_id)
        self.stop = int(self.tokenizer.eos_token_id)
        self.merge = int(self.config.vision_config.spatial_merge_size)

    def encode(self, s: str) -> list[int]:
        return list(self.tokenizer.encode(s, add_special_tokens=False))

    def __call__(self, views: list[View]) -> Batch:
        sequences = []
        ends = []
        targets = []
        images = [im for v in views for im in v.images]
        pixels = None
        grid = None
        if images:
            data = self.processor(images=images, do_resize=False, return_tensors="pt")
            pixels = data.pixel_values
            grid = data.image_grid_thw
        pointer = 0
        cfg = self.config
        for v in views:
            ids = self.encode(v.prose)
            for channel in v.channels:
                if grid is None or pointer >= len(grid):
                    raise ValueError("Missing image patches")
                count = int(grid[pointer].prod()) // (self.merge**2)
                pointer += 1
                ids.extend(self.encode("\n" + channel + " "))
                ids.append(cfg.vision_start_token_id)
                ids.extend([cfg.image_token_id] * count)
                ids.append(cfg.vision_end_token_id)
            ids.extend(self.encode("\nBurden:"))
            ends.append(len(ids) - 1)
            target = [-100] * len(ids)
            if self.spec.axes.note:
                note = self.encode(v.note) + [self.stop]
                ids.extend(note)
                target.extend(note)
            if len(ids) > self.spec.engineering.max_tokens:
                raise ValueError("Record exceeds configured context")
            sequences.append(torch.tensor(ids))
            targets.append(torch.tensor(target))
        if pointer != len(images):
            raise ValueError("Unmatched image")
        tokens = pad_sequence(sequences, batch_first=True, padding_value=self.pad)
        lengths = torch.tensor([len(s) for s in sequences])
        mask = torch.arange(tokens.size(1))[None, :] < lengths[:, None]
        labels = pad_sequence(targets, batch_first=True, padding_value=-100)
        return Batch(
            tokens,
            mask.long(),
            torch.tensor(ends),
            labels,
            torch.tensor([v.site for v in views]),
            torch.tensor([v.burden for v in views]),
            pixels,
            grid,
        )


def reverse(x: Tensor, scale: float) -> Tensor:
    return x.detach() + scale * (x.detach() - x)


class Cumulative(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.risk = nn.Linear(width, 1, bias=False)
        self.location = nn.Parameter(torch.zeros(()))
        self.gap = nn.Parameter(torch.ones(()))

    def cuts(self) -> Tensor:
        return torch.stack((self.location, self.location + F.softplus(self.gap) + 1e-5))

    def forward(self, x: Tensor) -> Tensor:
        score: Tensor = self.risk(x)
        return score - self.cuts()


def distribution(logits: Tensor) -> Tensor:
    if logits.size(-1) != 2:
        raise ValueError("Two cumulative logits required")
    a, b = logits.double().sigmoid().unbind(-1)
    return torch.stack((1 - a, a - b, b), -1).float()


def ordered_loss(logits: Tensor, target: Tensor) -> Tensor:
    a, b = logits.float().unbind(-1)
    middle = F.logsigmoid(a) + F.logsigmoid(-b) + torch.log(-torch.expm1(b - a))
    logp = torch.stack((F.logsigmoid(-a), middle, F.logsigmoid(b)), -1)
    return F.nll_loss(logp, target)


def class_objective(
    logits: Tensor, truth: Tensor, ordinal: bool
) -> tuple[Tensor, Tensor]:
    if ordinal:
        return ordered_loss(logits, truth), distribution(logits)
    binary = F.one_hot(truth, 3).float()
    marginal = logits.float().sigmoid()
    prob = marginal / marginal.sum(1, keepdim=True).clamp_min(1e-12)
    return F.binary_cross_entropy_with_logits(logits.float(), binary), prob


@dataclass
class Outcome:
    probability: Tensor
    burden: Tensor
    note: Tensor | None
    domain: Tensor | None
    total: Tensor


class NodalModel(nn.Module):
    def __init__(self, spec: Protocol) -> None:
        super().__init__()
        self.spec = spec
        f = spec.engineering
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            f.weights, local_files_only=True, dtype=torch.float32
        )
        width = base.config.text_config.hidden_size
        self.decoder = base.model
        if f.activation_recompute:
            self.decoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.head: nn.Module = (
            Cumulative(width) if spec.axes.ordinal else nn.Linear(width, 3)
        )
        self.writer = base.lm_head if spec.axes.note else None
        self.site = (
            nn.Linear(width, len(spec.paper.development))
            if spec.axes.adversary
            else None
        )
        if not spec.axes.images:
            self.decoder.visual.requires_grad_(False)

    def features(self, b: Batch) -> Tensor:
        result = self.decoder(
            input_ids=b.tokens,
            attention_mask=b.mask,
            pixel_values=b.pixels,
            image_grid_thw=b.grid,
            use_cache=False,
            return_dict=True,
        )
        hidden: Tensor = result.last_hidden_state
        return hidden

    def note_objective(self, h: Tensor, b: Batch) -> Tensor:
        if self.writer is None:
            raise ValueError("Note head disabled")
        labels = b.labels[:, 1:]
        keep = labels != -100
        states = h[:, :-1][keep]
        if not states.numel():
            raise ValueError("No note targets")
        logits = self.writer(states)
        return F.cross_entropy(logits.float(), labels[keep])

    def forward(self, b: Batch) -> Outcome:
        h = self.features(b)
        last = h[torch.arange(len(h), device=h.device), b.endpoint]
        with torch.autocast(device_type=h.device.type, enabled=False):
            logits = self.head(last.float())
            burden, prob = class_objective(logits, b.target, self.spec.axes.ordinal)
        total = burden
        note = None
        domain = None
        if self.training and self.writer is not None:
            note = self.note_objective(h, b)
            total = total + self.spec.engineering.note_weight * note
        if self.training and self.site is not None:
            features = reverse(last, self.spec.engineering.reversal)
            domain = F.cross_entropy(self.site(features).float(), b.site)
            total = total + domain
        return Outcome(prob, burden, note, domain, total)
