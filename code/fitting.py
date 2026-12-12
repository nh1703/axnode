from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence, cast

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from documents import Records, View
from fusion import Batch, NodalModel, Outcome, Pack
from protocol import Protocol
from registry import Encounter, atomic_json


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class Runtime:
    rank: int
    world: int
    device: torch.device

    @property
    def primary(self) -> bool:
        return self.rank == 0

    def gather(self, obj: Any) -> list[Any]:
        if self.world == 1:
            return [obj]
        result: list[Any] = [None] * self.world
        dist.all_gather_object(result, obj)
        return result

    def wrap(self, net: NodalModel) -> nn.Module:
        if self.world == 1:
            return net
        devices = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(
            net, device_ids=devices, find_unused_parameters=True
        )


@contextmanager
def runtime() -> Iterator[Runtime]:
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        yield Runtime(rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


def rng_record(device: torch.device) -> dict[str, Any]:
    numpy_state: Any = np.random.get_state()
    name, keys, ptr, flag, value = numpy_state
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), ptr, flag, value),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_random(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    name, keys, ptr, flag, value = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), ptr, flag, value))
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        if device.type != "cuda":
            raise ValueError("Resume on original accelerator type")
        torch.cuda.set_rng_state(state["cuda"], device)


def atomic_torch(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def cohort_digest(rows: Sequence[Encounter]) -> str:
    digest = hashlib.sha256()
    for case in rows:
        digest.update(json.dumps(asdict(case), sort_keys=True).encode())
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass
class Update:
    samples: int
    steps: int
    loss: float
    burden: float
    domain: float | None
    note: float | None
    gradient: float


class Totals:
    def __init__(self, device: torch.device) -> None:
        self.values = torch.zeros(9, device=device, dtype=torch.float64)

    def record(self, out: Outcome, n: int) -> None:
        self.values[0] += n
        self.values[1] += n * out.total.detach()
        self.values[2] += n * out.burden.detach()
        if out.domain is not None:
            self.values[3] += n * out.domain.detach()
            self.values[4] += n
        if out.note is not None:
            self.values[5] += n * out.note.detach()
            self.values[6] += n

    def finish_step(self, norm: Tensor) -> None:
        self.values[7] += norm.detach()
        self.values[8] += 1

    def summary(self, rt: Runtime) -> Update:
        if rt.world > 1:
            dist.all_reduce(self.values)
        n, total, burden, domain, sites, note, written, grad, steps = (
            self.values.tolist()
        )
        if not n or not steps:
            raise ValueError("Empty training epoch")
        return Update(
            int(n),
            int(steps / rt.world),
            total / n,
            burden / n,
            domain / sites if sites else None,
            note / written if written else None,
            grad / steps,
        )


class Trainer:
    def __init__(self, spec: Protocol, rt: Runtime, fold: int) -> None:
        self.spec = spec
        self.rt = rt
        self.seed = spec.engineering.seed + fold
        self.fold = fold
        self.epoch = 0
        self.history: list[Update] = []
        set_seed(self.seed)
        self.pack = Pack(spec)
        self.net = NodalModel(spec).to(rt.device)
        self.wrapped = rt.wrap(self.net)
        f = spec.engineering
        self.params = [p for p in self.net.parameters() if p.requires_grad]
        self.optim = torch.optim.AdamW(
            self.params, lr=f.learning_rate, weight_decay=f.weight_decay
        )
        set_seed(self.seed + rt.rank)

    def snapshot(self, path: Path, rows: list[Encounter]) -> None:
        states = self.rt.gather(rng_record(self.rt.device))
        if self.rt.primary:
            payload = {
                "model": self.net.state_dict(),
                "optimizer": self.optim.state_dict(),
                "epoch": self.epoch,
                "seed": self.seed,
                "fold": self.fold,
                "random": states,
                "protocol": self.spec.fingerprint(),
                "cohort": cohort_digest(rows),
                "history": [asdict(h) for h in self.history],
            }
            atomic_torch(path, payload)

    def restore(self, path: Path, rows: list[Encounter]) -> None:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (
            data["cohort"] != cohort_digest(rows)
            or data["protocol"] != self.spec.fingerprint()
        ):
            raise ValueError("Resume inputs changed")
        if (
            data["seed"] != self.seed
            or data["fold"] != self.fold
            or len(data["random"]) != self.rt.world
        ):
            raise ValueError("Resume execution mismatch")
        self.net.load_state_dict(data["model"], strict=True)
        self.optim.load_state_dict(data["optimizer"])
        self.history = [Update(**h) for h in data["history"]]
        self.epoch = data["epoch"]
        restore_random(data["random"][self.rt.rank], self.rt.device)

    def forward_batch(self, batch: Batch) -> Outcome:
        amp = self.spec.engineering.precision == "bf16"
        with torch.autocast(self.rt.device.type, dtype=torch.bfloat16, enabled=amp):
            return cast(Outcome, self.wrapped(batch))

    def train_epoch(self, rows: list[Encounter]) -> Update:
        f = self.spec.engineering
        dataset = Records(rows, self.spec, True)
        dataset.epoch = self.epoch
        sampler: DistributedSampler[View] = DistributedSampler(
            dataset,
            num_replicas=self.rt.world,
            rank=self.rt.rank,
            seed=self.seed,
            shuffle=True,
        )
        sampler.set_epoch(self.epoch)
        batches = DataLoader(
            dataset, batch_size=f.batch, sampler=sampler, collate_fn=self.pack
        )
        self.wrapped.train()
        self.optim.zero_grad(set_to_none=True)
        totals = Totals(self.rt.device)
        for i, raw in enumerate(batches):
            batch = raw.device_copy(self.rt.device)
            n = len(batch.tokens)
            start = (i // f.accumulate) * f.accumulate
            group = min(len(sampler) - start * f.batch, f.accumulate * f.batch)
            commit = (i + 1) % f.accumulate == 0 or i + 1 == len(batches)
            sync = (
                self.wrapped.no_sync()
                if isinstance(self.wrapped, DistributedDataParallel) and not commit
                else nullcontext()
            )
            with sync:
                out = self.forward_batch(batch)
                totals.record(out, n)
                torch.autograd.backward(out.total * (n / group))
            if commit:
                norm = nn.utils.clip_grad_norm_(
                    self.params, f.clip, error_if_nonfinite=True
                )
                totals.finish_step(norm)
                self.optim.step()
                self.optim.zero_grad(set_to_none=True)
        stats = totals.summary(self.rt)
        self.epoch += 1
        self.history.append(stats)
        return stats

    def fit(self, rows: list[Encounter], folder: Path, resume: bool) -> None:
        target = folder / "state.pt"
        if resume and target.exists():
            self.restore(target, rows)
        while self.epoch < self.spec.engineering.epochs:
            self.train_epoch(rows)
            self.snapshot(target, rows)
            if self.rt.primary:
                atomic_json(
                    folder / "epochs.json", [asdict(item) for item in self.history]
                )

    @torch.no_grad()
    def validation(
        self, rows: list[Encounter], condition: str = "all", shift: str = "native"
    ) -> dict[int, list[float]]:
        if not rows or any(
            c.phase not in ("development", "external", "silent") for c in rows
        ):
            raise ValueError("Invalid discrimination cohort")
        data = Records(rows, self.spec, False, condition, shift)
        loader = DataLoader(
            data, batch_size=self.spec.engineering.batch, collate_fn=self.pack
        )
        self.net.eval()
        result = {}
        offset = 0
        for raw in loader:
            b = raw.device_copy(self.rt.device)
            out = self.net(b)
            for p in out.probability.cpu().tolist():
                result[rows[offset].key] = p
                offset += 1
        if len(result) != len(rows):
            raise ValueError("Incomplete validation")
        return result
