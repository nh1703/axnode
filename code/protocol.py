import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

from omegaconf import OmegaConf


@dataclass(frozen=True)
class Study:
    development: dict[str, int]
    external: dict[str, int]
    silent: dict[str, int]
    usual: int
    open: int
    months: int
    silent_months: int
    folds: int
    views: int
    any_goal: float
    high_goal: float
    any_cut: float
    high_cut: float
    sensitivity_floor: float
    recent_events: int
    consecutive_months: int
    readers: int
    per_class: int
    washout_weeks: int
    note_sample: int

    def validate(self) -> None:
        if not self.development or not self.silent or not self.external:
            raise ValueError("Every cohort must contain sites")
        if any(
            type(n) is not int
            for group in (self.development, self.external, self.silent)
            for n in group.values()
        ):
            raise ValueError("Integer site counts required")
        if self.months <= self.silent_months + 4 + 2 * (len(self.silent) - 1):
            raise ValueError("Latest crossover leaves no open phase")
        if set(self.development) & set(self.external):
            raise ValueError("External sites must be independent")
        if not self.silent.keys() <= self.development.keys():
            raise ValueError("Crossover outside development sites")
        if self.folds < 2 or min(self.development.values()) < self.folds:
            raise ValueError("Insufficient site size for folds")
        for count in (
            *self.external.values(),
            *self.silent.values(),
            self.usual,
            self.open,
            self.views,
            self.silent_months,
            self.recent_events,
            self.consecutive_months,
            self.readers,
            self.per_class,
            self.washout_weeks,
            self.note_sample,
        ):
            if type(count) is not int or count < 1:
                raise ValueError("Positive design counts required")
        for rate in (
            self.any_goal,
            self.high_goal,
            self.any_cut,
            self.high_cut,
            self.sensitivity_floor,
        ):
            if not 0 < rate < 1:
                raise ValueError("Invalid study probability")


@dataclass(frozen=True)
class Fit:
    seed: int
    weights: str
    image_dir: str
    image_side: int
    max_tokens: int
    drop: float
    size_error: float
    assay_error: float
    note_weight: float
    reversal: float
    epochs: int
    batch: int
    accumulate: int
    learning_rate: float
    weight_decay: float
    clip: float
    precision: str
    resamples: int
    activation_recompute: bool
    variant: str

    def validate(self) -> None:
        if self.seed < 0 or self.seed >= 2**63:
            raise ValueError("Seed outside supported range")
        if type(self.activation_recompute) is not bool:
            raise ValueError("Use boolean model switches")
        if self.image_side % 28 or self.image_side < 28:
            raise ValueError("Image must contain whole merged patches")
        if (
            min(
                self.epochs,
                self.batch,
                self.accumulate,
                self.max_tokens,
                self.resamples,
            )
            < 1
        ):
            raise ValueError("Positive training dimensions required")
        if not 0 <= self.drop < 1 or self.precision not in ("bf16", "fp32"):
            raise ValueError("Drop probability or precision")
        if not all(
            math.isfinite(v) and v >= 0
            for v in (
                self.size_error,
                self.assay_error,
                self.weight_decay,
                self.note_weight,
                self.reversal,
            )
        ):
            raise ValueError("Invalid scale")
        if not all(math.isfinite(x) and x > 0 for x in (self.learning_rate, self.clip)):
            raise ValueError("Optimizer settings")
        if self.variant not in VARIANTS:
            raise ValueError("Unknown ablation")


@dataclass(frozen=True)
class Axes:
    composition: bool = True
    style: bool = True
    numeric: bool = True
    adversary: bool = True
    images: bool = True
    text: bool = True
    ordinal: bool = True
    note: bool = True


VARIANTS = {
    "full": Axes(),
    "fixed_sources": Axes(composition=False),
    "fixed_style": Axes(style=False),
    "fixed_numbers": Axes(numeric=False),
    "no_site": Axes(adversary=False),
    "text_only": Axes(images=False),
    "images_only": Axes(text=False),
    "binary_heads": Axes(ordinal=False),
    "no_note": Axes(note=False),
    "no_randomization": Axes(False, False, False, False),
    "fixed_sources_no_site": Axes(composition=False, adversary=False),
}


@dataclass(frozen=True)
class Protocol:
    paper: Study
    engineering: Fit

    @property
    def axes(self) -> Axes:
        return VARIANTS[self.engineering.variant]

    def experiment(self, name: str) -> "Protocol":
        if name not in VARIANTS:
            raise KeyError(name)
        return replace(self, engineering=replace(self.engineering, variant=name))

    def fingerprint(self) -> str:
        from dataclasses import asdict

        data = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()


def read_design(overrides: Sequence[str] = ()) -> Protocol:
    folder = Path(__file__).parent
    cfg = OmegaConf.load(folder / "design.yaml")
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    raw = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(raw, dict):
        raise ValueError("Missing protocol")
    spec = Protocol(Study(**raw["paper"]), Fit(**raw["engineering"]))
    spec.paper.validate()
    spec.engineering.validate()
    return spec
