import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image as Raster
from torch.utils.data import Dataset

from protocol import Axes, Protocol
from registry import Encounter

Image = NDArray[np.uint8]
SOURCES = ("chart", "ultrasound", "biopsy", "mri")
WITHHOLD = ("all", "without_mri", "reports", "slide", "structured")
STYLES = (
    (
        "Clinic",
        "Axillary ultrasound",
        "Core biopsy",
        "Breast MRI",
        "suspicious",
        "unremarkable",
    ),
    ("Hx", "AUS", "CNB", "MR", "abnl", "wnl"),
    (
        "History",
        "Sonography",
        "Histopathology",
        "Contrast imaging",
        "concerning",
        "negative",
    ),
    ("Clinical data", "US axilla", "Path", "DCE", "positive", "normal"),
    (
        "Assessment",
        "Axillary US",
        "Tissue",
        "Magnetic resonance",
        "indeterminate",
        "benign",
    ),
    ("Findings", "Nodal scan", "Needle sample", "MRI", "atypical", "normal appearing"),
    ("Referral", "Echo", "Tissue report", "Contrast study", "abnormal", "normal"),
    (
        "Presentation",
        "US report",
        "Core",
        "MR breast",
        "suspicious morphology",
        "no suspicious features",
    ),
)


@dataclass(frozen=True)
class View:
    key: int
    prose: str
    images: tuple[Image, ...]
    channels: tuple[str, ...]
    sources: tuple[str, ...]
    note: str
    burden: int
    site: int


@dataclass(frozen=True)
class Measurements:
    diameter: str
    cortex: str
    index: str


def measure(
    case: Encounter, rng: np.random.Generator, spec: Protocol, vary: bool
) -> Measurements:
    size = case.diameter
    thickness = case.cortex
    index = case.ki67
    f = spec.engineering
    if vary:
        size = max(0.1, size + rng.uniform(-f.size_error, f.size_error))
        thickness = max(
            0.1, thickness + rng.uniform(-f.size_error / 4, f.size_error / 4)
        )
        index = float(
            np.clip(index + rng.uniform(-f.assay_error, f.assay_error), 0, 100)
        )

    def length(x: float) -> str:
        if vary and rng.random() < 0.5:
            return f"{x / 10:.2f} cm"
        return f"{x:.1f} mm"

    fraction = vary and rng.random() < 0.5
    return Measurements(
        length(size),
        length(thickness),
        f"{index / 100:.3f}" if fraction else f"{index:.1f}%",
    )


def read_image(directory: str, digest: str, side: int) -> Image:
    root = Path(directory).resolve(strict=True)
    file = (root / (digest + ".png")).resolve(strict=True)
    if file.parent != root:
        raise ValueError("Image outside configured directory")
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Image checksum mismatch")
    with Raster.open(BytesIO(data), formats=["PNG"]) as raster:
        if raster.mode not in ("L", "RGB") or getattr(raster, "n_frames", 1) != 1:
            raise ValueError("Expected a single grayscale or RGB frame")
        rgb = raster.convert("RGB")
        rgb.thumbnail((side, side), Raster.Resampling.LANCZOS)
        canvas = Raster.new("RGB", (side, side))
        canvas.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
        return np.asarray(canvas, dtype=np.uint8)


def acquisition(image: Image, rng: np.random.Generator) -> Image:
    gain = rng.uniform(0.88, 1.12, (1, 1, 3))
    noise = rng.normal(0, rng.uniform(0, 5), image.shape)
    return np.clip(image * gain + noise, 0, 255).astype(np.uint8)


def allowed(case: Encounter, axes: Axes, condition: str) -> tuple[list[str], list[str]]:
    if condition not in WITHHOLD:
        raise ValueError("Unknown withholding condition")
    reports = list(SOURCES) if axes.text else []
    channels = []
    if not case.mri or condition == "without_mri":
        reports = [s for s in reports if s != "mri"]
    if axes.images and condition not in ("reports", "structured"):
        if case.slide:
            channels.append("biopsy")
        if case.mri and condition not in ("without_mri", "slide"):
            channels.append("mri")
    if condition in ("structured", "slide"):
        reports = []
    return reports, channels


def sample_sources(
    reports: list[str], channels: list[str], rng: np.random.Generator, rate: float
) -> tuple[list[str], list[str]]:
    available = list(dict.fromkeys(reports + channels))
    keep = [s for s in available if rng.random() >= rate]
    if not keep and available:
        keep = [available[int(rng.integers(len(available)))]]
    text = [s for s in reports if s in keep]
    images = [s for s in channels if s in keep and rng.random() >= rate]
    if not text and not images and keep:
        images = [keep[0]]
    rng.shuffle(text)
    return text, images


def narrative(
    case: Encounter, m: Measurements, style: int, template: bool
) -> dict[str, str]:
    labels = STYLES[style]
    side = "R" if case.right else "L"
    hist = "ductal" if case.ductal else "other invasive"
    status = labels[4 if case.suspicious else 5]
    er = "+" if case.er else "-"
    her = "+" if case.her2 else "-"
    content = [
        f"age {case.age}, {side}, lesion {m.diameter}",
        f"cortex {m.cortex}, {status}",
        f"{hist}, grade {case.grade}, ER{er}, HER2{her}, Ki67 {m.index}",
        f"enhancement {case.enhancement:.2f}",
    ]
    out = {}
    for j, source in enumerate(SOURCES):
        if template:
            line = f"[{j + 1}] {content[j].upper()} | {labels[j]}"
        elif style % 2:
            line = f"{labels[j]} - {content[j]}"
        else:
            line = f"{labels[j]}: {content[j]}."
        out[source] = line
    return out


def note_target(case: Encounter, m: Measurements, reports: Sequence[str]) -> str:
    facts = []
    if "chart" in reports:
        facts.append("size " + m.diameter)
    if "biopsy" in reports:
        facts.append(f"grade {case.grade}")
    if "ultrasound" in reports:
        facts.append("suspicious nodes" if case.suspicious else "unremarkable nodes")
    if not facts:
        return "Insufficient report evidence."
    return "Reported findings: " + ", ".join(facts) + "."


class Records(Dataset[View]):
    def __init__(
        self,
        rows: list[Encounter],
        spec: Protocol,
        training: bool,
        condition: str = "all",
        shift: str = "native",
    ) -> None:
        if training and (
            condition != "all"
            or shift != "native"
            or any(c.phase != "development" for c in rows)
        ):
            raise ValueError("Training data must be unperturbed development records")
        if shift not in ("native", "synonym", "template"):
            raise ValueError("Invalid style intervention")
        self.rows = rows
        self.spec = spec
        self.training = training
        self.condition = condition
        self.shift = shift
        self.epoch = 0
        self.n = spec.paper.views if training else 1
        self.sites = list(spec.paper.development) + list(spec.paper.external)

    def __len__(self) -> int:
        return len(self.rows) * self.n

    def __iter__(self) -> Iterator[View]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int) -> View:
        if not 0 <= index < len(self):
            raise IndexError(index)
        i, copy = divmod(index, self.n)
        c = self.rows[i]
        f = self.spec.engineering
        axes = self.spec.axes
        site = self.sites.index(c.site)
        streams = np.random.SeedSequence([f.seed, c.key, self.epoch, copy]).spawn(4)
        subset, style, number, scan = map(np.random.default_rng, streams)
        reports, channels = allowed(c, axes, self.condition)
        if self.training and axes.composition:
            reports, channels = sample_sources(reports, channels, subset, f.drop)
        author = site % len(STYLES)
        if self.training and axes.style:
            author = int(style.integers(len(STYLES)))
        if self.shift != "native":
            author = (author + 3) % len(STYLES)
        values = measure(c, number, self.spec, self.training and axes.numeric)
        parts = narrative(c, values, author, self.shift == "template")
        prose = "\n".join(parts[s] for s in reports)
        if self.condition == "structured" and axes.text:
            names = (
                "mm",
                "grade",
                "ER",
                "HER2",
                "ductal",
                "age",
                "Ki67",
                "cortex",
                "US",
                "right",
            )
            prose = " ".join(
                f"{k}={v:.3g}" for k, v in zip(names, c.structured(), strict=True)
            )
        images = []
        for channel in channels:
            digest = c.biopsy_sha256 if channel == "biopsy" else c.mri_sha256
            if digest is None:
                raise ValueError("Missing image reference")
            image = read_image(f.image_dir, digest, f.image_side)
            if self.training and axes.style:
                image = acquisition(image, scan)
            images.append(image)
        note = note_target(c, values, reports)
        return View(
            c.key,
            prose,
            tuple(images),
            tuple(channels),
            tuple(reports),
            note,
            c.burden,
            site,
        )
