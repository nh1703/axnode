from __future__ import annotations

import argparse
import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from documents import SOURCES, Records, View
from endpoints import safe_ratio
from protocol import Protocol, read_design
from registry import Encounter, atomic_json, folds, read_cases


def frequencies(hist: Counter[str]) -> dict[str, float]:
    total = hist.total()
    if not total:
        raise ValueError("No observed patterns")
    return {k: v / total for k, v in sorted(hist.items())}


def divergence(left: Counter[str], right: Counter[str]) -> float:
    p = frequencies(left)
    q = frequencies(right)
    value = 0.0
    for key in p.keys() | q.keys():
        a = p.get(key, 0.0)
        b = q.get(key, 0.0)
        mean = (a + b) / 2
        if a:
            value += a * math.log2(a / mean) / 2
        if b:
            value += b * math.log2(b / mean) / 2
    return value


def empirical_gap(a: Iterable[float], b: Iterable[float]) -> float:
    left = np.sort(list(a))
    right = np.sort(list(b))
    if not left.size or not right.size:
        raise ValueError("Empty comparison")
    coordinates = np.union1d(left, right)
    p = np.searchsorted(left, coordinates, side="right") / len(left)
    q = np.searchsorted(right, coordinates, side="right") / len(right)
    return float(np.abs(p - q).max())


def standardized(a: list[float], b: list[float]) -> float | None:
    if min(len(a), len(b)) < 2:
        return None
    scale = math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return safe_ratio(float(np.mean(b) - np.mean(a)), scale)


def availability(case: Encounter) -> str:
    if case.slide and case.mri:
        return "both"
    if case.slide:
        return "slide"
    if case.mri:
        return "mri"
    return "neither"


def compare_case_mix(a: list[Encounter], b: list[Encounter]) -> dict[str, Any]:
    if set(r.key for r in a) & set(r.key for r in b):
        raise ValueError("Overlapping cohorts")
    extract: dict[str, Callable[[Encounter], float]] = {
        "age": lambda r: r.age,
        "size": lambda r: r.diameter,
        "grade_three": lambda r: float(r.grade == 3),
        "ductal": lambda r: float(r.ductal),
        "ki67": lambda r: r.ki67,
        "er": lambda r: float(r.er),
        "her2": lambda r: float(r.her2),
        "ultrasound": lambda r: float(r.suspicious),
        "cortex": lambda r: r.cortex,
        "high": lambda r: float(r.nodes >= 3),
        "any": lambda r: float(r.nodes > 0),
    }
    fields = {}
    for field_name, fn in extract.items():
        x = list(map(fn, a))
        y = list(map(fn, b))
        gap = empirical_gap(x, y)
        fields[field_name] = {
            "reference_mean": float(np.mean(x)),
            "comparison_mean": float(np.mean(y)),
            "standardized_difference": standardized(x, y),
            "maximum_cdf_difference": gap,
        }
    source = Counter(map(availability, a))
    target = Counter(map(availability, b))
    return {
        "fields": fields,
        "reference_images": frequencies(source),
        "comparison_images": frequencies(target),
        "image_js_bits": divergence(source, target),
    }


def pattern(v: View) -> str:
    mask = []
    for name in SOURCES:
        text = name in v.sources
        image = name in v.channels
        code = (
            "both"
            if text and image
            else "text"
            if text
            else "image"
            if image
            else "absent"
        )
        mask.append(name + "=" + code)
    return "|".join(mask)


def length_mm(text: str, field_name: str) -> float | None:
    found = re.search(field_name + r"\s+([0-9.]+)\s+(mm|cm)\b", text, flags=re.I)
    if not found:
        return None
    return float(found[1]) * (10 if found[2].lower() == "cm" else 1)


def percent(text: str) -> float | None:
    found = re.search(r"Ki67\s+([0-9]+\.[0-9]+)(%?)", text, re.I)
    if not found:
        return None
    return float(found[1]) * (1 if found[2] else 100)


@dataclass
class NumericAudit:
    size: list[float] = field(default_factory=list)
    cortex: list[float] = field(default_factory=list)
    assay: list[float] = field(default_factory=list)
    units: Counter[str] = field(default_factory=Counter)

    def record(self, c: Encounter, v: View) -> None:
        if "chart" in v.sources:
            size = length_mm(v.prose, "lesion")
            if size is None:
                raise ValueError("Chart length missing")
            self.size.append(size - c.diameter)
        if "ultrasound" in v.sources:
            cortex = length_mm(v.prose, "cortex")
            if cortex is None:
                raise ValueError("Cortex length missing")
            self.cortex.append(cortex - c.cortex)
        if "biopsy" in v.sources:
            assay = percent(v.prose)
            if assay is None:
                raise ValueError("Assay missing")
            self.assay.append(assay - c.ki67)
        self.units.update(re.findall(r"\b(?:mm|cm)\b", v.prose))

    def summary(self, spec: Protocol) -> dict[str, Any]:
        fit = spec.engineering
        result: dict[str, Any] = {"units": dict(self.units)}
        for name, errors, tolerance in (
            ("size", self.size, fit.size_error),
            ("cortex", self.cortex, fit.size_error / 4),
            ("assay", self.assay, fit.assay_error),
        ):
            if not errors:
                result[name] = None
                continue
            limit = tolerance if spec.axes.numeric else 0.0
            maximum = float(np.max(np.abs(errors)))
            result[name] = {
                "n": len(errors),
                "bias": float(np.mean(errors)),
                "maximum_absolute_error": maximum,
                "outside_jitter_and_rounding": sum(
                    abs(v) > limit + 0.050001 for v in errors
                ),
            }
        return result


@dataclass
class ViewAudit:
    patterns: Counter[str] = field(default_factory=Counter)
    retained: Counter[str] = field(default_factory=Counter)
    possible: Counter[str] = field(default_factory=Counter)
    distinct: list[int] = field(default_factory=list)
    absent: int = 0
    numeric: NumericAudit = field(default_factory=NumericAudit)

    def record_case(self, c: Encounter, views: list[View], spec: Protocol) -> None:
        if len(views) != spec.paper.views:
            raise ValueError("Incomplete view block")
        fingerprints = set()
        for v in views:
            if v.key != c.key or v.burden != c.burden:
                raise ValueError("Label or case changed across views")
            if not c.mri and ("mri" in v.channels or "mri" in v.sources):
                raise ValueError("Missing MRI restored")
            if not c.slide and "biopsy" in v.channels:
                raise ValueError("Missing slide restored")
            if len(v.images) != len(v.channels):
                raise ValueError("Channel mismatch")
            self.patterns[pattern(v)] += 1
            self.absent += int(not v.sources and not v.channels)
            self.numeric.record(c, v)
            fingerprint = hashlib.sha256(v.prose.encode())
            for channel, image in zip(v.channels, v.images, strict=True):
                fingerprint.update(channel.encode())
                fingerprint.update(image.tobytes())
            fingerprints.add(fingerprint.digest())
            for name, available in (("mri", c.mri), ("biopsy", c.slide)):
                if available and spec.axes.images:
                    self.possible[name] += 1
                    self.retained[name] += int(name in v.channels)
        self.distinct.append(len(fingerprints))

    def summarize(self, spec: Protocol) -> dict[str, Any]:
        return {
            "cases": len(self.distinct),
            "views": self.patterns.total(),
            "distinct_per_case": np.percentile(
                self.distinct, [0, 25, 50, 75, 100]
            ).tolist(),
            "empty_inputs": self.absent,
            "patterns": dict(self.patterns),
            "image_retention": {
                k: self.retained[k] / v for k, v in self.possible.items()
            },
            "measurements": self.numeric.summary(spec),
        }


def audit_views(rows: list[Encounter], spec: Protocol, per_site: int) -> dict[str, Any]:
    if per_site <= 0:
        raise ValueError("Sample size must be positive")
    groups: dict[str, list[Encounter]] = defaultdict(list)
    for row in rows:
        if row.phase != "development":
            raise ValueError("View audit restricted to development")
        groups[row.site].append(row)
    rng = np.random.default_rng(spec.engineering.seed)
    totals = {}
    comparison = {}
    for site, group in sorted(groups.items()):
        indices = rng.choice(len(group), min(per_site, len(group)), replace=False)
        sample = [group[i] for i in indices]
        dataset = Records(sample, spec, True)
        audit = ViewAudit()
        for i, case in enumerate(sample):
            start = i * spec.paper.views
            views = [dataset[start + j] for j in range(spec.paper.views)]
            audit.record_case(case, views, spec)
        totals[site] = audit.summarize(spec)
        for previous in sorted(totals):
            if previous != site:
                other = Counter(totals[previous]["patterns"])
                comparison[previous + "-" + site] = divergence(audit.patterns, other)
    return {"sites": totals, "pattern_js_bits": comparison}


def diagnostic_report(
    rows: list[Encounter], spec: Protocol, per_site: int
) -> dict[str, Any]:
    groups: dict[str, list[Encounter]] = defaultdict(list)
    for row in rows:
        groups[row.phase].append(row)
    dev = groups["development"]
    contrasts = {}
    for left, right in (
        ("development", "external"),
        ("development", "silent"),
        ("usual", "silent"),
        ("usual", "open"),
    ):
        contrasts[left + "_" + right] = compare_case_mix(groups[left], groups[right])
    fold_counts = []
    for train, valid in folds(dev, spec.paper.folds, spec.engineering.seed):
        labels = Counter(c.burden for c in valid)
        fold_counts.append(
            {
                "training": len(train),
                "validation": len(valid),
                "by_site": dict(Counter(c.site for c in valid)),
                "strata": [labels[i] for i in range(3)],
            }
        )
    return {
        "cohorts": contrasts,
        "folds": fold_counts,
        "views": audit_views(dev, spec, per_site),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-site", type=int, default=4)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    spec = read_design(args.set)
    records = read_cases(args.source, spec.paper)
    atomic_json(args.output, diagnostic_report(records, spec, args.per_site))


if __name__ == "__main__":
    main()
