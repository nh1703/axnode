from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from endpoints import (
    Float,
    Int,
    categories,
    concordance,
    delong,
    operating,
    paired_bootstrap,
    select_cut,
    summarize_binary,
)
from protocol import Protocol, Study
from registry import Encounter


@dataclass(frozen=True)
class Readout:
    records: list[Encounter]
    probabilities: Float

    def __post_init__(self) -> None:
        p = self.probabilities
        if not self.records or p.shape != (len(self.records), 3):
            raise ValueError("Expected three strata per record")
        if len(set(self.keys)) != len(self.records):
            raise ValueError("Repeated estimate")
        if (
            not np.isfinite(p).all()
            or (p < 0).any()
            or not np.allclose(p.sum(1), 1.0, atol=1e-6, rtol=0)
        ):
            raise ValueError("Invalid ordinal distribution")
        if any(c.phase in ("usual", "open") for c in self.records):
            raise ValueError("Post-decision bias")

    @classmethod
    def align(cls, rows: list[Encounter], values: dict[int, list[float]]) -> Readout:
        if {r.key for r in rows} != values.keys():
            raise ValueError("Estimate set differs from analysis set")
        return cls(rows, np.array([values[c.key] for c in rows], dtype=float))

    @property
    def keys(self) -> list[int]:
        return [r.key for r in self.records]

    @property
    def truth(self) -> Int:
        return np.array([r.burden for r in self.records], dtype=np.int64)

    @property
    def high(self) -> Float:
        return self.probabilities[:, 2]

    @property
    def involved(self) -> Float:
        return np.asarray(np.clip(self.probabilities[:, 1:].sum(1), 0, 1), dtype=float)

    def subset(self, criterion: Callable[[Encounter], bool]) -> Readout:
        mask = np.array([criterion(r) for r in self.records])
        return Readout(
            [r for r, k in zip(self.records, mask, strict=True) if k],
            self.probabilities[mask],
        )

    def binary(self, high: bool) -> tuple[Int, Float]:
        if high:
            return (self.truth == 2).astype(np.int64), self.high
        return (self.truth >= 1).astype(np.int64), self.involved

    def summary(self, study: Study, curve: bool = False) -> dict[str, Any]:
        ordinal = None
        if len(np.unique(self.truth)) > 1:
            ordinal = concordance(self.truth, self.involved + self.high)
        return {
            "n": len(self.records),
            "any": summarize_binary(*self.binary(False), study.any_cut),
            "high": summarize_binary(*self.binary(True), study.high_cut, curve),
            "ordinal": ordinal,
        }


def average(readings: Sequence[Readout]) -> Readout:
    if not readings:
        raise ValueError("No ensemble members")
    rows = readings[0].records
    if any(r.records != rows for r in readings):
        raise ValueError("Ensemble order mismatch")
    if any(c.phase == "development" for c in rows):
        raise ValueError("Internal estimates must be out of fold")
    return Readout(rows, np.mean([r.probabilities for r in readings], axis=0))


class OOF:
    def __init__(self, rows: list[Encounter]) -> None:
        if any(r.phase != "development" for r in rows):
            raise ValueError("Invalid source cohort")
        self.rows = rows
        self.mapping: dict[int, list[float]] = {}
        self.folds: set[int] = set()

    def include(self, number: int, train: list[Encounter], valid: Readout) -> None:
        if number in self.folds:
            raise ValueError("Duplicated fold")
        training = {r.key for r in train}
        held = set(valid.keys)
        if held.intersection(training) or held.intersection(self.mapping):
            raise ValueError("Development leakage")
        if set(train + valid.records) != set(self.rows):
            raise ValueError("Fold does not partition development cohort")
        self.mapping.update(zip(valid.keys, valid.probabilities.tolist(), strict=True))
        self.folds.add(number)

    def collect(self, n: int) -> Readout:
        if self.folds != set(range(n)):
            raise ValueError("Fold coverage mismatch")
        return Readout.align(self.rows, self.mapping)


def thresholds(dev: Readout, study: Study) -> dict[str, Any]:
    if any(c.phase != "development" for c in dev.records):
        raise ValueError("Threshold selection outside development")
    result: dict[str, Any] = {}
    for name, high, goal in (
        ("high", True, study.high_goal),
        ("any", False, study.any_goal),
    ):
        y, p = dev.binary(high)
        if not np.any(y):
            result[name] = None
            continue
        cut = select_cut(y, p, goal)
        result[name] = {
            "goal": goal,
            "rounded": cut,
            "observed": float(np.mean(p[y == 1] >= cut)),
        }
    return result


def site_transfer(dev: Readout, external: Readout, study: Study) -> dict[str, Any]:
    groups = {}
    estimates = {}
    for data in (dev, external):
        for site in sorted(set(c.site for c in data.records)):
            if site in groups:
                raise ValueError("Overlapping institutions")
            part = data.subset(lambda c: c.site == site)
            y, p = part.binary(True)
            groups[site] = summarize_binary(y, p, study.high_cut)
            if groups[site]["auroc"]:
                estimates[site] = groups[site]["auroc"]["estimate"]
    complete = estimates.keys() == set(study.external) | set(study.development)
    return {
        "sites": groups,
        "minimum": min(estimates.values()) if complete else None,
        "sd": float(np.std(list(estimates.values()), ddof=1)) if complete else None,
        "available": len(estimates),
    }


def compare(a: Readout, b: Readout, spec: Protocol) -> dict[str, Any]:
    if a.records != b.records:
        raise ValueError("Paired tests require identical records")
    y, p = a.binary(True)
    if len(np.unique(y)) < 2:
        return {"status": "BLOCKED", "reason": "Single outcome"}
    interval = paired_bootstrap(
        y, p, b.high, spec.engineering.resamples, spec.engineering.seed
    )
    return {
        "paired_delong": asdict(delong(y, p, b.high)),
        "paired_bootstrap": asdict(interval),
    }


def thresholds_grid(data: Readout, study: Study) -> list[dict[str, Any]]:
    y, p = data.binary(True)
    grid = sorted(set([0.05, study.high_cut, 0.18] + [v / 100 for v in range(1, 31)]))
    return [operating(y, p, cut).summarize() for cut in grid]


def model_comparison(
    dev: list[Encounter], external: Readout, spec: Protocol
) -> dict[str, Any]:
    if any(r.phase != "development" for r in dev) or any(
        r.phase != "external" for r in external.records
    ):
        raise ValueError("Invalid comparator cohorts")
    if {r.key for r in dev}.intersection(external.keys):
        raise ValueError("Comparator leakage")
    result: dict[str, Any] = {}
    train = categories([r.burden for r in dev], 3)
    fields = {
        "nomogram_proxy": Encounter.nomogram_fields,
        "boosted": Encounter.structured,
    }
    for name, extract in fields.items():
        x = np.array([extract(r) for r in dev])
        z = np.array([extract(r) for r in external.records])
        endpoints = {}
        for high in (False, True):
            y = train >= 1 + int(high)
            if len(np.unique(y)) < 2:
                raise ValueError("Comparator endpoint missing")
            if name == "nomogram_proxy":
                model = make_pipeline(
                    StandardScaler(), LogisticRegression(max_iter=500)
                )
            else:
                model = HistGradientBoostingClassifier(
                    random_state=spec.engineering.seed
                )
            model.fit(x, y)
            score = model.predict_proba(z)[:, 1]
            labels, full = external.binary(high)
            endpoints["high" if high else "any"] = contrast(labels, score, full)
        result[name] = endpoints
    ultrasound = np.array([r.suspicious for r in external.records], dtype=float)
    result["ultrasound"] = {}
    for high in (False, True):
        labels, full = external.binary(high)
        result["ultrasound"]["high" if high else "any"] = contrast(
            labels, ultrasound, full
        )
    return result


def contrast(truth: Int, score: Float, full: Float) -> dict[str, Any] | None:
    if len(np.unique(truth)) < 2:
        return None
    estimate = delong(truth, score)
    difference = delong(truth, score, full)
    return {
        "auroc": asdict(estimate),
        "difference_pp": 100 * difference.estimate,
        "paired": asdict(difference),
    }


def primary_target(
    external: Readout, baselines: dict[str, Any]
) -> dict[str, Any] | None:
    y, p = external.binary(True)
    comparator = baselines["nomogram_proxy"]["high"]
    if comparator is None:
        return None
    interval = delong(y, p)
    if interval.low is None:
        return None
    reference = comparator["auroc"]["estimate"]
    return {
        "above_080": interval.estimate > 0.80,
        "lower_bound_above_proxy": interval.low > reference,
    }


def prevalence_shift(
    data: Readout, delta: float, cut: float
) -> dict[str, float] | None:
    y, p = data.binary(True)
    rate = float(y.mean())
    target = rate + delta
    if rate in (0, 1) or not 0 < target < 1:
        return None
    weights = np.where(y == 1, target / rate, (1 - target) / (1 - rate))
    flags = p >= cut
    positive = float(weights[flags].sum())
    tp = float(weights[flags & (y == 1)].sum())
    fp = positive - tp
    return {
        "prevalence": target,
        "flags_per_100": 100 * positive / len(y),
        "sensitivity": tp / float(weights[y == 1].sum()),
        "net_per_100": 100 * (tp - fp * cut / (1 - cut)) / len(y),
    }


def strata(data: Readout, study: Study) -> dict[str, Any]:
    groups: dict[str, Callable[[Encounter], bool]] = {
        "under_50": lambda r: r.age < 50,
        "50_or_older": lambda r: r.age >= 50,
        "grade_three": lambda r: r.grade == 3,
        "lower_grade": lambda r: r.grade < 3,
        "er_positive": lambda r: r.er,
        "er_negative": lambda r: not r.er,
        "mri_present": lambda r: r.mri,
        "mri_absent": lambda r: not r.mri,
    }
    result = {}
    for key, predicate in groups.items():
        if any(map(predicate, data.records)):
            part = data.subset(predicate)
            result[key] = summarize_binary(*part.binary(True), study.high_cut)
    return result


def prospective(data: Readout, study: Study) -> dict[str, Any]:
    if any(c.phase != "silent" for c in data.records):
        raise ValueError("Silent phase required")
    by_site = {}
    for site in study.silent:
        part = data.subset(lambda c: c.site == site)
        by_site[site] = part.summary(study)
    late = None
    if any(c.week >= 6 for c in data.records):
        late = data.subset(lambda c: c.week >= 6).summary(study)
    return {
        "sites": by_site,
        "excluding_first_six_weeks": late,
        "pooled": data.summary(study),
    }
