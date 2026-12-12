from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import permutations
from typing import Any, Sequence

import numpy as np

from endpoints import Float, Int, Interval, categories, percentile, safe_ratio
from protocol import Protocol, Study
from registry import Encounter

MODES = ("nomogram", "probabilities", "with_note")


@dataclass(frozen=True)
class Session:
    reader: int
    period: int
    week: int
    mode: str
    keys: tuple[int, ...]


def balanced_sample(external: Sequence[Encounter], size: int, seed: int) -> list[int]:
    if size < 1 or any(c.phase != "external" for c in external):
        raise ValueError("Expected external sampling frame")
    if len({c.key for c in external}) != len(external):
        raise ValueError("Repeated candidate")
    groups: dict[int, list[int]] = defaultdict(list)
    for row in external:
        groups[row.burden].append(row.key)
    rng = np.random.default_rng(seed)
    result = []
    for level in range(3):
        if len(groups[level]) < size:
            raise ValueError("Insufficient cases in stratum")
        result.extend(rng.choice(sorted(groups[level]), size, replace=False).tolist())
    rng.shuffle(result)
    return result


def counterbalance(external: Sequence[Encounter], spec: Protocol) -> list[Session]:
    study = spec.paper
    seed = spec.engineering.seed
    keys = balanced_sample(external, study.per_class, seed)
    orders = list(permutations(MODES))
    if study.readers % len(orders):
        raise ValueError("Reader count must balance all orders")
    rng = np.random.default_rng(seed + 1)
    assignments = orders * (study.readers // len(orders))
    rng.shuffle(assignments)
    sessions = []
    for reader, order in enumerate(assignments):
        for period, mode in enumerate(order):
            sequence = tuple(int(i) for i in rng.permutation(keys))
            sessions.append(
                Session(reader, period, period * study.washout_weeks, mode, sequence)
            )
    return sessions


def fleiss(labels: Int, levels: int) -> float | None:
    if labels.ndim != 2 or labels.shape[1] < 2:
        raise ValueError("Need repeated ratings")
    n, raters = labels.shape
    categories(labels.ravel(), levels)
    counts = np.stack([(labels == j).sum(1) for j in range(levels)], axis=1)
    within = (counts * (counts - 1)).sum() / (n * raters * (raters - 1))
    frequencies = counts.sum(0) / (n * raters)
    chance = float(frequencies @ frequencies)
    return safe_ratio(float(within - chance), 1 - chance)


def cohen(a: Sequence[int], b: Sequence[int], levels: int) -> float | None:
    left = categories(a, levels)
    right = categories(b, levels)
    if len(left) != len(right):
        raise ValueError("Unequal audit counts")
    matched = float(np.mean(left == right))
    freq1 = np.bincount(left, minlength=levels) / len(left)
    freq2 = np.bincount(right, minlength=levels) / len(right)
    chance = float(freq1 @ freq2)
    return safe_ratio(matched - chance, 1 - chance)


@dataclass(frozen=True)
class Rating:
    reader: int
    mode: str
    week: int
    key: int
    decision: int
    seconds: float


@dataclass(frozen=True)
class Reference:
    key: int
    guideline: int
    band: int


@dataclass(frozen=True)
class PanelData:
    identifiers: tuple[int, ...]
    truth: Int
    band: Int
    labels: Int
    seconds: Float

    def correctness(self) -> Float:
        return np.asarray(self.labels == self.truth[None, :, None], dtype=float)

    def accuracy_by_reader(self) -> dict[str, list[float]]:
        return {
            name: values.tolist()
            for name, values in zip(MODES, self.correctness().mean(axis=1), strict=True)
        }


def assemble(
    plan: list[Session],
    responses: list[Rating],
    reference: list[Reference],
    study: Study,
) -> PanelData:
    keys = tuple(sorted(r.key for r in reference))
    if len(keys) != 3 * study.per_class or len(keys) != len(set(keys)):
        raise ValueError("Invalid reference set")
    indexed = {k: i for i, k in enumerate(keys)}
    answers = {r.key: r for r in reference}
    truth = categories([answers[k].guideline for k in keys], 3)
    band = categories([answers[k].band for k in keys], 3)
    shape = (len(MODES), len(keys), study.readers)
    decisions = np.full(shape, -1, dtype=np.int64)
    seconds = np.zeros(shape, dtype=float)
    expected = {}
    for session in plan:
        if sorted(session.keys) != list(keys) or session.mode not in MODES:
            raise ValueError("Mismatched reading session")
        if session.reader not in range(study.readers):
            raise ValueError("Unknown reader")
        if session.week != session.period * study.washout_weeks:
            raise ValueError("Invalid washout")
        setting = (session.reader, session.mode)
        if setting in expected:
            raise ValueError("Duplicate reader mode")
        expected[setting] = session.week
    orders: Counter[tuple[int, ...]] = Counter()
    for reader in range(study.readers):
        times = [expected[(reader, m)] for m in MODES]
        if sorted(times) != [i * study.washout_weeks for i in range(3)]:
            raise ValueError("Incomplete crossover")
        orders[tuple(times)] += 1
    if len(orders) != 6 or len(set(orders.values())) != 1:
        raise ValueError("Unbalanced reader order")
    for item in responses:
        if expected.get((item.reader, item.mode)) != item.week:
            raise ValueError("Off-schedule rating")
        if item.key not in indexed or item.decision not in range(3):
            raise ValueError("Invalid rating")
        position = (MODES.index(item.mode), indexed[item.key], item.reader)
        if decisions[position] != -1:
            raise ValueError("Duplicated rating")
        if not np.isfinite(item.seconds) or item.seconds <= 0:
            raise ValueError("Invalid reading time")
        decisions[position] = item.decision
        seconds[position] = item.seconds
    if (decisions < 0).any():
        raise ValueError("Missing ratings")
    return PanelData(keys, truth, band, decisions, seconds)


def crossed_intervals(data: PanelData, repeats: int, seed: int) -> dict[str, Interval]:
    values = data.correctness()
    modes, cases, readers = values.shape
    samples = np.empty((repeats, modes))
    rng = np.random.default_rng(seed)
    for i in range(repeats):
        selected = rng.integers(cases, size=cases)
        surgeons = rng.integers(readers, size=readers)
        samples[i] = values[:, selected][:, :, surgeons].mean(axis=(1, 2))
    point = values.mean(axis=(1, 2))
    estimates = {
        mode: percentile(float(point[i]), samples[:, i].tolist())
        for i, mode in enumerate(MODES)
    }
    for a, b in ((1, 0), (2, 0), (2, 1)):
        name = MODES[a] + "_minus_" + MODES[b]
        delta = samples[:, a] - samples[:, b]
        estimates[name] = percentile(float(point[a] - point[b]), delta.tolist())
    return estimates


def summarize_panel(data: PanelData, spec: Protocol) -> dict[str, Any]:
    intervals = crossed_intervals(
        data, spec.engineering.resamples, spec.engineering.seed
    )
    summaries = {}
    for j, mode in enumerate(MODES):
        times = data.seconds[j]
        labels = data.labels[j]
        matrix = np.zeros((3, 3), dtype=np.int64)
        for actual, row in zip(data.truth, labels, strict=True):
            matrix[actual] += np.bincount(row, minlength=3)
        summaries[mode] = {
            "agreement": asdict(intervals.pop(mode)),
            "median_s": float(np.median(times)),
            "mean_s": float(np.mean(times)),
            "fleiss": fleiss(labels, 3),
            "confusion": matrix.tolist(),
        }
    return {
        "modes": summaries,
        "paired": {k: asdict(v) for k, v in intervals.items()},
        "per_reader": data.accuracy_by_reader(),
        "band_accuracy": float(np.mean(data.band == data.truth)),
    }


@dataclass(frozen=True)
class Audit:
    key: int
    drivers: tuple[str, ...]
    attributed: tuple[str, ...]
    imprecise: bool
    unsupported: bool
    abstained: bool
    first: int
    second: int
    usefulness: int


def note_sample(external: list[Encounter], study: Study, seed: int) -> list[int]:
    eligible = sorted(c.key for c in external if c.phase == "external")
    if len(eligible) != len(set(eligible)) or len(eligible) < study.note_sample:
        raise ValueError("Invalid external note sampling frame")
    rng = np.random.default_rng(seed)
    return list(map(int, rng.choice(eligible, study.note_sample, replace=False)))


def note_review(audits: list[Audit], selected: list[int]) -> dict[str, Any]:
    if (
        not audits
        or sorted(r.key for r in audits) != sorted(selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("Audit sample differs from plan")
    mentioned = 0
    exact = 0
    supported = 0
    for row in audits:
        if not 1 <= row.usefulness <= 5:
            raise ValueError("Invalid usefulness scale")
        if row.drivers:
            mentioned += 1
            drivers = set(row.drivers)
            sources = set(row.attributed)
            exact += int(drivers == sources)
            supported += int(drivers <= sources)
    n = len(audits)
    return {
        "n": n,
        "with_drivers": mentioned,
        "match_among_mentions": safe_ratio(exact, mentioned),
        "all_drivers_in_set": safe_ratio(supported, mentioned),
        "imprecision": sum(a.imprecise for a in audits) / n,
        "unsupported": sum(a.unsupported for a in audits) / n,
        "abstention": sum(a.abstained for a in audits) / n,
        "mean_usefulness": sum(a.usefulness for a in audits) / n,
        "cohen": cohen([a.first for a in audits], [a.second for a in audits], 4),
    }
