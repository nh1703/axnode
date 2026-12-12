import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit, logit
from scipy.stats import norm

Float = NDArray[np.float64]
Int = NDArray[np.int64]


def vector(x: ArrayLike) -> Float:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected finite vector")
    return a


def categories(y: ArrayLike, levels: int) -> Int:
    a = vector(y)
    if not np.isin(a, np.arange(levels)).all():
        raise ValueError("Outcome outside support")
    return a.astype(np.int64)


def pairs(y: ArrayLike, x: ArrayLike, bounded: bool = False) -> tuple[Int, Float]:
    labels = categories(y, 2)
    scores = vector(x)
    if len(scores) != len(labels):
        raise ValueError("Scores misaligned")
    if bounded and ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must be probabilities")
    return labels, scores


def safe_ratio(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def win_fraction(values: Float, reference: Float) -> Float:
    ordered = np.sort(reference)
    lo = np.searchsorted(ordered, values, "left")
    hi = np.searchsorted(ordered, values, "right")
    return np.asarray((lo + hi) / (2 * len(reference)), dtype=float)


def placements(y: ArrayLike, x: ArrayLike) -> tuple[Float, Float]:
    labels, scores = pairs(y, x)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if not len(pos) or not len(neg):
        raise ValueError("Both outcomes required")
    return win_fraction(pos, neg), 1 - win_fraction(neg, pos)


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float | None
    high: float | None


def gaussian_interval(
    center: float, se: float, limits: tuple[float, float] | None = None
) -> Interval:
    margin = float(norm.ppf(0.975)) * se
    left = center - margin
    right = center + margin
    if limits:
        left = max(limits[0], left)
        right = min(limits[1], right)
    return Interval(float(center), float(left), float(right))


def delong(y: ArrayLike, x: ArrayLike, other: ArrayLike | None = None) -> Interval:
    a, b = placements(y, x)
    limits = (0.0, 1.0)
    if other is not None:
        c, d = placements(y, other)
        a = a - c
        b = b - d
        limits = (-1.0, 1.0)
    point = float(a.mean())
    if min(len(a), len(b)) < 2:
        return Interval(point, None, None)
    variance = a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)
    return gaussian_interval(point, math.sqrt(variance), limits)


def auc(y: ArrayLike, x: ArrayLike) -> float:
    pos, _ = placements(y, x)
    return float(pos.mean())


def concordance(y: ArrayLike, x: ArrayLike) -> float:
    truth = categories(y, 3)
    score = vector(x)
    if len(score) != len(truth):
        raise ValueError("Different ordinal lengths")
    wins = 0.0
    total = 0
    for level in (1, 2):
        current = score[truth == level]
        lower = score[truth < level]
        if len(current) and len(lower):
            wins += float(win_fraction(current, lower).sum()) * len(lower)
            total += len(current) * len(lower)
    if not total:
        raise ValueError("No comparable pair")
    return wins / total


def curve(y: ArrayLike, x: ArrayLike) -> dict[str, list[float]]:
    truth, score = pairs(y, x)
    order = np.argsort(-score, kind="stable")
    sorted_scores = score[order]
    ends = np.r_[np.diff(sorted_scores) != 0, True]
    tp = np.cumsum(truth[order])[ends]
    fp = np.cumsum(1 - truth[order])[ends]
    if not tp[-1] or not fp[-1]:
        raise ValueError("ROC undefined")
    return {
        "threshold": sorted_scores[ends].tolist(),
        "tpr": (tp / tp[-1]).tolist(),
        "fpr": (fp / fp[-1]).tolist(),
    }


def wilson(events: int, n: int) -> Interval | None:
    if events < 0 or events > n:
        raise ValueError("Invalid event count")
    if not n:
        return None
    z = float(norm.ppf(0.975))
    p = events / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return Interval(p, max(0.0, center - half), min(1.0, center + half))


@dataclass(frozen=True)
class Table:
    tp: int
    fp: int
    tn: int
    fn: int
    cut: float

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def summarize(self) -> dict[str, Any]:
        yes = self.tp + self.fn
        no = self.tn + self.fp
        sens = wilson(self.tp, yes)
        spec = wilson(self.tn, no)
        penalty = self.cut / (1 - self.cut)
        return {
            **asdict(self),
            "sensitivity": asdict(sens) if sens else None,
            "specificity": asdict(spec) if spec else None,
            "ppv": safe_ratio(self.tp, self.tp + self.fp),
            "npv": safe_ratio(self.tn, self.tn + self.fn),
            "flags_per_100": 100 * (self.tp + self.fp) / self.n,
            "net_per_100": 100 * (self.tp - self.fp * penalty) / self.n,
            "all_per_100": 100 * (yes - no * penalty) / self.n,
            "none_per_100": 0.0,
        }


def operating(y: ArrayLike, p: ArrayLike, cut: float) -> Table:
    labels, x = pairs(y, p, True)
    if not 0 <= cut < 1:
        raise ValueError("Net benefit requires threshold below one")
    positive = x >= cut
    tn, fp, fn, tp = np.bincount(2 * labels + positive, minlength=4)
    return Table(int(tp), int(fp), int(tn), int(fn), cut)


def select_cut(y: ArrayLike, p: ArrayLike, goal: float) -> float:
    labels, x = pairs(y, p, True)
    if not 0 < goal <= 1:
        raise ValueError("Invalid sensitivity goal")
    events = np.sort(x[labels == 1])
    if not events.size:
        raise ValueError("No development events")
    from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

    k = int(
        (Decimal(str(goal)) * len(events)).to_integral_value(rounding=ROUND_CEILING)
    )
    boundary = Decimal(str(events[-k]))
    return float(boundary.quantize(Decimal("0.001"), rounding=ROUND_FLOOR))


def reliability(y: ArrayLike, p: ArrayLike) -> dict[str, Any]:
    labels, x = pairs(y, p, True)
    bins = np.minimum((10 * x).astype(int), 9)
    rows = []
    error = 0.0
    for j in range(10):
        use = bins == j
        n = int(use.sum())
        cases = int(labels[use].sum())
        average = safe_ratio(float(x[use].sum()), n)
        observed = safe_ratio(cases, n)
        if average is not None and observed is not None:
            error += abs(average - observed) * n
        rows.append(
            dict(
                lower=j / 10,
                upper=(j + 1) / 10,
                n=n,
                expected=average,
                observed=observed,
            )
        )
    return {"bins": rows, "ece": error / len(labels)}


@dataclass(frozen=True)
class Regression:
    beta: Float
    covariance: Float
    iterations: int


def logistic_fit(design: Float, y: ArrayLike) -> Regression | None:
    truth = categories(y, 2)
    if design.ndim != 2 or len(design) != len(truth) or not np.isfinite(design).all():
        raise ValueError("Invalid design")
    if np.linalg.matrix_rank(design) < design.shape[1] or np.unique(truth).size < 2:
        return None
    beta = np.zeros(design.shape[1])
    for iteration in range(80):
        eta = design @ beta
        p = expit(eta)
        gradient = design.T @ (truth - p)
        hessian = design.T @ ((p * (1 - p))[:, None] * design)
        if np.linalg.cond(hessian) > 1e12:
            return None
        step = np.linalg.solve(hessian, gradient)
        before = np.logaddexp(0, eta).sum() - truth @ eta
        scale = 1.0
        while scale > 1e-8:
            proposal = beta + scale * step
            new_eta = design @ proposal
            after = np.logaddexp(0, new_eta).sum() - truth @ new_eta
            if after <= before + 1e-10:
                break
            scale *= 0.5
        if scale <= 1e-8:
            return None
        beta = proposal
        if np.max(np.abs(step)) < 1e-8:
            return Regression(beta, np.linalg.inv(hessian), iteration + 1)
    return None


def calibration(y: ArrayLike, p: ArrayLike) -> dict[str, Any]:
    truth, prob = pairs(y, p, True)
    x = logit(np.clip(prob, 1e-7, 1 - 1e-7))
    design = np.column_stack((np.ones_like(x), x))
    fit = logistic_fit(design, truth)
    result = reliability(truth, prob)
    if fit is None:
        result.update(slope=None, intercept=None)
    else:
        result.update(slope=float(fit.beta[1]), intercept=float(fit.beta[0]))
    return result


def percentile(point: float, samples: Sequence[float]) -> Interval:
    if len(samples) < 2:
        return Interval(point, None, None)
    lo, hi = np.percentile(vector(samples), [2.5, 97.5])
    return Interval(point, float(lo), float(hi))


def paired_bootstrap(
    y: ArrayLike, a: ArrayLike, b: ArrayLike, repeats: int, seed: int
) -> Interval:
    truth, left = pairs(y, a)
    _, right = pairs(y, b)
    point = auc(truth, left) - auc(truth, right)
    rng = np.random.default_rng(seed)
    changes = []
    for _ in range(repeats):
        idx = rng.integers(len(truth), size=len(truth))
        obs = truth[idx]
        if obs.min() == obs.max():
            continue
        changes.append(auc(obs, left[idx]) - auc(obs, right[idx]))
    return percentile(point, changes)


def summarize_binary(
    y: ArrayLike, p: ArrayLike, cut: float, include_curve: bool = False
) -> dict[str, Any]:
    truth, prob = pairs(y, p, True)
    result = operating(truth, prob, cut).summarize()
    result.update(calibration(truth, prob))
    if len(np.unique(truth)) == 2:
        result["auroc"] = asdict(delong(truth, prob))
        if include_curve:
            result["roc"] = curve(truth, prob)
    else:
        result["auroc"] = None
    return result
