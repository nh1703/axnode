from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np

from endpoints import gaussian_interval, logistic_fit, percentile, safe_ratio, wilson
from protocol import Protocol, Study
from registry import Encounter


@dataclass(frozen=True)
class Screen:
    key: int
    site: str
    month: int
    phase: str
    prior_operation: bool
    recurrence: bool
    in_situ: bool
    neoadjuvant: bool
    outside_scan: bool
    resolved: bool
    biopsy: bool
    ultrasound: bool
    filed_before: bool
    latency_seconds: float | None
    minutes_before: float | None

    def reason(self) -> str:
        rules = (
            (self.prior_operation, "prior_operation"),
            (self.recurrence, "recurrence"),
            (self.in_situ, "in_situ"),
            (self.neoadjuvant, "neoadjuvant"),
            (self.outside_scan, "outside_scan"),
            (not self.resolved, "laterality"),
            (not self.biopsy, "missing_biopsy"),
            (not self.ultrasound, "missing_ultrasound"),
            (not self.filed_before, "late_filing"),
        )
        return next((reason for value, reason in rules if value), "scored")

    def validate(self, study: Study) -> None:
        if self.phase not in ("silent", "open") or self.site not in study.silent:
            raise ValueError("Not an implementation screen")
        if not 0 <= self.month < study.months:
            raise ValueError("Month outside study window")
        if self.reason() == "scored":
            if self.latency_seconds is None or self.minutes_before is None:
                raise ValueError("Scored record missing timing")
            if (
                not math.isfinite(self.minutes_before)
                or not math.isfinite(self.latency_seconds)
                or self.latency_seconds < 0
            ):
                raise ValueError("Invalid filing interval")
        elif self.minutes_before is not None or self.latency_seconds is not None:
            raise ValueError("Timing attached to unscored record")


def coverage(rows: Sequence[Screen]) -> dict[str, Any]:
    reasons = Counter(s.reason() for s in rows)
    excluded = sum(
        reasons[r]
        for r in (
            "prior_operation",
            "recurrence",
            "in_situ",
            "neoadjuvant",
            "outside_scan",
        )
    )
    eligible = len(rows) - excluded
    scored = reasons.pop("scored", 0)
    interval = wilson(scored, eligible)
    latency = [r.latency_seconds for r in rows if r.latency_seconds is not None]
    lead = [r.minutes_before for r in rows if r.minutes_before is not None]
    return {
        "screened": len(rows),
        "eligible_including_unresolved": eligible,
        "eligible_excluding_unresolved": eligible - reasons["laterality"],
        "scored": scored,
        "coverage": asdict(interval) if interval else None,
        "resolved_only_coverage": safe_ratio(scored, eligible - reasons["laterality"]),
        "reasons": dict(reasons),
        "median_latency_s": float(np.median(latency)) if latency else None,
        "p95_latency_s": float(np.percentile(latency, 95)) if latency else None,
        "median_lead_min": float(np.median(lead)) if lead else None,
        "before_meeting": safe_ratio(sum(t > 0 for t in lead), len(lead)),
    }


def screening_report(screens: list[Screen], study: Study) -> dict[str, Any]:
    by_site: dict[str, list[Screen]] = defaultdict(list)
    by_month: dict[str, list[Screen]] = defaultdict(list)
    seen = set()
    for row in screens:
        row.validate(study)
        if row.key in seen:
            raise ValueError("Duplicate screen")
        seen.add(row.key)
        by_site[row.site].append(row)
        by_month[f"{row.site}-{row.month:02d}"].append(row)
    return {
        "pooled": coverage(screens),
        "site": {k: coverage(v) for k, v in by_site.items()},
        "month": {k: coverage(v) for k, v in by_month.items()},
    }


@dataclass(frozen=True)
class Decision:
    key: int
    month: int
    flagged: bool | None
    planned_dissection: bool
    planned_imaging: bool
    planned_aspiration: bool
    upfront: bool
    imaging: bool
    aspiration: bool
    sentinel_only: bool
    frozen_positive: bool
    dissection: bool
    confirmed: bool
    attributed: bool
    days: float
    swelling: bool | None

    def validate(self, c: Encounter, study: Study) -> None:
        if c.key != self.key or c.phase not in ("usual", "silent", "open"):
            raise ValueError("Decision outside implementation cohort")
        if (self.flagged is None) != (c.phase == "usual"):
            raise ValueError("Missing or unexpected flag")
        if not 0 <= self.month < study.months:
            raise ValueError("Decision month outside observation window")
        if self.attributed and c.phase != "open":
            raise ValueError("Attribution requires visible score")
        if self.upfront and not self.dissection:
            raise ValueError("Upfront procedure not recorded")
        if self.sentinel_only and self.dissection:
            raise ValueError("Conflicting surgical endpoints")
        if not math.isfinite(self.days) or self.days < 0:
            raise ValueError("Invalid decision interval")
        if self.attributed and not self.actions():
            raise ValueError("Attribution without a change")

    def actions(self) -> list[str]:
        changes = []
        for name, before, after in (
            ("dissection", self.planned_dissection, self.upfront),
            ("imaging", self.planned_imaging, self.imaging),
            ("aspiration", self.planned_aspiration, self.aspiration),
        ):
            if before != after:
                changes.append(("added_" if after else "cancelled_") + name)
        return changes

    def direction(self) -> str:
        if not self.attributed:
            return "unattributed"
        actions = self.actions()
        if all(a.startswith("added") for a in actions):
            return "escalation"
        if all(a.startswith("cancelled") for a in actions):
            return "de_escalation"
        return "mixed"


@dataclass(frozen=True)
class Visit:
    case: Encounter
    decision: Decision


def link_decisions(
    cases: list[Encounter], decisions: list[Decision], study: Study
) -> list[Visit]:
    lookup = {c.key: c for c in cases if c.phase in ("usual", "silent", "open")}
    visits = []
    for item in decisions:
        if item.key not in lookup:
            raise ValueError("Unmatched or repeated decision")
        case = lookup.pop(item.key)
        item.validate(case, study)
        visits.append(Visit(case, item))
    if lookup:
        raise ValueError("Incomplete implementation endpoint data")
    return visits


def attribution(visits: Sequence[Visit]) -> dict[str, Any]:
    rows = [v.decision for v in visits if v.case.phase == "open"]
    changes = [d for d in rows if d.attributed]
    directions = Counter(d.direction() for d in changes)
    actions = Counter(item for d in changes for item in d.actions())
    combined = sum(
        "added_imaging" in d.actions() and "added_aspiration" in d.actions()
        for d in changes
    )
    return {
        "open": len(rows),
        "changed": len(changes),
        "share": safe_ratio(len(changes), len(rows)),
        "directions": dict(directions),
        "actions": dict(actions),
        "both_added": combined,
    }


def safety_register(visits: Sequence[Visit]) -> dict[str, Any]:
    post = [v for v in visits if v.case.phase != "usual"]
    high = [v.decision for v in post if v.case.nodes >= 3]
    missed = [d for d in high if not d.flagged]
    rescued = [d for d in missed if d.frozen_positive and d.dissection]
    untreated = [d for d in high if not d.dissection]
    false_high = [v.decision for v in post if v.case.nodes < 3 and v.decision.flagged]
    changes = [d for d in false_high if d.attributed]
    return {
        "scored": len(post),
        "high": len(high),
        "flagged": len(high) - len(missed),
        "missed": len(missed),
        "frozen_rescue": len(rescued),
        "withheld": len(untreated),
        "false_high": len(false_high),
        "false_high_share": safe_ratio(len(false_high), len(post)),
        "added_imaging": sum("added_imaging" in d.actions() for d in changes),
        "added_aspiration": sum("added_aspiration" in d.actions() for d in changes),
        "unconfirmed_added_dissection": sum(
            "added_dissection" in d.actions() and not d.confirmed for d in changes
        ),
    }


def monthly_sensitivity(
    visits: Sequence[Visit], study: Study
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[Visit]] = defaultdict(list)
    for visit in visits:
        if visit.case.phase != "usual":
            groups[visit.case.site].append(visit)
    output = {}
    for site, group in groups.items():
        events: deque[bool] = deque(maxlen=study.recent_events)
        ordered = sorted(
            group, key=lambda v: (v.decision.month, v.case.week, v.case.key)
        )
        by_month: dict[int, list[Visit]] = defaultdict(list)
        for visit in ordered:
            by_month[visit.decision.month].append(visit)
        streak = 0
        timeline = []
        for month in range(min(by_month), max(by_month) + 1):
            new_events = 0
            for visit in by_month[month]:
                if visit.case.nodes >= 3:
                    events.append(bool(visit.decision.flagged))
                    new_events += 1
            rate = None
            if len(events) == study.recent_events and by_month[month]:
                rate = sum(events) / len(events)
            below = rate is not None and rate < study.sensitivity_floor
            streak = streak + 1 if below else 0
            timeline.append(
                {
                    "month": month,
                    "events": new_events,
                    "observed": len(events),
                    "rolling_sensitivity": rate,
                    "consecutive": streak,
                    "review_criterion": streak >= study.consecutive_months,
                }
            )
        output[site] = timeline
    return output


def adjusted_odds(
    visits: Sequence[Visit], event: Callable[[Decision], bool]
) -> dict[str, float | None] | None:
    if not visits or any(v.case.phase == "silent" for v in visits):
        raise ValueError("Expected pre and open comparison")
    sites = sorted(set(v.case.site for v in visits))
    matrix = []
    labels = []
    for v in visits:
        c = v.case
        row = [
            1.0,
            float(c.phase == "open"),
            c.diameter / 10.0,
            float(c.grade == 2),
            float(c.grade == 3),
            float(c.right),
        ]
        row.extend(float(c.site == s) for s in sites[1:])
        matrix.append(row)
        labels.append(event(v.decision))
    fit = logistic_fit(np.asarray(matrix), labels)
    if fit is None:
        return None
    se = math.sqrt(float(fit.covariance[1, 1]))
    interval = gaussian_interval(float(fit.beta[1]), se)
    if interval.high is None or interval.high > 700:
        return None
    return {
        k: math.exp(v) if v is not None else None for k, v in asdict(interval).items()
    }


def difference(
    first: Sequence[float],
    second: Sequence[float],
    repeats: int,
    seed: int,
    median: bool = False,
) -> dict[str, Any] | None:
    if not first or not second:
        return None
    rng = np.random.default_rng(seed)
    left = np.asarray(first, dtype=float)
    right = np.asarray(second, dtype=float)

    def statistic(a: np.ndarray[Any, Any]) -> float:
        return float(np.median(a) if median else np.mean(a))

    changes = []
    for _ in range(repeats):
        a = rng.choice(left, len(left))
        b = rng.choice(right, len(right))
        changes.append(statistic(b) - statistic(a))
    a0 = statistic(left)
    b0 = statistic(right)
    return {
        "usual": a0,
        "open": b0,
        "change": asdict(percentile(b0 - a0, changes)),
        "observed": [len(left), len(right)],
    }


def management(
    visits: Sequence[Visit], spec: Protocol, restricted: bool
) -> dict[str, Any]:
    pre = [
        v
        for v in visits
        if v.case.phase == "usual" and (not restricted or v.case.week >= -8)
    ]
    post = [v for v in visits if v.case.phase == "open"]
    if not pre or not post:
        raise ValueError("Missing comparison arm")
    fit = spec.engineering
    table: dict[str, Any] = {"usual_n": len(pre), "open_n": len(post)}
    endpoints: dict[str, Callable[[Decision], bool]] = {
        "secondary_imaging": lambda d: d.imaging,
        "upfront_dissection": lambda d: d.upfront,
        "sentinel_only": lambda d: d.sentinel_only,
    }
    for name, fn in endpoints.items():
        baseline = [float(fn(v.decision)) for v in pre]
        intervention = [float(fn(v.decision)) for v in post]
        table[name] = difference(baseline, intervention, fit.resamples, fit.seed)
        if name != "sentinel_only":
            table[name]["adjusted_or"] = adjusted_odds(pre + post, fn)
    table["decision_days"] = difference(
        [v.decision.days for v in pre],
        [v.decision.days for v in post],
        fit.resamples,
        fit.seed,
        True,
    )
    observed = []
    for group in (pre, post):
        observed.append(
            [
                float(v.decision.swelling)
                for v in group
                if v.decision.swelling is not None
            ]
        )
    table["swelling"] = difference(observed[0], observed[1], fit.resamples, fit.seed)
    table["capture"] = sum(map(len, observed)) / (len(pre) + len(post))
    return table


def audit_pathway(
    cases: list[Encounter],
    decisions: list[Decision],
    screens: list[Screen],
    spec: Protocol,
) -> dict[str, Any]:
    visits = link_decisions(cases, decisions, spec.paper)
    accepted = {
        (s.key, s.site, s.phase, s.month) for s in screens if s.reason() == "scored"
    }
    expected = {
        (v.case.key, v.case.site, v.case.phase, v.decision.month)
        for v in visits
        if v.case.phase != "usual"
    }
    if accepted != expected:
        raise ValueError("Coverage ledger and scored cases disagree")
    return {
        "screening": screening_report(screens, spec.paper),
        "safety": safety_register(visits),
        "monthly": monthly_sensitivity(visits, spec.paper),
        "change": attribution(visits),
        "management": management(visits, spec, False),
        "eight_weeks": management(visits, spec, True),
        "followup_fraction": safe_ratio(
            sum(v.decision.swelling is not None for v in visits), len(visits)
        ),
    }
