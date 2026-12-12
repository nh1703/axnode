import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from protocol import Study

PHASES = ("development", "external", "usual", "silent", "open")


@dataclass(frozen=True)
class Encounter:
    key: int
    site: str
    phase: str
    week: int
    age: int
    female: bool
    right: bool
    diameter: float
    grade: int
    ductal: bool
    er: bool
    her2: bool
    ki67: float
    cortex: float
    suspicious: bool
    enhancement: float
    nodes: int
    mri_sha256: str | None = None
    biopsy_sha256: str | None = None

    @property
    def mri(self) -> bool:
        return self.mri_sha256 is not None

    @property
    def slide(self) -> bool:
        return self.biopsy_sha256 is not None

    @property
    def burden(self) -> int:
        return int(self.nodes > 0) + int(self.nodes >= 3)

    def validate(self, study: Study) -> None:
        if self.phase not in PHASES:
            raise ValueError("Unknown cohort")
        eligible = study.silent
        if self.phase == "development":
            eligible = study.development
        elif self.phase == "external":
            eligible = study.external
        if self.site not in eligible:
            raise ValueError("Wrong cohort site")
        if self.phase == "usual" and self.week >= 0:
            raise ValueError("Usual care after crossover")
        if (
            self.phase == "silent"
            and not 0 <= self.week < study.silent_months * 52 // 12
        ):
            raise ValueError("Outside silent interval")
        if self.phase == "open" and self.week < study.silent_months * 52 // 12:
            raise ValueError("Premature open phase")
        if (
            self.key < 0
            or type(self.key) is not int
            or type(self.nodes) is not int
            or self.nodes < 0
        ):
            raise ValueError("Invalid index or reference count")
        if self.grade not in (1, 2, 3) or not 18 <= self.age <= 110:
            raise ValueError("Invalid demographic or grade")
        if not 0 < self.diameter <= 200 or not 0 < self.cortex <= 30:
            raise ValueError("Lengths must be in millimetres")
        for v in (self.enhancement, self.ki67 / 100):
            if not 0 <= v <= 1:
                raise ValueError("Invalid bounded measurement")
        for digest in (self.mri_sha256, self.biopsy_sha256):
            if digest is not None and (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)
            ):
                raise ValueError("Expected lowercase SHA-256 image reference")
        for flag in (
            self.female,
            self.right,
            self.er,
            self.her2,
            self.ductal,
            self.suspicious,
        ):
            if type(flag) is not bool:
                raise TypeError("Expected boolean observation")

    def nomogram_fields(self) -> list[float]:
        return [
            self.diameter,
            float(self.grade),
            float(self.er),
            float(self.her2),
            float(self.ductal),
        ]

    def structured(self) -> list[float]:
        return self.nomogram_fields() + [
            self.age,
            self.ki67,
            self.cortex,
            float(self.suspicious),
            float(self.right),
        ]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def read_cases(path: Path, study: Study) -> list[Encounter]:
    records = []
    seen = set()
    with path.open() as stream:
        for line in stream:
            case = Encounter(**json.loads(line))
            case.validate(study)
            if case.key in seen:
                raise ValueError("Case overlap")
            seen.add(case.key)
            records.append(case)
    if not records:
        raise ValueError("Empty cohort")
    return records


def counts(records: list[Encounter]) -> dict[str, Any]:
    groups: dict[str, list[Encounter]] = defaultdict(list)
    for case in records:
        groups[case.phase].append(case)
        groups[case.phase + "." + case.site].append(case)
        if case.phase in ("usual", "silent", "open"):
            groups["implementation"].append(case)
    result = {}
    for group, rows in groups.items():
        strata = Counter(c.burden for c in rows)
        result[group] = {
            "total": len(rows),
            "strata": [strata[i] for i in range(3)],
            "age_quartiles": np.percentile(
                [c.age for c in rows], [25, 50, 75]
            ).tolist(),
            "diameter_quartiles": np.percentile(
                [c.diameter for c in rows], [25, 50, 75]
            ).tolist(),
            "grade_three": sum(c.grade == 3 for c in rows),
            "female": sum(c.female for c in rows),
            "ductal": sum(c.ductal for c in rows),
            "er_positive": sum(c.er for c in rows),
            "her2_positive": sum(c.her2 for c in rows),
            "missing_mri": sum(not c.mri for c in rows),
            "missing_slide": sum(not c.slide for c in rows),
        }
    return result


def validate_accrual(records: list[Encounter], study: Study) -> None:
    for phase, mapping in (
        ("development", study.development),
        ("external", study.external),
        ("silent", study.silent),
    ):
        observed = Counter(c.site for c in records if c.phase == phase)
        if observed != mapping:
            raise ValueError("Unexpected site accrual in " + phase)
    for phase, size in (("open", study.open), ("usual", study.usual)):
        if sum(c.phase == phase for c in records) != size:
            raise ValueError("Unexpected phase size")


def folds(
    records: list[Encounter], n: int, seed: int
) -> Iterator[tuple[list[Encounter], list[Encounter]]]:
    by_site: dict[str, list[Encounter]] = defaultdict(list)
    keys = set()
    for case in records:
        if case.phase != "development" or case.key in keys:
            raise ValueError("Fold contamination")
        keys.add(case.key)
        by_site[case.site].append(case)
    if n < 2 or not keys or min(map(len, by_site.values())) < n:
        raise ValueError("Insufficient fold support")
    rng = np.random.default_rng(seed)
    held: list[list[Encounter]] = [[] for _ in range(n)]
    for site in sorted(by_site):
        ordered = sorted(by_site[site], key=lambda c: c.key)
        offset = int(rng.integers(n))
        for i, idx in enumerate(rng.permutation(len(ordered))):
            held[(i + offset) % n].append(ordered[idx])
    for j, valid in enumerate(held):
        train = [c for i, part in enumerate(held) if i != j for c in part]
        yield train, valid
