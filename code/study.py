from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from comparisons import (
    OOF,
    Readout,
    average,
    compare,
    model_comparison,
    prevalence_shift,
    primary_target,
    prospective,
    site_transfer,
    strata,
    thresholds,
    thresholds_grid,
)
from documents import WITHHOLD
from fitting import Runtime, Trainer, cohort_digest, runtime
from protocol import VARIANTS, Protocol, read_design
from registry import (
    Encounter,
    atomic_json,
    counts,
    folds,
    read_cases,
    validate_accrual,
)


@dataclass
class Trial:
    dev: Readout
    external: dict[str, Readout]
    silent: Readout
    member_results: list[dict[str, Any]]

    def tables(self, spec: Protocol) -> dict[str, Any]:
        paper = spec.paper
        full = self.external["all"]
        withholding = {name: self.external[name].summary(paper) for name in WITHHOLD}
        drift = {
            key: prevalence_shift(self.external[key], 0.02, paper.high_cut)
            for key in ("all", "synonym", "template")
        }
        return {
            "internal": self.dev.summary(paper),
            "derived_cuts": thresholds(self.dev, paper),
            "external": full.summary(paper, curve=True),
            "operating_points": thresholds_grid(full, paper),
            "silent": prospective(self.silent, paper),
            "stability": site_transfer(self.dev, full, paper),
            "withholding": withholding,
            "prevalence_and_wording": drift,
            "individual_members": self.member_results,
            "external_slices": strata(full, paper),
        }


def fit_folds(
    rows: list[Encounter], spec: Protocol, rt: Runtime, destination: Path, resume: bool
) -> Trial:
    p = spec.paper
    development = [c for c in rows if c.phase == "development"]
    external = [c for c in rows if c.phase == "external"]
    silent = [c for c in rows if c.phase == "silent"]
    oof = OOF(development)
    members: dict[str, list[Readout]] = defaultdict(list)
    prospective_members = []
    individual = []
    split = folds(development, p.folds, spec.engineering.seed)
    for i, (train, valid) in enumerate(split):
        trainer = Trainer(spec, rt, i)
        location = destination / f"fold_{i}"
        trainer.fit(train, location, resume)
        held = Readout.align(valid, trainer.validation(valid))
        oof.include(i, train, held)
        for label in WITHHOLD:
            values = trainer.validation(external, label)
            members[label].append(Readout.align(external, values))
        for shift in ("synonym", "template"):
            shifted = trainer.validation(external, shift=shift)
            members[shift].append(Readout.align(external, shifted))
        prospective_members.append(Readout.align(silent, trainer.validation(silent)))
        individual.append(members["all"][-1].summary(p))
        if rt.primary:
            atomic_json(
                location / "partition.json",
                {
                    "train": cohort_digest(train),
                    "held_out": cohort_digest(valid),
                    "n": len(valid),
                },
            )
        del trainer
    readings = {name: average(group) for name, group in members.items()}
    return Trial(
        oof.collect(p.folds), readings, average(prospective_members), individual
    )


def experiment(
    rows: list[Encounter],
    spec: Protocol,
    rt: Runtime,
    folder: Path,
    resume: bool,
    suite: bool,
) -> None:
    validate_accrual(rows, spec.paper)
    if rt.primary:
        atomic_json(folder / "composition.json", counts(rows))
    reference = None
    names = list(VARIANTS) if suite else [spec.engineering.variant]
    for name in names:
        variant = spec.experiment(name)
        target = folder / name
        result = fit_folds(rows, variant, rt, target, resume)
        if rt.primary:
            tables = result.tables(variant)
            tables["protocol"] = variant.fingerprint()
            tables["data"] = cohort_digest(rows)
            external = result.external["all"]
            if name == "full":
                reference = result
                baselines = model_comparison(result.dev.records, external, spec)
                tables["comparators"] = baselines
                tables["criterion_with_proxy"] = primary_target(external, baselines)
            elif reference is not None:
                tables["full_minus_variant"] = {
                    key: compare(reference.external[key], result.external[key], spec)
                    for key in WITHHOLD
                }
            atomic_json(target / "analysis.json", tables)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "suite"])
    parser.add_argument("records", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("runs"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    spec = read_design(args.set)
    data = read_cases(args.records, spec.paper)
    with runtime() as rt:
        experiment(data, spec, rt, args.folder, args.resume, args.action == "suite")


if __name__ == "__main__":
    main()
