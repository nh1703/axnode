import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, TypeVar

from panel import (
    Audit,
    Rating,
    Reference,
    assemble,
    counterbalance,
    note_review,
    note_sample,
    summarize_panel,
)
from pathway import Decision, Screen, audit_pathway
from protocol import Protocol, read_design
from registry import Encounter, atomic_json, read_cases

T = TypeVar("T")


def load_rows(path: Path, kind: Callable[..., T]) -> list[T]:
    result = []
    with path.open() as source:
        for line in source:
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError("Expected one object per row")
            result.append(kind(**obj))
    if not result:
        raise ValueError("No observations")
    return result


def analyse(
    action: str, rows: list[Encounter], folder: Path, spec: Protocol
) -> dict[str, Any]:
    external = [c for c in rows if c.phase == "external"]
    if action == "pathway":
        screens = load_rows(folder / "screens.jsonl", Screen)
        decisions = load_rows(folder / "decisions.jsonl", Decision)
        return audit_pathway(rows, decisions, screens, spec)
    if action == "readers":
        plan = counterbalance(external, spec)
        responses = load_rows(folder / "ratings.jsonl", Rating)
        reference = load_rows(folder / "reference.jsonl", Reference)
        data = assemble(plan, responses, reference, spec.paper)
        return summarize_panel(data, spec)
    selected = note_sample(external, spec.paper, spec.engineering.seed)
    if action == "notes":
        audits = load_rows(folder / "audit.jsonl", Audit)
        return note_review(audits, selected)
    if action != "plan":
        raise ValueError("Unknown analysis")
    sessions = counterbalance(external, spec)
    return {"sessions": [asdict(item) for item in sessions], "audit_keys": selected}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", choices=["pathway", "plan", "readers", "notes"])
    parser.add_argument("records", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    spec = read_design()
    rows = read_cases(args.records, spec.paper)
    result = analyse(args.analysis, rows, args.folder, spec)
    atomic_json(args.folder / (args.analysis + ".json"), result)


if __name__ == "__main__":
    main()
