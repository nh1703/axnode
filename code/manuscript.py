from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from protocol import Study, read_design
from registry import Encounter, atomic_json, counts, read_cases, validate_accrual


@dataclass(frozen=True)
class Check:
    field: str
    page: int
    status: str
    observed: Any
    expected: Any


def pages(path: Path) -> list[str]:
    process = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"], capture_output=True, check=True
    )
    raw = process.stdout.decode("utf-8")
    return [p for p in raw.split("\f") if p.strip()]


def normalize(s: str) -> str:
    return " ".join(s.replace("−", "-").split()).casefold()


def match(text: str, pattern: str) -> str:
    found = re.search(pattern, text, flags=re.MULTILINE | re.IGNORECASE)
    if found is None:
        raise ValueError("Missing manuscript field " + pattern)
    return found.group(1)


def number(text: str) -> int:
    return int(text.replace(",", ""))


def comparison(name: str, page: int, source: Any, configured: Any) -> Check:
    status = "PASS" if source == configured else "FAIL"
    return Check(name, page, status, source, configured)


@dataclass(frozen=True)
class Composition:
    label: str
    n: int
    negative: int
    intermediate: int
    high: int

    def check_total(self) -> Check:
        return comparison(
            self.label + ".partition",
            4,
            self.negative + self.intermediate + self.high,
            self.n,
        )


def composition_table(page: str) -> dict[str, Composition]:
    pattern = r"^\s*(Site [A-H]|Concurrent usual care \(pre-go-live\)|Silent-mode phase|Open-label phase|All six sites|All two sites)\s+([\d,]+)\s+([\d,]+)\s+\([\d.]+\)\s+([\d,]+)\s+\([\d.]+\)\s+([\d,]+)\s+\("
    rows = {}
    for result in re.finditer(pattern, page, re.MULTILINE):
        label, *fields = result.groups()
        if label in rows:
            raise ValueError("Duplicate composition label")
        n, a, b, c = map(number, fields)
        rows[label] = Composition(label, n, a, b, c)
    if not rows:
        raise ValueError("Composition table missing")
    return rows


def compare_registry(
    rows: list[Encounter], table: dict[str, Composition], study: Study
) -> dict[str, Any]:
    validate_accrual(rows, study)
    observed = counts(rows)
    groups = {
        "development": "All six sites",
        "external": "All two sites",
        "usual": "Concurrent usual care (pre-go-live)",
        "silent": "Silent-mode phase",
        "open": "Open-label phase",
    }
    for cohort, sites in (
        ("development", study.development),
        ("external", study.external),
    ):
        for site in sites:
            groups[cohort + "." + site] = "Site " + site
    result = {}
    for key, label in groups.items():
        ref = table[label]
        if ref.check_total().status != "PASS" or ref.n != observed[key]["total"]:
            raise ValueError("Inconsistent Table 1 denominator for " + key)
        source = [ref.negative, ref.intermediate, ref.high]
        current = observed[key]["strata"]
        delta = [a - b for a, b in zip(current, source, strict=True)]
        result[key] = {
            "n": ref.n,
            "table_1": source,
            "local_registry": current,
            "difference": delta,
            "difference_percentage_points": [100 * d / ref.n for d in delta],
        }
    return {
        "reference": "Table 1, published aggregate counts",
        "strata": ["0", "1-2", "3+"],
        "groups": result,
    }


def enrollment_checks(doc: list[str], p: Study) -> list[Check]:
    table = composition_table(doc[3])
    checks = [row.check_total() for row in table.values()]
    for group, sites, label in (
        ("development", p.development, "All six sites"),
        ("external", p.external, "All two sites"),
    ):
        subset = [table["Site " + s] for s in sites]
        counts = {s: table["Site " + s].n for s in sites}
        checks.append(comparison(group, 4, counts, sites))
        total = table[label]
        for field in ("n", "negative", "intermediate", "high"):
            observed = sum(getattr(row, field) for row in subset)
            checks.append(
                comparison(group + "." + field, 4, observed, getattr(total, field))
            )
    for label, value in (
        ("Concurrent usual care (pre-go-live)", p.usual),
        ("Silent-mode phase", sum(p.silent.values())),
        ("Open-label phase", p.open),
    ):
        checks.append(comparison(label, 4, table[label].n, value))
    silent = re.findall(r"^\s*Site ([ADF])\s+(\d+)\s+\d+\s+[\d.]+\s+\d+", doc[8], re.M)
    checks.append(
        comparison(
            "silent.sites", 9, {site: int(count) for site, count in silent}, p.silent
        )
    )
    return checks


def design_checks(doc: list[str], p: Study) -> list[Check]:
    model, metrics, monitor = map(normalize, doc[15:18])
    checks = []
    for label, pattern, expected in (
        (
            "high_goal",
            r"high-burden threshold was set to the value giving (\d+)%",
            p.high_goal,
        ),
        (
            "any_goal",
            r"threshold was set to the value giving (\d+)% sensitivity, which",
            p.any_goal,
        ),
    ):
        source = float(match(metrics, pattern)) / 100
        checks.append(comparison(label, 17, source, expected))
    for label, pattern, expected in (
        ("high_cut", r"out-of-fold predictions, which is (0\.\d+)", p.high_cut),
        ("any_cut", r"sensitivity, which is (0\.\d+)", p.any_cut),
    ):
        checks.append(comparison(label, 17, float(match(metrics, pattern)), expected))
    words = {"five": 5, "six": 6, "forty-eight": 48, "ten": 10, "four": 4}
    for name, page, text, expression, target in (
        ("views", 16, model, r"([a-z-]+) randomized views were generated", p.views),
        ("folds", 17, metrics, r"site-stratified ([a-z]+)-fold", p.folds),
        ("bins", 17, metrics, r"calibration error over ([a-z]+) fixed bins", 10),
        ("washout", 12, normalize(doc[11]), r"([a-z]+)-week washout", p.washout_weeks),
    ):
        value = words[match(text, expression)]
        checks.append(comparison(name, page, value, target))
    for name, pattern, expected in (
        ("recent_events", r"most recent (\d+) high-burden", p.recent_events),
        (
            "sensitivity_floor",
            r"sensitivity falls below ([\d.]+) over",
            p.sensitivity_floor,
        ),
        ("consecutive_months", r"for (\d+) consecutive months", p.consecutive_months),
        ("silent_months", r"with a (\d+)-month silent-mode phase", p.silent_months),
    ):
        checks.append(comparison(name, 18, float(match(monitor, pattern)), expected))
    reader = normalize(doc[11])
    checks.append(
        comparison(
            "readers",
            12,
            number(match(reader, r"study: (\d+) breast surgeons")),
            p.readers,
        )
    )
    checks.append(
        comparison(
            "reader_balance",
            12,
            number(match(reader, r"cases \((\d+) pn0")),
            p.per_class,
        )
    )
    checks.append(
        comparison(
            "audit_sample",
            12,
            number(match(reader, r"audited on ([\d,]+)")),
            p.note_sample,
        )
    )
    return checks


def arithmetic_checks(doc: list[str], p: Study) -> list[Check]:
    checks = []
    table = composition_table(doc[3])
    silent = table["Silent-mode phase"]
    opened = table["Open-label phase"]
    external = table["All two sites"]
    implementation = normalize(doc[8])
    change = normalize(doc[10])
    pre = normalize(doc[4])
    high = number(match(change, r"high-burden events scored (\d+)"))
    detected = number(match(change, r"flagged at the threshold (\d+)"))
    missed = number(match(change, r"not flagged \(harm class 2\) (\d+)"))
    false_high = number(
        match(change, r"false-high flags, share of scored encounters (\d+)")
    )
    silent_flags = number(match(implementation, r"frozen threshold (\d+) of"))
    open_flags = number(match(implementation, r"(\d+) alerts were raised"))
    checks.append(comparison("high_events", 11, high, silent.high + opened.high))
    checks.append(comparison("misses_and_flags", 11, missed + detected, high))
    checks.append(
        comparison("all_flags", 9, open_flags + silent_flags, detected + false_high)
    )
    changes = number(match(change, r"plan change attributed to the score (\d+)"))
    down = number(match(change, r"de-escalation (\d+)"))
    up = number(match(change, r"\bescalation (\d+) [\d.]+ upfront"))
    cancelled = number(match(change, r"upfront dissection cancelled (\d+)"))
    imaging = number(match(change, r"secondary imaging cancelled (\d+)"))
    checks.append(comparison("change_direction", 11, changes, up + down))
    checks.append(comparison("cancellations", 11, down, cancelled + imaging))
    added = number(match(change, r"imaging added (\d+)"))
    aspirations = number(match(change, r"aspiration added (\d+)"))
    both = match(change, r"and ([a-z]+) encounters received both")
    overlap = {"six": 6}[both]
    checks.append(comparison("joint_actions", 11, up, added + aspirations - overlap))
    checks.append(
        comparison(
            "added_imaging",
            11,
            added,
            number(match(change, r"additional axillary imaging (\d+)")),
        )
    )
    checks.append(
        comparison(
            "added_aspiration",
            11,
            aspirations,
            number(match(change, r"additional fine-needle aspiration (\d+)")),
        )
    )
    eligible = number(match(implementation, r"of ([\d,]+)\);"))
    score_count = number(match(implementation, r"of eligible encounters \(([\d,]+) of"))
    no_score = number(match(implementation, r"the (\d+) abstentions"))
    checks.append(comparison("score_count", 9, score_count, silent.n + opened.n))
    checks.append(comparison("eligible_screens", 9, eligible, score_count + no_score))
    missing = number(match(implementation, r"(\d+) for an absent axillary"))
    unresolved = number(match(implementation, r"(\d+) for laterality"))
    late = number(match(implementation, r"(\d+) for a report filed"))
    checks.append(
        comparison("abstention_partition", 9, no_score, missing + unresolved + late)
    )
    external_flags = number(match(pre, r"cohort produced (\d+) flags"))
    checks.extend(operating_arithmetic(external, pre, external_flags, p.high_cut, 5))
    checks.extend(
        operating_arithmetic(silent, implementation, silent_flags, p.high_cut, 9)
    )
    return checks


def operating_arithmetic(
    row: Composition, source: str, flags: int, cut: float, page: int
) -> list[Check]:
    sensitivity = float(match(source, r"a sensitivity of (0\.\d+)"))
    specificity = float(match(source, r"a specificity of (0\.\d+)"))
    predictive = float(match(source, r"positive predictive value of (0\.\d+)"))
    benefit = float(
        match(source, r"net benefit (?:at that threshold was |of )([\d.]+) per 100")
    )
    hits = round(row.high * sensitivity)
    incorrect = flags - hits
    nonevents = row.n - row.high
    metrics = {
        "sensitivity": (sensitivity, round(hits / row.high, 3)),
        "specificity": (specificity, round(1 - incorrect / nonevents, 3)),
        "ppv": (predictive, round(hits / flags, 3)),
        "net_benefit": (
            benefit,
            round(100 * (hits - incorrect * cut / (1 - cut)) / row.n, 1),
        ),
    }
    return [
        comparison(row.label + "." + key, page, reported, computed)
        for key, (reported, computed) in metrics.items()
    ]


def symbols(folder: Path) -> dict[str, dict[str, int]]:
    index = {}
    for file in sorted(folder.rglob("*.py")):
        tree = ast.parse(file.read_text())
        definitions = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                definitions[node.name] = node.lineno
                if isinstance(node, ast.ClassDef):
                    for child in node.body:
                        if isinstance(child, ast.FunctionDef):
                            definitions[node.name + "." + child.name] = child.lineno
        index[file.relative_to(folder).as_posix()] = definitions
    return index


def claim_checks(
    doc: list[str], mapping: dict[str, Any], folder: Path
) -> list[dict[str, Any]]:
    index = symbols(folder)
    results = []
    ids = set()
    for claim in mapping["claims"]:
        key = claim["id"]
        if key in ids:
            raise ValueError("Duplicate claim")
        ids.add(key)
        source = normalize(" ".join(doc[i - 1] for i in claim["pages"]))
        anchors = [text for text in claim["anchors"] if normalize(text) not in source]
        missing = []
        locations = {}
        for ref in claim["code"]:
            file, item = ref.split(":")
            line = index.get(file, {}).get(item)
            if line is None:
                missing.append(ref)
            else:
                locations[ref] = line
        if not claim["anchors"]:
            raise ValueError("Unanchored claim")
        status = "FAIL" if anchors or missing else "PASS"
        results.append(
            {
                "id": key,
                "source_and_symbols": status,
                "missing_text": anchors,
                "missing_symbols": missing,
                "lines": locations,
            }
        )
    return results


def inspect_source(pdf: Path, mapping: dict[str, Any], folder: Path) -> dict[str, Any]:
    doc = pages(pdf)
    p = read_design().paper
    title = " ".join(doc[0].strip().splitlines()[:3])
    title = " ".join(title.split())
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    checks = [
        comparison(
            "title_digest",
            1,
            hashlib.sha256(title.encode()).hexdigest(),
            mapping["title_sha256"],
        ),
        comparison("digest", 1, digest, mapping["sha256"]),
        comparison(
            "patient_records_accessed",
            15,
            "no patient record was accessed" in normalize(doc[14]),
            True,
        ),
        comparison(
            "patient_data_excluded",
            20,
            "this paper analyses no patient data" in normalize(doc[19]),
            True,
        ),
        *enrollment_checks(doc, p),
        *design_checks(doc, p),
        *arithmetic_checks(doc, p),
    ]
    anchors = claim_checks(doc, mapping, folder)
    return {
        "pages": len(doc),
        "design": [asdict(c) for c in checks],
        "links": anchors,
        "failed_design": [c.field for c in checks if c.status == "FAIL"],
        "failed_links": [r["id"] for r in anchors if r["source_and_symbols"] == "FAIL"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paper", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--records", type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    mapping = json.loads((root.parent / "claim_to_code.json").read_text())
    report = inspect_source(args.paper, mapping, root)
    if args.records is not None:
        if args.output.resolve() == args.records.resolve():
            raise ValueError("Audit output would overwrite the registry")
        if not report["failed_design"]:
            study = read_design().paper
            rows = read_cases(args.records, study)
            report["distribution_review"] = compare_registry(
                rows, composition_table(pages(args.paper)[3]), study
            )
            report["distribution_review"]["registry_sha256"] = hashlib.sha256(
                args.records.read_bytes()
            ).hexdigest()
    atomic_json(args.output, report)
    if report["failed_links"] or report["failed_design"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
