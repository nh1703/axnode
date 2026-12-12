from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from documents import WITHHOLD

INK = "#1b3349"
ORANGE = "#b44b25"
GREEN = "#027461"
SLATE = "#53657c"


def prepare(width: float, height: float, count: int) -> tuple[Figure, list[Axes]]:
    canvas = Figure(figsize=(width, height), layout="constrained")
    axes = list(canvas.subplots(1, count, squeeze=False)[0])
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(SLATE)
        ax.grid(axis="y", color="#e3e8ea", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK, labelsize=9)
    return canvas, axes


def export(canvas: Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    label = "Axillary nodal burden"
    canvas.suptitle(label, color=SLATE, fontsize=10, ha="left", x=0.01)
    canvas.savefig(folder / (name + ".png"), dpi=210, metadata={"Software": None})
    canvas.clear()


def draw_roc(ax: Axes, high: dict[str, Any]) -> None:
    curve = high.get("roc")
    if curve is None:
        raise ValueError("External ROC unavailable")
    sensitivity = high["sensitivity"]
    specificity = high["specificity"]
    auc = high["auroc"]
    ax.plot([0, 1], [0, 1], color=SLATE, lw=1, ls="--")
    ax.plot(
        [0, *curve["fpr"]],
        [0, *curve["tpr"]],
        color=GREEN,
        lw=2,
        label=f"AUROC {auc['estimate']:.3f}",
    )
    ax.scatter(
        1 - specificity["estimate"],
        sensitivity["estimate"],
        color=ORANGE,
        s=42,
        zorder=5,
        label=f"Threshold {high['cut']:.3f}",
    )
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="Sensitivity")
    ax.set_title("External discrimination", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right")
    ax.set_aspect("equal")


def draw_calibration(ax: Axes, tables: dict[str, Any]) -> None:
    cohorts = [
        ("Out of fold", tables["internal"], SLATE, "o"),
        ("External", tables["external"], GREEN, "s"),
        ("Silent", tables["silent"]["pooled"], ORANGE, "^"),
    ]
    ax.plot([0, 1], [0, 1], color=SLATE, lw=1, ls="--")
    for name, group, color, marker in cohorts:
        bins = group["high"]["bins"]
        observed = [b for b in bins if b["n"]]
        x = [b["expected"] for b in observed]
        y = [b["observed"] for b in observed]
        ax.plot(x, y, label=name, marker=marker, color=color, markersize=5, lw=1.3)
    ax.set_title("High burden calibration", loc="left", color=INK)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean estimated probability",
        ylabel="Observed proportion",
    )
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="upper left")


def performance(tables: dict[str, Any], folder: Path) -> None:
    canvas, (a, b) = prepare(9, 4.8, 2)
    draw_roc(a, tables["external"]["high"])
    draw_calibration(b, tables)
    export(canvas, folder, "discrimination")


def dot_intervals(
    ax: Axes,
    names: Sequence[str],
    readings: Sequence[dict[str, Any] | None],
    offset: float,
    label: str,
    color: str,
) -> None:
    points = []
    positions = []
    for i, item in enumerate(readings):
        if item is None:
            continue
        position = i + offset
        if item["low"] is not None and item["high"] is not None:
            ax.hlines(position, item["low"], item["high"], lw=1.1, color=color)
        points.append(item["estimate"])
        positions.append(position)
    ax.scatter(points, positions, label=label, color=color, s=22, zorder=4)
    ax.set_yticks(range(len(names)), labels=names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUROC for three or more nodes")
    ax.axvline(0.5, color=SLATE, ls=":", lw=0.8)


def stability(full: dict[str, Any], control: dict[str, Any], folder: Path) -> None:
    if full["data"] != control["data"]:
        raise ValueError("Incompatible analyses")
    sites = sorted(full["stability"]["sites"])
    if sites != sorted(control["stability"]["sites"]):
        raise ValueError("Incompatible sites")
    canvas, (a, b) = prepare(11, 5.2, 2)
    for name, tables, color, offset in (
        ("Full", full, GREEN, -0.12),
        ("No randomization", control, ORANGE, 0.12),
    ):
        estimates = [tables["stability"]["sites"][s]["auroc"] for s in sites]
        withheld = [tables["withholding"][s]["high"]["auroc"] for s in WITHHOLD]
        dot_intervals(a, sites, estimates, offset, name, color)
        dot_intervals(
            b,
            ["All", "No MRI", "Reports", "Biopsy images", "Structured"],
            withheld,
            offset,
            name,
            color,
        )
    a.set_title("Internal folds and external sites", loc="left", color=INK)
    b.set_title("External source withholding", loc="left", color=INK)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, ncol=2)
    export(canvas, folder, "stability")


def management_plot(report: dict[str, Any], folder: Path) -> None:
    canvas, (ax,) = prepare(7, 4.4, 1)
    table = report["management"]
    fields = ["secondary_imaging", "upfront_dissection", "sentinel_only"]
    names = ["Secondary imaging", "Upfront dissection", "Sentinel only"]
    x = np.arange(len(fields))
    for offset, key, color, label in (
        (-0.18, "usual", SLATE, "Usual care"),
        (0.18, "open", GREEN, "Open label"),
    ):
        shares = [table[k][key] for k in fields]
        bars = ax.bar(x + offset, shares, width=0.33, label=label, color=color)
        ax.bar_label(
            bars, labels=[f"{100 * s:.1f}%" for s in shares], padding=3, fontsize=9
        )
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylabel("Share of encounters")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Management by phase", color=INK, loc="left")
    export(canvas, folder, "management")


def decision_curve(tables: dict[str, Any], folder: Path) -> None:
    grid = tables["operating_points"]
    canvas, (left, right) = prepare(10, 4.3, 2)
    cuts = [r["cut"] for r in grid]
    for key, label, color in (
        ("net_per_100", "Model", GREEN),
        ("all_per_100", "Flag all", ORANGE),
        ("none_per_100", "Flag none", SLATE),
    ):
        left.plot(cuts, [r[key] for r in grid], label=label, color=color)
    right.plot(
        cuts, [r["flags_per_100"] for r in grid], label="Flags per 100", color=SLATE
    )
    if all(r["sensitivity"] is not None for r in grid):
        right.plot(
            cuts,
            [100 * r["sensitivity"]["estimate"] for r in grid],
            label="Sensitivity (%)",
            color=GREEN,
        )
    left.set_ylabel("Net benefit per 100")
    right.set_ylabel("Rate per 100")
    for ax in (left, right):
        ax.axvline(tables["external"]["high"]["cut"], ls="--", color=INK, lw=0.8)
        ax.set_xlabel("High burden threshold")
        ax.legend(frameon=False)
    export(canvas, folder, "thresholds")


def render(folder: Path) -> None:
    tables = json.loads((folder / "full" / "analysis.json").read_text())
    destination = folder / "figures"
    performance(tables, destination)
    decision_curve(tables, destination)
    control = folder / "no_randomization" / "analysis.json"
    if control.exists():
        stability(tables, json.loads(control.read_text()), destination)
    pathway = folder / "pathway.json"
    if pathway.exists():
        management_plot(json.loads(pathway.read_text()), destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    render(args.folder)


if __name__ == "__main__":
    main()
