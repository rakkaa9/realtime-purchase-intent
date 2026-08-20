"""Generate publication-ready project figures from the module 10 JSON report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


PROJECT_BLUE = "#2563EB"
PROJECT_GREEN = "#059669"
PROJECT_ORANGE = "#D97706"
PROJECT_GRAY = "#64748B"


def _load_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS" or not report.get("all_invariants_passed"):
        raise ValueError("Module 10 report must have PASS status and valid invariants.")
    return report


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save(fig: Any, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_top_k(report: dict[str, Any], output_path: Path) -> None:
    metrics = report["overall_results"]["final_model"]["top_fraction_metrics"]
    keys = ["top_1pct", "top_5pct", "top_10pct"]
    labels = ["Top 1%", "Top 5%", "Top 10%"]
    precision = [metrics[key]["precision"] * 100 for key in keys]
    recall = [metrics[key]["recall"] * 100 for key in keys]
    lift = [metrics[key]["lift"] for key in keys]
    x = np.arange(len(labels))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.suptitle("Business value of probability ranking", fontsize=16, fontweight="bold", y=1.02)

    axes[0].bar(x - width / 2, precision, width, label="Precision", color=PROJECT_BLUE)
    axes[0].bar(x + width / 2, recall, width, label="Purchase coverage", color=PROJECT_GREEN)
    axes[0].set_title("Conversion and purchase coverage")
    axes[0].set_ylabel("Percent")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 85)
    axes[0].legend(frameon=False, loc="upper left")
    for index, value in enumerate(precision):
        axes[0].text(index - width / 2, value + 1.5, f"{value:.1f}%", ha="center", fontsize=9)
    for index, value in enumerate(recall):
        axes[0].text(index + width / 2, value + 1.5, f"{value:.1f}%", ha="center", fontsize=9)

    bars = axes[1].bar(labels, lift, color=PROJECT_ORANGE, width=0.58)
    axes[1].set_title("Lift over random selection")
    axes[1].set_ylabel("Lift (×)")
    axes[1].set_ylim(0, 36)
    for bar, value in zip(bars, lift, strict=True):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{value:.2f}×", ha="center", fontsize=9)
    _save(fig, output_path)


def plot_calibration(report: dict[str, Any], output_path: Path) -> None:
    bins = report["overall_results"]["final_model"]["calibration_bins"]
    predicted = np.array([row["mean_probability"] * 100 for row in bins])
    observed = np.array([row["observed_rate"] * 100 for row in bins])
    maximum = max(float(predicted.max()), float(observed.max())) * 1.08

    fig, ax = plt.subplots(figsize=(6.6, 5.3))
    ax.plot([0, maximum], [0, maximum], linestyle="--", color=PROJECT_GRAY, label="Perfect calibration")
    ax.plot(predicted, observed, marker="o", linewidth=2.2, color=PROJECT_BLUE, label="Final LightGBM")
    ax.set_title("Probability calibration on the sealed test period")
    ax.set_xlabel("Mean predicted purchase probability (%)")
    ax.set_ylabel("Observed purchase rate (%)")
    ax.set_xlim(0, maximum)
    ax.set_ylim(0, maximum)
    ax.legend(frameon=False, loc="upper left")
    ece = report["overall_results"]["final_model"]["expected_calibration_error_10_equal_frequency_bins"]
    ax.text(
        0.98,
        0.04,
        f"10-bin ECE = {ece:.6f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    _save(fig, output_path)


def plot_time_stability(report: dict[str, Any], output_path: Path) -> None:
    slices = report["chronological_stability"]
    labels = [f"Slice {index}" for index in range(1, len(slices) + 1)]
    auc = [row["metrics"]["roc_auc"] for row in slices]
    ap = [row["metrics"]["average_precision"] for row in slices]
    prevalence = [row["prevalence"] * 100 for row in slices]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    fig.suptitle("Chronological stability within the sealed test period", fontsize=16, fontweight="bold", y=1.02)

    axes[0].plot(x, auc, marker="o", linewidth=2.2, color=PROJECT_BLUE)
    axes[0].set_title("ROC-AUC by chronological slice")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0.90, 0.95)
    axes[0].set_ylabel("ROC-AUC")
    for index, value in enumerate(auc):
        axes[0].text(index, value + 0.0015, f"{value:.3f}", ha="center", fontsize=9)

    axes[1].plot(x, ap, marker="o", linewidth=2.2, color=PROJECT_GREEN, label="Average precision")
    axes[1].set_title("AP and base purchase rate")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0.20, 0.38)
    axes[1].set_ylabel("Average precision")
    second = axes[1].twinx()
    second.plot(x, prevalence, marker="s", linewidth=1.8, linestyle="--", color=PROJECT_ORANGE, label="Purchase rate")
    second.set_ylim(0.9, 1.6)
    second.set_ylabel("Purchase rate (%)")
    lines = axes[1].get_lines() + second.get_lines()
    axes[1].legend(lines, [line.get_label() for line in lines], frameon=False, loc="lower right")
    _save(fig, output_path)


def generate_figures(report_path: Path, output_dir: Path) -> list[Path]:
    report = _load_report(report_path.resolve())
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _style()
    paths = [
        output_dir / "top_k_business_value.png",
        output_dir / "probability_calibration.png",
        output_dir / "time_stability.png",
    ]
    plot_top_k(report, paths[0])
    plot_calibration(report, paths[1])
    plot_time_stability(report, paths[2])
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/module10_final_test_report.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/figures"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        paths = generate_figures(args.report, args.output_dir)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}")
        return 2
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
