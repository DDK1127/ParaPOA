#!/usr/bin/env python3
"""Plot the direct original-versus-final 3090 A/B from its per-run CSV."""

import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    with (RESULTS / "bench_3090_final_ab_runs.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    repeats = sorted({int(row["repeat"]) for row in rows})
    if len(rows) != 2 * len(repeats):
        raise ValueError("expected one original and one final result per repeat")
    by_variant = {}
    for variant in ("original", "final"):
        by_repeat = {int(row["repeat"]): row for row in rows if row["variant"] == variant}
        if set(by_repeat) != set(repeats):
            raise ValueError(f"missing or duplicate {variant} result")
        by_variant[variant] = by_repeat
    for repeat in repeats:
        if by_variant["original"][repeat]["output_sha256"] != by_variant["final"][repeat]["output_sha256"]:
            raise ValueError(f"FASTA mismatch at repeat {repeat}")

    colors = {"original": "#68778b", "final": "#087e8b"}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), layout="constrained")
    ax = axes[0]
    for variant in ("original", "final"):
        times = [float(by_variant[variant][repeat]["total_s"]) for repeat in repeats]
        ax.plot(repeats, times, marker="o", markersize=5, linewidth=2,
                label=variant.capitalize(), color=colors[variant])
    ax.set_xticks(repeats)
    ax.set_xlabel("Paired repetition")
    ax.set_ylabel("Program total (s)")
    ax.set_title("End-to-end time, same session")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)

    labels = ["GPU kernel", "CPU fusion", "CPU toposort", "CPU packing", "CPU consensus"]
    fields = ["kernel_s", "fuse_s", "toposort_s", "pack_s", "consensus_s"]
    positions = np.arange(len(labels))
    width = 0.36
    ax = axes[1]
    for offset, variant in ((-width / 2, "original"), (width / 2, "final")):
        medians = [statistics.median(float(row[field]) for row in by_variant[variant].values())
                   for field in fields]
        bars = ax.barh(positions + offset, medians, height=width, color=colors[variant],
                       label=variant.capitalize())
        for bar, value in zip(bars, medians):
            ax.text(value + 0.035, bar.get_y() + bar.get_height() / 2,
                    f"{value:.2f}", va="center", fontsize=8)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 2.75)
    ax.set_xlabel("Stage median (s)")
    ax.set_title("Stage times, same session")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.suptitle("ParaPOA on RTX 3090: 2,000 windows, k=8; six paired runs")
    for suffix in ("png", "pdf"):
        fig.savefig(RESULTS / f"bench_3090_final_ab.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
