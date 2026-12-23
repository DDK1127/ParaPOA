#!/usr/bin/env python3
"""Plot the five paired OFF-profile runs for each CPU optimization."""

import csv
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VARIANTS = ("packing", "consensus", "unpacking", "all")
LABELS = ("Packing", "Consensus + stats", "Unpacking", "All three")
STAGES = (("pack_s", "Packing"), ("consensus_s", "Consensus"),
          ("unpack_s", "Unpacking"), ("fuse_s", "Fusion incl. init"))


def pairs(rows, variant):
    selected = [row for row in rows if row["comparison"] == variant]
    result = []
    for repeat in range(1, 6):
        pair = {row["variant"]: row for row in selected if int(row["repeat"]) == repeat}
        if set(pair) != {"baseline", variant}:
            raise ValueError(f"incomplete pair: {variant} {repeat}")
        result.append((pair["baseline"], pair[variant]))
    return result


def main():
    with (RESULTS / "bench_3090_cpu_postprocess_runs.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if any(row["profile_stages"] != "OFF" for row in rows):
        raise ValueError("formal comparisons must have PROFILE_STAGES=OFF")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    ax = axes[0]
    ax.axhline(1, color="black", linewidth=0.8)
    for i, variant in enumerate(VARIANTS):
        speedups = [float(b["total_s"]) / float(o["total_s"]) for b, o in pairs(rows, variant)]
        ax.scatter(np.linspace(i - 0.12, i + 0.12, 5), speedups,
                   color="#087e8b", s=28, zorder=3)
        median = statistics.median(speedups)
        ax.plot([i - 0.24, i + 0.24], [median, median], color="#143b48", linewidth=3)
        ax.text(i, median + 0.04, f"{median:.3f}×", ha="center", fontsize=9)
    ax.set_xticks(range(4), LABELS)
    ax.set_ylabel("Paired total speedup (baseline / optimized)")
    ax.set_ylim(0.87, 1.8)
    ax.set_title("Five interleaved pairs per comparison")
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1]
    x = np.arange(4)
    width = 0.19
    colors = ("#087e8b", "#d1852d", "#785caa", "#a53f45")
    for j, (stage, label) in enumerate(STAGES):
        savings = []
        for variant in VARIANTS:
            deltas = [float(b[stage]) - float(o[stage]) for b, o in pairs(rows, variant)]
            savings.append(statistics.median(deltas))
        ax.bar(x + (j - 1.5) * width, savings, width, label=label, color=colors[j])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Median paired stage saving (s)")
    ax.set_title("Positive values mean less time")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.suptitle("RTX 3090 · 2,000 windows · k=8 · 8 CPU threads · socket 0 · PASSIVE")
    for extension in ("png", "pdf"):
        fig.savefig(RESULTS / f"bench_3090_cpu_postprocess.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
