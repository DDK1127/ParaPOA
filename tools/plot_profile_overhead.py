#!/usr/bin/env python3
"""Show paired profiling deltas beside the two historical cross-run gaps."""

import csv
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONDITIONS = ("script_like", "socket0_script", "socket0_passive")
LABELS = ("Unpinned\nwait unset", "Socket 0\nwait unset", "Socket 0\npassive")
STAGES = (("total_s", "Program total"), ("fuse_s", "Fusion incl. init"),
          ("toposort_s", "Toposort"))


def read(name):
    with (RESULTS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    runs = read("bench_3090_profile_overhead_runs.csv")
    runs += read("bench_3090_profile_overhead_socket0_script_runs.csv")
    old = [r for r in read("bench_3090_final_ab_runs.csv") if r["variant"] == "final"]
    profile = [r for r in read("bench_3090_window_scaling_profile_runs.csv")
               if r["windows"] == "2000"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0), layout="constrained")
    for axis, (stage, title) in zip(axes, STAGES):
        old_gap = (statistics.median(float(r[stage]) for r in profile) -
                   statistics.median(float(r[stage]) for r in old)) * 1000
        axis.axhline(old_gap, linestyle="--", linewidth=1.3, color="#b04a36",
                     label="Historical cross-run gap")
        for i, condition in enumerate(CONDITIONS):
            group = [r for r in runs if r["condition"] == condition]
            pairs = {}
            for row in group:
                pairs.setdefault(int(row["repeat"]), {})[row["variant"]] = row
            if len(pairs) != 5 or any(set(pair) != {"on", "off"} for pair in pairs.values()):
                raise ValueError(f"incomplete pairs: {condition}")
            deltas = [(float(pair["on"][stage]) - float(pair["off"][stage])) * 1000
                      for pair in pairs.values()]
            axis.scatter([i - 0.12 + j * 0.06 for j in range(5)], deltas,
                         s=24, color="#087e8b", zorder=3)
            median = statistics.median(deltas)
            axis.plot([i - 0.2, i + 0.2], [median, median],
                      color="#143b48", linewidth=3,
                      label="Paired median" if i == 0 else None)
        axis.axhline(0, color="black", linewidth=0.7)
        axis.set_xticks(range(3), LABELS)
        axis.set_title(title)
        axis.set_ylabel("ON − OFF (ms)")
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("RTX 3090, 2,000 windows, k=8, eight CPU threads")
    for extension in ("png", "pdf"):
        fig.savefig(RESULTS / f"bench_3090_profile_overhead.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
