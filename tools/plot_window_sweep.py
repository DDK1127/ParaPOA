#!/usr/bin/env python3
"""Plot k speedup against window count from the RTX 3090 benchmark CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    rows = []
    for name in ("bench_3090_window_sweep.csv", "bench_3090_transition.csv"):
        with (RESULTS / name).open(newline="") as file:
            rows.extend(csv.DictReader(file))
    by_window = {}
    for row in rows:
        window = int(row["windows"])
        k = int(row["k"])
        if k in by_window.setdefault(window, {}):
            raise ValueError(f"duplicate result: windows={window}, k={k}")
        by_window[window][k] = row

    windows = sorted(by_window)
    ks = sorted({k for results in by_window.values() for k in results if k != 1})
    if any(set(by_window[w]) != {1, *ks} for w in windows):
        raise ValueError("every window count must have the same k values, including k=1")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)
    for ax, (field, title) in zip(axes, (("total_s", "Program total"),
                                         ("kernel_s", "Program kernel stage"))):
        for k in ks:
            speedups = [float(by_window[w][1][field]) /
                        float(by_window[w][k][field]) for w in windows]
            ax.plot(windows, speedups, marker="o", linewidth=2, label=f"k={k}")
        ax.set_xscale("log")
        ax.set_xticks(windows, [str(w) for w in windows])
        ax.set_xlabel("Number of windows (30 reads each)")
        ax.set_ylabel("Speedup vs k=1")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)
    fig.suptitle("RTX 3090 benchmark: three-run medians, without profiling")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(RESULTS / f"bench_3090_speedup.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
