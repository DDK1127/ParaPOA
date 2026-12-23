#!/usr/bin/env python3
"""Plot RTX 3090 window scalability from the profiled five-run CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STEM = "bench_3090_window_scaling_profile"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(RESULTS / f"{name}.{extension}", dpi=180)
    plt.close(fig)


def main():
    summary = read_csv(RESULTS / f"{STEM}.csv")
    raw = read_csv(RESULTS / f"{STEM}_runs.csv")
    windows = [int(row["windows"]) for row in summary]
    if windows != sorted(set(windows)):
        raise ValueError("summary windows must be unique and increasing")
    for row in summary:
        selected = [r for r in raw if int(r["windows"]) == int(row["windows"])]
        if len(selected) != int(row["repeats"]):
            raise ValueError(f"missing raw runs for {row['windows']} windows")

    x = list(range(len(windows)))
    labels = [f"{count:,}" for count in windows]
    color = "#087e8b"
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), layout="constrained")
    ax = axes[0, 0]
    total = [float(row["total_s"]) for row in summary]
    low, high = [], []
    for row, median in zip(summary, total):
        samples = [float(r["total_s"]) for r in raw
                   if int(r["windows"]) == int(row["windows"])]
        low.append(median - min(samples))
        high.append(max(samples) - median)
    ax.errorbar(x, total, yerr=[low, high], marker="o", capsize=3,
                linewidth=2, color=color, label="Median; min–max")
    base = windows.index(500) if 500 in windows else 0
    ax.plot(x, [total[base] * count / windows[base] for count in windows],
            linestyle="--", color="#9b7653", label=f"Linear from {windows[base]:,}")
    ax.set_ylabel("Program total (s)")
    ax.set_title("Runtime scaling")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    throughput = [float(row["reads_per_s"]) for row in summary]
    ax.plot(x, throughput, marker="o", linewidth=2, color=color)
    ax.set_ylabel("Reads/s, program timer")
    ax.set_title("Throughput")
    ax.set_ylim(bottom=0)

    ax = axes[1, 0]
    peak = [float(row["vram_peak_mib"]) / 1024 for row in summary]
    ax.plot(x, peak, marker="o", linewidth=2, color=color)
    ax.set_ylabel("Observed peak used VRAM (GiB)")
    ax.set_title("GPU memory after allocation")
    ax.set_ylim(bottom=0)

    ax = axes[1, 1]
    batches = [int(row["batches"]) for row in summary]
    ax.bar(x, batches, color=color, width=0.58)
    for position, count in zip(x, batches):
        ax.text(position, count + 0.6, str(count), ha="center", fontsize=8)
    ax.set_ylim(0, max(batches) * 1.15)
    ax.set_ylabel("GPU batches")
    ax.set_title("Batch count")

    for ax in axes.flat:
        ax.set_xticks(x, labels)
        ax.set_xlabel("Windows")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("ParaPOA on RTX 3090: k=8, 8 CPU threads, 30 reads/window")
    save(fig, STEM + "_overview")

    panels = [
        ("Packing", [("Graph packing", "graphpack_s"), ("Read packing", "readpack_s"),
                      ("Task descriptors", "taskdesc_s"), ("Batch sizing", "batchsize_s")]),
        ("Fusion", [("Read fusion", "readfuse_s"), ("Graph initialization", "initgraph_s")]),
        ("Consensus", [("Consensus generation", "consgen_s"),
                       ("Graph statistics", "graphstats_s")]),
        ("Other stages", [("Topological sort", "toposort_s"),
                          ("GPU kernel", "kernel_s"), ("H2D + D2H", None),
                          ("Unpacking", "unpack_s")]),
    ]
    colors = ["#087e8b", "#d88b4a", "#68778b", "#7b9f75"]
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.4), layout="constrained")
    for ax, (title, lines) in zip(axes.flat, panels):
        for index, (label, field) in enumerate(lines):
            values = [(float(row[field]) if field else
                       float(row["h2d_s"]) + float(row["d2h_s"])) * 1000 / int(row["windows"])
                      for row in summary]
            ax.plot(x, values, marker="o", linewidth=2, color=colors[index], label=label)
        ax.set_title(title)
        ax.set_ylabel("Stage time per window (ms)")
        ax.set_xticks(x, labels)
        ax.set_xlabel("Windows")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Stage scaling: each value is a five-run median divided by window count")
    save(fig, STEM + "_stages")


if __name__ == "__main__":
    main()
