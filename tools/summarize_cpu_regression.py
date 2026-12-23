#!/usr/bin/env python3
"""Summarize paired CPU regression runs and draw the comparison figures."""

import csv
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STAGES = ("pack_s", "consensus_s", "total_s", "fuse_s", "toposort_s",
          "kernel_s", "unpack_s", "initgraph_s")
EDGES = (
    ("scan", "original", "scan"),
    ("windows", "scan", "scan_windows"),
    ("dynamic/no init", "scan_windows", "scan_windows_dynamic"),
    ("init/dynamic", "scan_windows_dynamic", "final"),
    ("init/static", "scan_windows", "scan_windows_init"),
    ("dynamic/init", "scan_windows_init", "final"),
    ("scan/final", "windows_dynamic_init", "final"),
)


def read(name):
    with (RESULTS / f"bench_3090_cpu_regression_{name}_runs.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (RESULTS / f"bench_3090_cpu_regression_{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(rows, phase, edge, before, after, placement, policy, threads):
    selected = [row for row in rows if row["placement"] == placement
                and row["policy"] == policy and int(row["threads"]) == threads]
    pairs = {}
    for row in selected:
        pairs.setdefault(int(row["repeat"]), {})[row["variant"]] = row
    complete = [pair for pair in pairs.values() if before in pair and after in pair]
    if len(complete) != len(pairs) or not complete:
        raise ValueError(f"incomplete pairs: {phase} {edge} {placement} {policy} {threads}")
    result = {"phase": phase, "edge": edge, "before": before, "after": after,
              "placement": placement, "policy": policy, "threads": threads,
              "n": len(complete)}
    for stage in STAGES:
        differences = [float(pair[after][stage]) - float(pair[before][stage])
                       for pair in complete]
        result[f"{stage}_before_median"] = statistics.median(
            float(pair[before][stage]) for pair in complete)
        result[f"{stage}_after_median"] = statistics.median(
            float(pair[after][stage]) for pair in complete)
        result[f"{stage}_paired_delta_median"] = statistics.median(differences)
        result[f"{stage}_positive_pairs"] = sum(value > 0 for value in differences)
    return result


def main():
    matrix = read("matrix")
    ab = read("ab")
    if len(matrix) != 16 * 2 * 3 or len(ab) != 2 * 7 * 5:
        raise ValueError(f"unexpected run count: matrix={len(matrix)}, ab={len(ab)}")
    all_hashes = {row["output_sha256"] for row in matrix + ab}
    all_inputs = {row["input_sha256"] for row in matrix + ab}
    if len(all_hashes) != 1 or len(all_inputs) != 1:
        raise ValueError("inputs or outputs differ between runs")
    results = []
    for placement in ("socket0", "cross_socket"):
        for policy in ("ACTIVE", "PASSIVE"):
            for threads in (1, 2, 4, 8):
                results.append(compare(matrix, "matrix", "all", "original", "final",
                                       placement, policy, threads))
    for policy in ("ACTIVE", "PASSIVE"):
        for edge, before, after in EDGES:
            results.append(compare(ab, "ab", edge, before, after,
                                   "socket0", policy, 8))
    write("paired", results)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for axis, stage, title in zip(axes, ("pack_s", "consensus_s"),
                                  ("Packing", "Consensus + stats")):
        for placement, policy, color, style in (
            ("socket0", "ACTIVE", "#c55a3c", "-"),
            ("socket0", "PASSIVE", "#087e8b", "-"),
            ("cross_socket", "ACTIVE", "#c55a3c", "--"),
            ("cross_socket", "PASSIVE", "#087e8b", "--"),
        ):
            group = [r for r in results if r["phase"] == "matrix"
                     and r["placement"] == placement and r["policy"] == policy]
            x = [r["threads"] for r in group]
            y = [1000 * r[f"{stage}_after_median"] for r in group]
            axis.plot(x, y, marker="o", color=color, linestyle=style,
                      label=f"{placement}, {policy}")
        axis.set_xticks((1, 2, 4, 8))
        axis.set_xlabel("OpenMP threads")
        axis.set_ylabel("Final build, stage median (ms)")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(RESULTS / f"bench_3090_cpu_regression_matrix.{suffix}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), layout="constrained")
    for axis, stage, title in zip(axes, ("pack_s", "consensus_s"),
                                  ("Packing", "Consensus + stats")):
        labels = [edge[0] for edge in EDGES]
        x = list(range(len(labels)))
        for offset, policy, color in ((-0.18, "ACTIVE", "#c55a3c"),
                                      (0.18, "PASSIVE", "#087e8b")):
            group = [r for r in results if r["phase"] == "ab" and r["policy"] == policy]
            y = [1000 * r[f"{stage}_paired_delta_median"] for r in group]
            axis.bar([v + offset for v in x], y, width=0.34, color=color, label=policy)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(x, labels, rotation=35, ha="right")
        axis.set_ylabel("After minus before, paired median (ms)")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    axes[1].legend(frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(RESULTS / f"bench_3090_cpu_regression_ab.{suffix}", dpi=180)
    plt.close(fig)

    sub = read("substages")
    fields = (("Graph packing", "graphpack_s"), ("Read packing", "readpack_s"),
              ("Task descriptors", "taskdesc_s"),
              ("Consensus generation", "consgen_s"),
              ("Graph statistics", "graphstats_s"))
    fig, axis = plt.subplots(figsize=(9.5, 4.6), layout="constrained")
    labels = [name for name, _ in fields]
    for offset, policy, color in ((-0.18, "ACTIVE", "#c55a3c"),
                                  (0.18, "PASSIVE", "#087e8b")):
        paired = {}
        for row in sub:
            if row["policy"] == policy:
                paired.setdefault(int(row["repeat"]), {})[row["variant"]] = row
        y = [1000 * statistics.median(float(pair["final"][field]) -
                                      float(pair["original"][field])
                                      for pair in paired.values()) for _, field in fields]
        axis.bar([i + offset for i in range(len(labels))], y, width=0.34,
                 color=color, label=policy)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    axis.set_ylabel("Final minus original, paired median (ms)")
    axis.set_title("Matched profiled builds: CPU substeps on socket 0")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    for suffix in ("png", "pdf"):
        fig.savefig(RESULTS / f"bench_3090_cpu_regression_substages.{suffix}", dpi=180)
    plt.close(fig)
    print(f"{len(matrix)} matrix runs, {len(ab)} A/B runs, all FASTA SHA-256 identical")
    print(RESULTS / "bench_3090_cpu_regression_paired.csv")


if __name__ == "__main__":
    main()
