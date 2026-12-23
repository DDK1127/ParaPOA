#!/usr/bin/env python3
"""Compare the resident linked-list and GPU CSR snapshot builds on RTX 3090."""

import argparse
import csv
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

from bench_gpu_resident import INPUT, RESULTS, ROOT, sha, write_csv

BUILDS = {"linked": ROOT / "build_cpu_opt_gpu_resident",
          "csr": ROOT / "build_gpu_csr_resident"}
WORK = ROOT / "data/gpu_csr_experiment"
DP_BUDGET = "2700000000"
EXPECTED_INPUT = "083040e3fd32be3cd21ad34cdde0f7aa4c9f08ca24475e5181161b59e4003bfc"
EXPECTED_K8 = "7a4452f12bfef6990f1c5cfc4cb90ba77cb618d4e666040e1a5b24b48d1b9eb3"


def verify_builds():
    for variant, build in BUILDS.items():
        cache = (build / "CMakeCache.txt").read_text()
        expected = {"CMAKE_BUILD_TYPE": "Release", "PARAPOA_CUDA_ARCHS": "86",
                    "PARAPOA_PROFILE_STAGES": "OFF", "PARAPOA_PARALLEL_SCAN": "ON",
                    "PARAPOA_PARALLEL_WINDOWS": "ON", "PARAPOA_WINDOWS_DYNAMIC": "ON",
                    "PARAPOA_PARALLEL_INIT": "ON", "PARAPOA_PARALLEL_PACKING": "ON",
                    "PARAPOA_PARALLEL_CONSENSUS": "ON", "PARAPOA_PARALLEL_UNPACKING": "ON",
                    "PARAPOA_GPU_CSR_SNAPSHOT": "ON" if variant == "csr" else "OFF"}
        for name, value in expected.items():
            if not re.search(r"^" + name + r":[^=]*=" + value + r"$", cache, re.M):
                raise ValueError(f"{variant}: expected {name}={value}")
    if sha(INPUT) != EXPECTED_INPUT:
        raise ValueError("input SHA-256 changed")


def parse_seconds(stderr, key):
    match = re.search(r"^" + key + r"\s+([0-9.]+) s", stderr, re.M)
    if not match:
        raise ValueError(f"missing {key}:\n{stderr}")
    return float(match.group(1))


def run(variant, k, check, tag):
    WORK.mkdir(parents=True, exist_ok=True)
    output = WORK / f"{tag}.fa"
    batches = WORK / f"{tag}_batches.csv"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8",
               OMP_DYNAMIC="FALSE", OMP_PLACES="cores", OMP_PROC_BIND="close",
               OMP_WAIT_POLICY="PASSIVE", PARAPOA_H_BUDGET_CELLS=DP_BUDGET,
               PARAPOA_BATCH_CSV=str(batches))
    binary = BUILDS[variant] / "bin/poa_gpu_resident"
    cmd = ["taskset", "-c", "0-7", str(binary), "-d", "0", "-k", str(k)]
    if check:
        cmd.append("--check")
    cmd += ["-o", str(output), str(INPUT)]
    start = time.perf_counter()
    proc = subprocess.run(cmd, text=True, capture_output=True, env=env, check=True)
    wall = time.perf_counter() - start
    header = re.search(r"^windows (\d+)\s+reads (\d+)\s+k (\d+)\s+steps (\d+)",
                       proc.stderr, re.M)
    if not header or tuple(map(int, header.groups()[:3])) != (2000, 60000, k):
        raise ValueError(proc.stderr)
    batch_rows = list(csv.DictReader(batches.open()))
    row = {"variant": variant, "k": k, "check": check,
           "input_sha256": EXPECTED_INPUT, "output_sha256": sha(output),
           "windows": 2000, "reads": 60000, "steps": int(header.group(4)),
           "process_wall_s": wall, "csr_s": parse_seconds(proc.stderr, "csrgpu"),
           "kernel_s": parse_seconds(proc.stderr, "kernel"),
           "total_s": parse_seconds(proc.stderr, "total"),
           "peak_vram_mib": float(re.search(r"^vram_peak_mib\s+([0-9.]+)",
                                          proc.stderr, re.M).group(1)),
           "dp_cells": int(re.search(r"^dp_cells\s+(\d+)", proc.stderr, re.M).group(1))}
    task_match = re.search(r"^tasks (\d+) batches (\d+)", proc.stderr, re.M)
    graph_match = re.search(r"^graph\s+([0-9.]+) nodes/window, (\d+) duplicate nodes",
                            proc.stderr, re.M)
    row.update(tasks=int(task_match.group(1)), batch_count=int(task_match.group(2)),
               nodes_per_window=float(graph_match.group(1)),
               duplicate_nodes=int(graph_match.group(2)),
               gpu=0, cpu_threads=8, cpus="0-7", omp_wait_policy="PASSIVE",
               dp_budget_cells=int(DP_BUDGET))
    if row["batch_count"] != len(batch_rows) or row["dp_cells"] != sum(int(b["dp_cells"]) for b in batch_rows):
        raise ValueError("batch diagnostics disagree with run totals")
    return row, batch_rows


def correctness():
    rows = []
    for k in (1, 2, 4, 8):
        pair = {}
        for variant in ("linked", "csr"):
            row, _ = run(variant, k, True, f"check_{variant}_k{k}")
            rows.append(row)
            pair[variant] = row
        assert pair["linked"]["output_sha256"] == pair["csr"]["output_sha256"]
        assert pair["linked"]["duplicate_nodes"] == pair["csr"]["duplicate_nodes"]
        if k == 8:
            assert pair["linked"]["output_sha256"] == EXPECTED_K8
        print(f"k={k}: FASTA and graph stats match", flush=True)
    write_csv(RESULTS / "gpu_csr_correctness.csv", rows)


def benchmark(repeats):
    for variant in ("linked", "csr"):
        row, _ = run(variant, 8, False, f"warm_{variant}")
        assert row["output_sha256"] == EXPECTED_K8
    rows, batch_rows = [], []
    for repeat in range(1, repeats + 1):
        order = ("linked", "csr") if repeat % 2 else ("csr", "linked")
        pair = {}
        for run_order, variant in enumerate(order, 1):
            row, batches = run(variant, 8, False, f"pair{repeat}_{variant}")
            assert row["output_sha256"] == EXPECTED_K8
            row.update(repeat=repeat, run_order=run_order)
            rows.append(row)
            pair[variant] = (row, batches)
            batch_rows += [dict(repeat=repeat, variant=variant, **b) for b in batches]
            write_csv(RESULTS / "gpu_csr_paired_runs.csv", rows)
            write_csv(RESULTS / "gpu_csr_batch_partitions.csv", batch_rows)
        if pair["linked"][1] != pair["csr"][1]:
            raise ValueError(f"batch partition differs in pair {repeat}")
        a, b = pair["linked"][0], pair["csr"][0]
        print(f"pair {repeat}: kernel {a['kernel_s']:.6f}/{b['kernel_s']:.6f}, "
              f"CSR {b['csr_s']:.6f}, total {a['total_s']:.6f}/{b['total_s']:.6f}", flush=True)
    summary = []
    for variant in ("linked", "csr"):
        subset = [r for r in rows if r["variant"] == variant]
        summary.append({"variant": variant, **{key + "_median": statistics.median(r[key] for r in subset)
                                             for key in ("csr_s", "kernel_s", "total_s", "peak_vram_mib")},
                        "batch_count": subset[0]["batch_count"], "dp_cells": subset[0]["dp_cells"]})
    pairs = [(next(r for r in rows if r["variant"] == "linked" and r["repeat"] == i),
              next(r for r in rows if r["variant"] == "csr" and r["repeat"] == i))
             for i in range(1, repeats + 1)]
    summary.append({"variant": "paired", "kernel_saved_s_median": statistics.median(a["kernel_s"] - b["kernel_s"] for a, b in pairs),
                    "net_total_saved_s_median": statistics.median(a["total_s"] - b["total_s"] for a, b in pairs),
                    "net_alignment_saved_s_median": statistics.median(a["kernel_s"] - b["kernel_s"] - b["csr_s"] for a, b in pairs)})
    write_csv(RESULTS / "gpu_csr_paired_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    verify_builds()
    if not args.skip_correctness:
        correctness()
    if not args.skip_benchmark:
        benchmark(args.repeats)
