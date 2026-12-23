#!/usr/bin/env python3
"""Pair GPU CSR alignment block sizes against the same-session 128-thread build."""

import argparse
import csv
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

from bench_gpu_resident import INPUT, RESULTS, ROOT, sha, write_csv

SIZES = (32, 64, 128, 256, 512)
CANDIDATES = (32, 64, 256, 512)
WORK = ROOT / "data/gpu_block_tuning"
DP_BUDGET = "2700000000"
INPUT_SHA = "083040e3fd32be3cd21ad34cdde0f7aa4c9f08ca24475e5181161b59e4003bfc"
OUTPUT_SHA = "7a4452f12bfef6990f1c5cfc4cb90ba77cb618d4e666040e1a5b24b48d1b9eb3"


def build_dir(size):
    return ROOT / ("build_gpu_csr_resident" if size == 128 else f"build_gpu_align_{size}")


def verify_builds():
    assert sha(INPUT) == INPUT_SHA
    expected = {"CMAKE_BUILD_TYPE": "Release", "PARAPOA_CUDA_ARCHS": "86",
                "PARAPOA_PROFILE_STAGES": "OFF", "PARAPOA_GPU_CSR_SNAPSHOT": "ON",
                "PARAPOA_PARALLEL_SCAN": "ON", "PARAPOA_PARALLEL_WINDOWS": "ON",
                "PARAPOA_WINDOWS_DYNAMIC": "ON", "PARAPOA_PARALLEL_INIT": "ON",
                "PARAPOA_PARALLEL_PACKING": "ON", "PARAPOA_PARALLEL_CONSENSUS": "ON",
                "PARAPOA_PARALLEL_UNPACKING": "ON"}
    for size in SIZES:
        cache = (build_dir(size) / "CMakeCache.txt").read_text()
        for key, value in {**expected, "PARAPOA_ALIGN_THREADS": str(size)}.items():
            if not re.search(rf"^{key}:[^=]*={value}$", cache, re.M):
                raise ValueError(f"{size}: expected {key}={value}")


def field(stderr, name):
    match = re.search(rf"^{name}\s+([0-9.]+) s", stderr, re.M)
    if not match:
        raise ValueError(f"missing {name}:\n{stderr}")
    return float(match.group(1))


def run(size, tag, check=False):
    WORK.mkdir(parents=True, exist_ok=True)
    output = WORK / f"{tag}.fa"
    batch_csv = WORK / f"{tag}_batches.csv"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8",
               OMP_DYNAMIC="FALSE", OMP_PLACES="cores", OMP_PROC_BIND="close",
               OMP_WAIT_POLICY="PASSIVE", PARAPOA_H_BUDGET_CELLS=DP_BUDGET,
               PARAPOA_BATCH_CSV=str(batch_csv))
    cmd = ["taskset", "-c", "0-7", str(build_dir(size) / "bin/poa_gpu_resident"),
           "-d", "0", "-k", "8"]
    if check:
        cmd.append("--check")
    cmd += ["-o", str(output), str(INPUT)]
    start = time.perf_counter()
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True)
    wall = time.perf_counter() - start
    match = re.search(r"^windows (\d+)\s+reads (\d+)\s+k (\d+)\s+steps (\d+)",
                      proc.stderr, re.M)
    if not match or tuple(map(int, match.groups())) != (2000, 60000, 8, 4):
        raise ValueError(proc.stderr)
    tasks = re.search(r"^tasks (\d+) batches (\d+)", proc.stderr, re.M)
    graph = re.search(r"^graph\s+([0-9.]+) nodes/window, (\d+) duplicate nodes",
                      proc.stderr, re.M)
    batches = list(csv.DictReader(batch_csv.open()))
    row = {"block_threads": size, "check": check, "input_sha256": INPUT_SHA,
           "output_sha256": sha(output), "windows": 2000, "reads": 60000,
           "k": 8, "process_wall_s": wall,
           "csr_s": field(proc.stderr, "csrgpu"),
           "alignment_s": field(proc.stderr, "kernel"),
           "total_s": field(proc.stderr, "total"),
           "peak_vram_mib": float(re.search(r"^vram_peak_mib\s+([0-9.]+)",
                                        proc.stderr, re.M).group(1)),
           "tasks": int(tasks.group(1)), "batch_count": int(tasks.group(2)),
           "dp_cells": int(re.search(r"^dp_cells\s+(\d+)", proc.stderr, re.M).group(1)),
           "nodes_per_window": float(graph.group(1)),
           "duplicate_nodes": int(graph.group(2)),
           "dp_budget_cells": int(DP_BUDGET), "gpu": 0, "cpus": "0-7",
           "cpu_threads": 8, "omp_wait_policy": "PASSIVE"}
    if row["output_sha256"] != OUTPUT_SHA:
        raise ValueError(f"{size}: FASTA SHA mismatch")
    if row["dp_cells"] != sum(int(b["dp_cells"]) for b in batches):
        raise ValueError(f"{size}: DP cell accounting mismatch")
    return row, batches


def correctness():
    rows, reference = [], None
    for size in SIZES:
        row, batches = run(size, f"check_{size}", True)
        if reference is None:
            reference = (row["duplicate_nodes"], batches)
        elif (row["duplicate_nodes"], batches) != reference:
            raise ValueError(f"{size}: graph stats or batch partition mismatch")
        rows.append(row)
        print(f"{size} threads: FASTA SHA and graph statistics match", flush=True)
    write_csv(RESULTS / "gpu_block_tuning_correctness.csv", rows)


def benchmark(repeats):
    runs, batch_rows = [], []
    for candidate in CANDIDATES:
        for size in (128, candidate):
            run(size, f"warm_{candidate}_{size}")
        for repeat in range(1, repeats + 1):
            order = (128, candidate) if repeat % 2 else (candidate, 128)
            pair = {}
            for order_in_pair, size in enumerate(order, 1):
                row, batches = run(size, f"pair_{candidate}_{repeat}_{size}")
                row.update(candidate=candidate, repeat=repeat, order_in_pair=order_in_pair)
                pair[size] = (row, batches)
                runs.append(row)
                batch_rows += [dict(candidate=candidate, repeat=repeat, block_threads=size, **b)
                               for b in batches]
                write_csv(RESULTS / "gpu_block_tuning_paired_runs.csv", runs)
                write_csv(RESULTS / "gpu_block_tuning_batches.csv", batch_rows)
            if pair[128][1] != pair[candidate][1]:
                raise ValueError(f"batch partition mismatch: {candidate} repeat {repeat}")
            baseline, tuned = pair[128][0], pair[candidate][0]
            print(f"{candidate} pair {repeat}: alignment {baseline['alignment_s']:.6f} / "
                  f"{tuned['alignment_s']:.6f} s, total {baseline['total_s']:.6f} / "
                  f"{tuned['total_s']:.6f} s", flush=True)
    summary = []
    for candidate in CANDIDATES:
        pairs = [(next(r for r in runs if r["candidate"] == candidate and r["repeat"] == i and r["block_threads"] == 128),
                  next(r for r in runs if r["candidate"] == candidate and r["repeat"] == i and r["block_threads"] == candidate))
                 for i in range(1, repeats + 1)]
        for size in (128, candidate):
            subset = [r for a, b in pairs for r in (a, b) if r["block_threads"] == size]
            summary.append({"candidate": candidate, "block_threads": size,
                            **{key + "_median": statistics.median(r[key] for r in subset)
                               for key in ("csr_s", "alignment_s", "total_s", "peak_vram_mib")},
                            "batch_count": subset[0]["batch_count"],
                            "dp_cells": subset[0]["dp_cells"]})
        summary.append({"candidate": candidate, "block_threads": "paired",
                        "alignment_speedup_median": statistics.median(a["alignment_s"] / b["alignment_s"] for a, b in pairs),
                        "total_speedup_median": statistics.median(a["total_s"] / b["total_s"] for a, b in pairs),
                        "alignment_saved_s_median": statistics.median(a["alignment_s"] - b["alignment_s"] for a, b in pairs),
                        "total_saved_s_median": statistics.median(a["total_s"] - b["total_s"] for a, b in pairs)})
    write_csv(RESULTS / "gpu_block_tuning_paired_summary.csv", summary)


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
