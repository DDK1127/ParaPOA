#!/usr/bin/env python3
"""Paired int32/int16 resident DP tests, with fixed cells and fixed bytes."""
import argparse
import csv
import os
import re
import statistics
import subprocess
from pathlib import Path

from bench_gpu_resident import INPUT, ROOT, sha, write_csv

BUILDS = {32: ROOT / "build_gpu_csr_resident/bin/poa_gpu_resident",
          16: ROOT / "build_gpu_dp16/bin/poa_gpu_resident"}
WORK = ROOT / "data/gpu_dp16_experiment"
RESULTS = ROOT / "results"
INPUT_SHA = "083040e3fd32be3cd21ad34cdde0f7aa4c9f08ca24475e5181161b59e4003bfc"
CELLS = 2700000000
BYTES = CELLS * 4


def verify_builds():
    assert sha(INPUT) == INPUT_SHA
    expected = {"CMAKE_BUILD_TYPE": "Release", "PARAPOA_CUDA_ARCHS": "86",
                "PARAPOA_PROFILE_STAGES": "OFF", "PARAPOA_GPU_CSR_SNAPSHOT": "ON",
                "PARAPOA_ALIGN_THREADS": "128", "PARAPOA_PARALLEL_SCAN": "ON",
                "PARAPOA_PARALLEL_WINDOWS": "ON", "PARAPOA_WINDOWS_DYNAMIC": "ON",
                "PARAPOA_PARALLEL_INIT": "ON", "PARAPOA_PARALLEL_PACKING": "ON",
                "PARAPOA_PARALLEL_CONSENSUS": "ON", "PARAPOA_PARALLEL_UNPACKING": "ON"}
    for bits, binary in BUILDS.items():
        cache = (binary.parents[1] / "CMakeCache.txt").read_text()
        for key, value in {**expected, "PARAPOA_DP_INT16": "ON" if bits == 16 else "OFF"}.items():
            assert re.search(rf"^{key}:[^=]*={value}$", cache, re.M), (bits, key)


def number(stderr, key):
    match = re.search(rf"^{re.escape(key)}\s+([0-9.]+)", stderr, re.M)
    if not match:
        raise ValueError(f"missing {key}: {stderr}")
    return float(match.group(1))


def run(bits, regime, k, tag, check=False, extra=()):
    WORK.mkdir(parents=True, exist_ok=True)
    output = WORK / f"{tag}.fa"
    batches_file = WORK / f"{tag}_batches.csv"
    sizes_file = WORK / f"{tag}_graph_sizes.csv"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8",
               OMP_DYNAMIC="FALSE", OMP_PLACES="cores", OMP_PROC_BIND="close",
               OMP_WAIT_POLICY="PASSIVE", PARAPOA_BATCH_CSV=str(batches_file))
    env.pop("PARAPOA_H_BUDGET_CELLS", None)
    env.pop("PARAPOA_H_BUDGET_BYTES", None)
    if check:
        env["PARAPOA_GRAPH_SIZES_CSV"] = str(sizes_file)
    env["PARAPOA_H_BUDGET_CELLS" if regime == "cells" else "PARAPOA_H_BUDGET_BYTES"] = str(
        CELLS if regime == "cells" else BYTES)
    cmd = ["taskset", "-c", "0-7", str(BUILDS[bits]), "-d", "0", "-k", str(k)]
    if check:
        cmd.append("--check")
    cmd += list(extra) + ["-o", str(output), str(INPUT)]
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True)
    batch_rows = list(csv.DictReader(batches_file.open()))
    graph = re.search(r"^graph\s+([0-9.]+) nodes/window, (\d+) duplicate nodes", proc.stderr, re.M)
    row = dict(bits=bits, regime=regime, k=k, check=check,
               input_sha256=INPUT_SHA, output_sha256=sha(output),
               alignment_s=number(proc.stderr, "kernel"), total_s=number(proc.stderr, "total"),
               csr_s=number(proc.stderr, "csrgpu"), peak_vram_mib=number(proc.stderr, "vram_peak_mib"),
               batch_count=int(re.search(r"^tasks \d+ batches (\d+)", proc.stderr, re.M).group(1)),
               dp_cells=int(number(proc.stderr, "dp_cells")),
               fallback_rounds=int(number(proc.stderr, "dp_int32_fallback_rounds")),
               nodes_per_window=float(graph.group(1)), duplicate_nodes=int(graph.group(2)),
               budget_cells=CELLS if regime == "cells" else BYTES // (bits // 8),
               budget_bytes=CELLS * (bits // 8) if regime == "cells" else BYTES,
               gpu=0, cpus="0-7", cpu_threads=8, omp_wait_policy="PASSIVE")
    if check:
        graph_rows = list(csv.DictReader(sizes_file.open()))
        final_step = max(int(g["step"]) for g in graph_rows)
        last = [g for g in graph_rows if int(g["step"]) == final_step]
        assert len(last) == 2000
        row["nodes_total"] = sum(int(g["nodes"]) for g in last)
    assert row["batch_count"] == len(batch_rows)
    assert row["dp_cells"] == sum(int(b["dp_cells"]) for b in batch_rows)
    return row, batch_rows


def correctness():
    rows = []
    for k in (1, 2, 4, 8):
        pair = {}
        for bits in (32, 16):
            row, _ = run(bits, "cells", k, f"check_k{k}_{bits}", check=True)
            pair[bits] = row
            rows.append(row)
        assert pair[16]["output_sha256"] == pair[32]["output_sha256"]
        assert pair[16]["duplicate_nodes"] == pair[32]["duplicate_nodes"]
        assert pair[16]["nodes_total"] == pair[32]["nodes_total"]
        assert pair[16]["fallback_rounds"] == 0
        print(f"k={k}: FASTA and graph statistics match", flush=True)
    pair = {}
    for bits in (32, 16):
        pair[bits], _ = run(bits, "cells", 8, f"fallback_{bits}", check=True,
                            extra=("-m", "100"))
        rows.append(pair[bits])
    assert pair[16]["fallback_rounds"] == 4
    assert pair[16]["output_sha256"] == pair[32]["output_sha256"]
    assert pair[16]["duplicate_nodes"] == pair[32]["duplicate_nodes"]
    assert pair[16]["nodes_total"] == pair[32]["nodes_total"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8",
               OMP_WAIT_POLICY="PASSIVE", PARAPOA_H_BUDGET_CELLS=str(CELLS))
    env.pop("PARAPOA_H_BUDGET_BYTES", None)
    rejected = subprocess.run(["taskset", "-c", "0-7", str(BUILDS[16]), "-d", "0",
                               "-k", "8", "-m", "1000000", "-o",
                               str(WORK / "rejected.fa"), str(INPUT)],
                              env=env, text=True, capture_output=True)
    assert rejected.returncode != 0 and "scoring exceeds safe int32 DP range" in rejected.stderr
    write_csv(RESULTS / "gpu_dp16_correctness.csv", rows)
    write_csv(RESULTS / "gpu_dp16_range_checks.csv", [
        dict(match_score=100, result="int32 fallback", fallback_rounds=pair[16]["fallback_rounds"],
             output_sha256=pair[16]["output_sha256"]),
        dict(match_score=1000000, result="rejected", exit_code=rejected.returncode,
             message="scoring exceeds safe int32 DP range")])
    print("out-of-range score: four rounds fell back to int32 and matched; unsafe int32 rejected", flush=True)


def benchmark(repeats):
    rows, batches = [], []
    for regime in ("cells", "bytes"):
        for bits in (32, 16):
            run(bits, regime, 8, f"warm_{regime}_{bits}")
        for repeat in range(1, repeats + 1):
            pair = {}
            for order, bits in enumerate((32, 16) if repeat % 2 else (16, 32), 1):
                row, batch = run(bits, regime, 8, f"pair_{regime}_{repeat}_{bits}")
                assert row["fallback_rounds"] == 0
                row.update(repeat=repeat, run_order=order)
                rows.append(row)
                pair[bits] = (row, batch)
                batches.extend(dict(regime=regime, repeat=repeat, bits=bits, **b) for b in batch)
                write_csv(RESULTS / "gpu_dp16_paired_runs.csv", rows)
                write_csv(RESULTS / "gpu_dp16_batches.csv", batches)
            a, b = pair[32], pair[16]
            assert a[0]["output_sha256"] == b[0]["output_sha256"]
            assert a[0]["duplicate_nodes"] == b[0]["duplicate_nodes"]
            assert a[0]["dp_cells"] == b[0]["dp_cells"]
            if regime == "cells":
                assert [{k: v for k, v in r.items() if k != "dp_storage_bits"} for r in a[1]] == [
                    {k: v for k, v in r.items() if k != "dp_storage_bits"} for r in b[1]]
            print(f"{regime} pair {repeat}: alignment {a[0]['alignment_s']:.6f}/{b[0]['alignment_s']:.6f}; "
                  f"total {a[0]['total_s']:.6f}/{b[0]['total_s']:.6f}", flush=True)
    summary = []
    for regime in ("cells", "bytes"):
        for bits in (32, 16):
            subset = [r for r in rows if r["regime"] == regime and r["bits"] == bits]
            summary.append(dict(regime=regime, bits=bits, **{
                key + "_median": statistics.median(r[key] for r in subset)
                for key in ("alignment_s", "total_s", "peak_vram_mib", "batch_count")},
                dp_cells=subset[0]["dp_cells"]))
        paired = [tuple(next(r for r in rows if r["regime"] == regime and r["bits"] == bits and r["repeat"] == i)
                        for bits in (32, 16)) for i in range(1, repeats + 1)]
        summary.append(dict(regime=regime, bits="paired",
                            alignment_speedup_median=statistics.median(a["alignment_s"] / b["alignment_s"] for a, b in paired),
                            total_speedup_median=statistics.median(a["total_s"] / b["total_s"] for a, b in paired)))
    write_csv(RESULTS / "gpu_dp16_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    verify_builds()
    if not args.skip_correctness:
        correctness()
    if not args.skip_benchmark:
        benchmark(args.repeats)
