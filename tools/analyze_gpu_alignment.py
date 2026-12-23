#!/usr/bin/env python3
"""Pair alignment timings and summarize existing Nsight trace/counter CSVs."""

import argparse
import csv
import shutil
import sqlite3
import statistics
from pathlib import Path

from bench_gpu_resident import INPUT, OUTPUT, RESULTS, ROOT, run, sha, verify_build, write_csv


def paired(repeats):
    expected = "7a4452f12bfef6990f1c5cfc4cb90ba77cb618d4e666040e1a5b24b48d1b9eb3"
    rows = []
    for variant in ("hybrid", "resident"):
        warm = run(variant, 8, False, OUTPUT / f"{variant}_align_warm.fa")
        if warm["output_sha256"] != expected:
            raise ValueError("warm-up FASTA mismatch")
    for repeat in range(1, repeats + 1):
        order = ("hybrid", "resident") if repeat % 2 else ("resident", "hybrid")
        pair = {}
        for run_order, variant in enumerate(order, 1):
            row = run(variant, 8, False, OUTPUT / f"{variant}_align_pair_{repeat}.fa")
            if row["output_sha256"] != expected or row["input_sha256"] != sha(INPUT):
                raise ValueError("FASTA or input mismatch")
            row.update(repeat=repeat, run_order=run_order, threads=8, cpus="0-7",
                       gpu=0, omp_wait_policy="PASSIVE", profile_stages="OFF")
            rows.append(row)
            pair[variant] = row
            write_csv(RESULTS / "gpu_alignment_paired_runs.csv", rows)
        print(f"pair {repeat}: kernel {pair['hybrid']['kernel_s']:.3f} vs "
              f"{pair['resident']['kernel_s']:.3f} s", flush=True)


def read_lengths():
    with INPUT.open() as stream:
        lines = (line.strip() for line in stream)
        lines = (line for line in lines if line and not line.startswith("#"))
        windows = []
        for header in lines:
            tag, _, count = header.split()
            if tag != "W":
                raise ValueError("bad input")
            next(lines)
            windows.append([len(next(lines)) for _ in range(int(count))])
    return windows


def sizes_by_step():
    path = RESULTS / "gpu_alignment_graph_sizes.csv"
    if not path.exists():
        raise ValueError(f"missing {path}; run resident with PARAPOA_GRAPH_SIZES_CSV={path}")
    result = {}
    for row in csv.DictReader(path.open()):
        result[(int(row["step"]), int(row["window"]))] = int(row["nodes"])
    return result


def task_cells():
    lengths = read_lengths()
    sizes = sizes_by_step()
    tasks = {}
    for step in (1, 2, 3, 4):
        cells = []
        for w, reads in enumerate(lengths):
            n = sizes[(step, w)]
            for length in reads[(step - 1) * 8:step * 8]:
                cells.append((n + 1) * (length + 1))
        tasks[step] = cells
    return tasks


def launch_rows(tasks):
    result = []
    for variant in ("hybrid", "resident"):
        source = RESULTS / f"nsys_gpu_alignment_{variant}_cuda_gpu_trace.csv"
        kernels = [r for r in csv.DictReader(source.open()) if "AlignKernel" in r["Name"]]
        db_path = Path(f"/tmp/parapoa_align_{variant}_20261215.sqlite")
        if not db_path.exists():
            shutil.copyfile(ROOT / f"data/profiles/gpu_alignment_{variant}.sqlite", db_path)
        db = sqlite3.connect(db_path)
        step, task_offset = 1, 0
        for index, kernel in enumerate(kernels, 1):
            count = int(kernel["GrdX"])
            if task_offset == len(tasks[step]):
                step += 1
                task_offset = 0
            if task_offset + count > len(tasks[step]):
                raise ValueError(f"launch {variant} {index} crosses snapshot step")
            cells = sum(tasks[step][task_offset:task_offset + count])
            task_offset += count
            corr = int(kernel["CorrId"])
            api = db.execute("SELECT end-start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId=?", (corr,)).fetchone()
            result.append({"variant": variant, "launch": index, "step": step,
                           "tasks": count, "dp_cells": cells,
                           "duration_ms": int(kernel["Duration (ns)"]) / 1e6,
                           "nsys_api_ms": api[0] / 1e6 if api else "",
                           "registers_per_thread": kernel["Reg/Trd"], "block_threads": kernel["BlkX"]})
        db.close()
    write_csv(RESULTS / "gpu_alignment_nsys_launches.csv", result)
    return result


METRICS = {
    "dram_bandwidth_GBps": "dram__bytes.sum.per_second",
    "dram_read_GB": "dram__bytes_read.sum",
    "dram_write_GB": "dram__bytes_write.sum",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l1_global_load_hit_pct": "l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "global_load_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "global_load_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l2_read_requests": "lts__t_requests_srcunit_tex_op_read.sum",
    "l2_read_sectors": "lts__t_sectors_srcunit_tex_op_read.sum",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "active_warps_per_scheduler": "smsp__warps_active.avg.per_cycle_active",
    "eligible_warps_per_scheduler": "smsp__warps_eligible.avg.per_cycle_active",
    "issue_active_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "long_scoreboard_cycles_per_issue": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "barrier_cycles_per_issue": "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "short_scoreboard_cycles_per_issue": "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
}


def counter_rows(tasks):
    rows = []
    for variant in ("hybrid", "resident"):
        raw = list(csv.DictReader((RESULTS / f"ncu_gpu_alignment_{variant}_raw.csv").open()))[1]
        count = int(raw["Grid Size"].lstrip("(").split(",", 1)[0])
        row = {"variant": variant, "snapshot_step": 3, "selected_launch": 5 if variant == "hybrid" else 6,
               "tasks": count, "dp_cells": sum(tasks[3][:count]), "block_threads": 128,
               "ncu_replay_passes": 32}
        row.update({label: float(raw[metric]) for label, metric in METRICS.items()})
        row["global_load_sectors_per_request"] = row["global_load_sectors"] / row["global_load_requests"]
        row["l2_read_sectors_per_request"] = row["l2_read_sectors"] / row["l2_read_requests"]
        row["dram_read_bytes_per_cell"] = row["dram_read_GB"] * 1e9 / row["dp_cells"]
        row["no_eligible_pct"] = 100 - row["issue_active_pct"]
        rows.append(row)
    write_csv(RESULTS / "gpu_alignment_ncu_summary.csv", rows)


def source_stalls():
    path = RESULTS / "ncu_gpu_alignment_resident_source.csv"
    with path.open() as stream:
        next(stream)
        rows = list(csv.DictReader(stream))
    lo, hi = 0x7f1a76857a40, 0x7f1a76857c20
    total = sum(int(r["stall_long_sb"] or 0) for r in rows if r["Address"])
    in_loop = sum(int(r["stall_long_sb"] or 0) for r in rows
                  if r["Address"] and lo <= int(r["Address"], 16) <= hi)
    write_csv(RESULTS / "gpu_alignment_source_stalls.csv", [{"variant": "resident",
        "launch": 6, "sass_region_start": hex(lo), "sass_region_end": hex(hi),
        "long_scoreboard_samples_all": total, "long_scoreboard_samples_region": in_loop,
        "region_share_pct": 100 * in_loop / total}])


def summarize_pairs():
    rows = list(csv.DictReader((RESULTS / "gpu_alignment_paired_runs.csv").open()))
    summary = []
    for variant in ("hybrid", "resident"):
        subset = [r for r in rows if r["variant"] == variant]
        summary.append({"variant": variant,
                        **{key + "_median": statistics.median(float(r[key]) for r in subset)
                           for key in ("kernel_s", "total_s", "process_wall_s")},
                        "batches": int(subset[0]["batches"])})
    write_csv(RESULTS / "gpu_alignment_paired_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    verify_build()
    if not args.skip_benchmark:
        paired(args.repeats)
    summarize_pairs()
    tasks = task_cells()
    launch_rows(tasks)
    counter_rows(tasks)
    source_stalls()
