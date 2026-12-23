#!/usr/bin/env python3
"""Interleaved ON/OFF stage-profiling A/B on the same 2k-window input."""

import argparse
import hashlib
import os
import statistics
import subprocess
import time

import bench
from bench_window_scaling_profile import DETAILS
from bench_window_sweep import parse_run, write_csv


ROOT = bench.ROOT
SOURCE = os.path.join(ROOT, "data/bench/many-windows.windows.txt")
BUILDS = {"off": "build_scan_windows_dynamic_init",
          "on": "build_scan_windows_dynamic_init_profile"}
OUTPUT = os.path.join(ROOT, "data/profile_overhead/result.fa")


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(variant, condition):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8",
               OMP_DYNAMIC="FALSE", OMP_PLACES="cores", OMP_PROC_BIND="close")
    # The earlier scripts inherited this variable. Keep it unset in the
    # script-like condition, and set it explicitly for the pinned control.
    if condition in ("script_like", "socket0_script"):
        env.pop("OMP_WAIT_POLICY", None)
    else:
        env["OMP_WAIT_POLICY"] = "PASSIVE"
    binary = os.path.join(ROOT, BUILDS[variant], "bin/poa_gpu")
    cmd = [binary, "-d", "0", "-k", "8", "-o", OUTPUT, SOURCE]
    affinity = "all_allowed"
    if condition != "script_like":
        cmd = ["taskset", "-c", "0-7", *cmd]
        affinity = "0-7"
    start = time.perf_counter()
    result = subprocess.run(cmd, text=True, capture_output=True, env=env, check=True)
    wall = time.perf_counter() - start
    values = parse_run(result.stderr)
    initgraph = bench.seconds(result.stderr, "initgraph")
    if initgraph != initgraph or values["reads_total"] != 60000 or values["steps"] != 4:
        raise ValueError(f"unexpected output: {result.stderr}")
    details = ({f"{name}_s": bench.seconds(result.stderr, name) if variant == "on"
                else None for name in DETAILS if name != "initgraph"})
    if variant == "on" and any(value != value for value in details.values()):
        raise ValueError(f"missing profiling detail: {result.stderr}")
    return {"variant": variant, "condition": condition, "affinity": affinity,
            "omp_threads": 8, "omp_dynamic": "FALSE", "omp_places": "cores",
            "omp_proc_bind": "close",
            "omp_wait_policy": env.get("OMP_WAIT_POLICY", "UNSET"),
            "gpu": 0, "k": 8, "input_sha256": digest(SOURCE),
            "output_sha256": digest(OUTPUT), "process_wall_s": wall,
            **values, "initgraph_s": initgraph, **details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--conditions", default="script_like,socket0_script,socket0_passive",
                        help="comma-separated subset of script_like,socket0_script,socket0_passive")
    parser.add_argument("--out", default=os.path.join(
        ROOT, "results/bench_3090_profile_overhead_runs.csv"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    conditions = args.conditions.split(",")
    if not conditions or any(c not in ("script_like", "socket0_script",
                                       "socket0_passive") for c in conditions):
        parser.error("invalid conditions")
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    if not os.path.isfile(SOURCE):
        parser.error(f"missing input: {SOURCE}")
    for build in BUILDS.values():
        if not os.path.isfile(os.path.join(ROOT, build, "bin/poa_gpu")):
            parser.error(f"missing poa_gpu in {build}")
    rows = []
    for condition in conditions:
        references = {run(variant, condition)["output_sha256"] for variant in BUILDS}
        if len(references) != 1:
            raise RuntimeError(f"warm-up FASTA mismatch: {condition}")
        for repeat in range(1, args.repeats + 1):
            order = ("off", "on") if repeat % 2 else ("on", "off")
            pair = {}
            for run_order, variant in enumerate(order, 1):
                row = {"repeat": repeat, "run_order": run_order,
                       **run(variant, condition)}
                rows.append(row)
                pair[variant] = row
                write_csv(args.out, rows)
            if pair["off"]["output_sha256"] != pair["on"]["output_sha256"]:
                raise RuntimeError(f"FASTA mismatch: {condition} repeat={repeat}")
            print(f"{condition} {repeat}/{args.repeats}: "
                  f"off={pair['off']['total_s']:.3f}s "
                  f"on={pair['on']['total_s']:.3f}s", flush=True)
        selected = [row for row in rows if row["condition"] == condition]
        differences = []
        for repeat in range(1, args.repeats + 1):
            pair = {row["variant"]: row for row in selected if row["repeat"] == repeat}
            differences.append(pair["on"]["total_s"] - pair["off"]["total_s"])
        print(f"{condition} paired median ON-OFF total="
              f"{statistics.median(differences):+.3f}s", flush=True)
    print(args.out)


if __name__ == "__main__":
    main()
