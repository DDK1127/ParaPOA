#!/usr/bin/env python3
"""Profile packing and consensus substeps in matched original/final builds."""

import argparse
import os
import statistics
import subprocess

import bench
from bench_cpu_regression import OUTDIR, ROOT, SOURCE, sha
from bench_window_scaling_profile import DETAILS
from bench_window_sweep import parse_run, write_csv


BUILDS = {"original": "build_profile", "final": "build_scan_windows_dynamic_init_profile"}


def run(variant, policy, output):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8",
               OMP_DYNAMIC="FALSE", OMP_PLACES="cores", OMP_PROC_BIND="close",
               OMP_WAIT_POLICY=policy)
    binary = os.path.join(ROOT, BUILDS[variant], "bin/poa_gpu")
    cmd = ["taskset", "-c", "0-7", binary, "-d", "0", "-k", "8",
           "-o", output, SOURCE]
    stderr = subprocess.run(cmd, capture_output=True, text=True, env=env,
                            check=True).stderr
    values = parse_run(stderr)
    details = {f"{name}_s": bench.seconds(stderr, name) for name in DETAILS}
    if any(value != value for value in details.values()):
        raise ValueError(f"missing detail timing: {stderr}")
    return {"variant": variant, "policy": policy, "threads": 8,
            "placement": "socket0", "input_sha256": sha(SOURCE),
            "output_sha256": sha(output), **values, **details}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("repeats must be positive")
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(ROOT, "results/bench_3090_cpu_regression_substages_runs.csv")
    rows = []
    for policy in ("ACTIVE", "PASSIVE"):
        for variant in BUILDS:
            run(variant, policy, os.path.join(OUTDIR, "warm.fa"))
        for repeat in range(1, args.repeats + 1):
            order = tuple(BUILDS) if repeat % 2 else tuple(reversed(tuple(BUILDS)))
            hashes = set()
            for run_order, variant in enumerate(order, 1):
                row = {"repeat": repeat, "run_order": run_order,
                       **run(variant, policy, os.path.join(OUTDIR, "result.fa"))}
                rows.append(row)
                hashes.add(row["output_sha256"])
                write_csv(path, rows)
            if len(hashes) != 1:
                raise RuntimeError(f"FASTA mismatch: {policy}, repeat {repeat}")
        for label in ("graphpack_s", "readpack_s", "taskdesc_s", "consgen_s",
                      "graphstats_s"):
            before = statistics.median(float(r[label]) for r in rows if r["policy"] == policy
                                       and r["variant"] == "original")
            after = statistics.median(float(r[label]) for r in rows if r["policy"] == policy
                                      and r["variant"] == "final")
            print(f"{policy} {label}: {before:.3f} -> {after:.3f}s", flush=True)
    print(path)


if __name__ == "__main__":
    main()
