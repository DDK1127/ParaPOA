#!/usr/bin/env python3
"""Paired study of CPU window scheduling and per-thread fusion work."""

import argparse
import csv
import hashlib
import os
import re
import statistics

import bench
from bench_window_sweep import parse_run


DIAG_FIELDS = ("init_graph", "fuse_parallel", "fuse_worker_sum", "fuse_step_max",
               "sort_parallel", "sort_worker_sum", "sort_step_max")
VARIANTS = (
    ("static_1_diag", "build_scan_windows_diag", 1, True),
    ("static_8_diag", "build_scan_windows_diag", 8, True),
    ("dynamic_8_diag", "build_scan_windows_dynamic_diag", 8, True),
    ("static_8", "build_scan_windows", 8, False),
    ("dynamic_8", "build_scan_windows_dynamic", 8, False),
)


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(variant, source, output, device):
    name, build, threads, diagnostics = variant
    executable = os.path.join(bench.ROOT, build, "bin", "poa_gpu")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE",
               OMP_PLACES="cores", OMP_PROC_BIND="close")
    command = [executable, "-d", str(device), "-k", "8", "-o", output, source]
    stderr = bench.run(command, env=env).stderr
    row = {"variant": name, "threads": threads, **parse_run(stderr),
           "output_sha256": digest(output)}
    for field in DIAG_FIELDS:
        match = re.search(rf"^diag_{field}\s+([0-9.]+) s$", stderr, re.M)
        if diagnostics and not match:
            raise ValueError(f"missing {field} in {name}: {stderr}")
        row[f"diag_{field}_s"] = float(match.group(1)) if match else ""
    match = re.search(r"^diag_threads\s+(\d+)$", stderr, re.M)
    if diagnostics and (not match or int(match.group(1)) != threads):
        raise ValueError(f"wrong worker count in {name}: {stderr}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(
        bench.ROOT, "results", "bench_3090_cpu_scaling_runs.csv"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")

    source = os.path.join(bench.ROOT, "data", "bench", "many-windows.windows.txt")
    output_dir = os.path.join(bench.ROOT, "data", "cpu_window_scaling")
    os.makedirs(output_dir, exist_ok=True)
    input_hash = digest(source)
    for variant in VARIANTS:
        output = os.path.join(output_dir, variant[0] + "_warm.fa")
        run(variant, source, output, args.device)

    rows = []
    for repeat in range(1, args.repeats + 1):
        # Rotating order reduces the effect of clock and host-load drift.
        order = VARIANTS[(repeat - 1) % len(VARIANTS):] + VARIANTS[:(repeat - 1) % len(VARIANTS)]
        hashes = set()
        for position, variant in enumerate(order, 1):
            output = os.path.join(output_dir, f"r{repeat}_{variant[0]}.fa")
            row = {"repeat": repeat, "run_order": position,
                   "input_sha256": input_hash,
                   **run(variant, source, output, args.device)}
            rows.append(row)
            write_csv(args.out, rows)
            hashes.add(row["output_sha256"])
            print(f"repeat={repeat} {row['variant']}: total={row['total_s']:.3f}s "
                  f"fusion={row['fuse_s']:.3f}s", flush=True)
        if len(hashes) != 1:
            raise RuntimeError(f"FASTA mismatch in repeat {repeat}")
        print(f"repeat={repeat}: all FASTA outputs identical", flush=True)

    print(f"Wrote {args.out}")
    for variant in VARIANTS:
        name = variant[0]
        selected = [row for row in rows if row["variant"] == name]
        print(f"{name}: median total={statistics.median(r['total_s'] for r in selected):.3f}s, "
              f"fusion={statistics.median(r['fuse_s'] for r in selected):.3f}s")


if __name__ == "__main__":
    main()
