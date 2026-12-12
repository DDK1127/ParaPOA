#!/usr/bin/env python3
"""Paired 3090 study of thread CPU time and parallel initial graph construction."""

import argparse
import csv
import hashlib
import os
import re
import statistics

import bench
from bench_window_sweep import parse_run


VARIANTS = (
    ("diagnostic_1", "build_scan_windows_dynamic_diag", 1, True),
    ("diagnostic_8", "build_scan_windows_dynamic_diag", 8, True),
    ("serial_init_8", "build_scan_windows_dynamic", 8, False),
    ("parallel_init_8", "build_scan_windows_dynamic_init", 8, False),
)
DIAG_FIELDS = ("fuse_worker_sum", "fuse_worker_cpu", "fuse_parallel")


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
    stderr = bench.run([executable, "-d", str(device), "-k", "8", "-o", output, source],
                       env=env).stderr
    row = {"variant": name, "threads": threads, **parse_run(stderr),
           "initgraph_s": bench.seconds(stderr, "initgraph"),
           "output_sha256": digest(output)}
    for field in DIAG_FIELDS:
        match = re.search(rf"^diag_{field}\s+([0-9.]+) s$", stderr, re.M)
        if diagnostics and not match:
            raise ValueError(f"missing {field} in {name}: {stderr}")
        row[f"diag_{field}_s"] = float(match.group(1)) if match else ""
    if row["initgraph_s"] != row["initgraph_s"]:
        raise ValueError(f"missing initgraph in {name}: {stderr}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(
        bench.ROOT, "results", "bench_3090_cpu_init_runs.csv"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    source = os.path.join(bench.ROOT, "data", "bench", "many-windows.windows.txt")
    output_dir = os.path.join(bench.ROOT, "data", "cpu_init_experiment")
    os.makedirs(output_dir, exist_ok=True)
    input_hash = digest(source)

    for variant in VARIANTS:
        run(variant, source, os.path.join(output_dir, variant[0] + "_warm.fa"), args.device)
    rows = []
    for repeat in range(1, args.repeats + 1):
        # Alternate both pairs, so the release A/B does not always run in one order.
        order = VARIANTS if repeat % 2 else tuple(reversed(VARIANTS))
        hashes = set()
        for position, variant in enumerate(order, 1):
            output = os.path.join(output_dir, f"r{repeat}_{variant[0]}.fa")
            row = {"repeat": repeat, "run_order": position,
                   "input_sha256": input_hash,
                   **run(variant, source, output, args.device)}
            rows.append(row)
            write_csv(args.out, rows)
            hashes.add(row["output_sha256"])
            print(f"repeat={repeat} {row['variant']}: init={row['initgraph_s']:.3f}s "
                  f"total={row['total_s']:.3f}s", flush=True)
        if len(hashes) != 1:
            raise RuntimeError(f"FASTA mismatch in repeat {repeat}")
        print(f"repeat={repeat}: all FASTA outputs identical", flush=True)

    for variant in VARIANTS:
        selected = [row for row in rows if row["variant"] == variant[0]]
        print(f"{variant[0]}: median init={statistics.median(row['initgraph_s'] for row in selected):.3f}s, "
              f"total={statistics.median(row['total_s'] for row in selected):.3f}s")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
