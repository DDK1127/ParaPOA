#!/usr/bin/env python3
"""Direct paired comparison of the original and final ParaPOA GPU builds."""

import argparse
import csv
import hashlib
import os
import statistics

import bench
from bench_window_sweep import parse_run


VARIANTS = (
    ("original", "build"),
    ("final", "build_scan_windows_dynamic_init"),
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
    name, build = variant
    executable = os.path.join(bench.ROOT, build, "bin", "poa_gpu")
    env = dict(os.environ, OMP_NUM_THREADS="8", OMP_DYNAMIC="FALSE",
               OMP_PLACES="cores", OMP_PROC_BIND="close")
    stderr = bench.run([executable, "-d", str(device), "-k", "8", "-o", output, source],
                       env=env).stderr
    values = parse_run(stderr)
    initgraph = bench.seconds(stderr, "initgraph")
    if initgraph != initgraph:
        raise ValueError(f"missing initgraph in {name}: {stderr}")
    return {"variant": name, **values, "initgraph_s": initgraph,
            "output_sha256": digest(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(
        bench.ROOT, "results", "bench_3090_final_ab_runs.csv"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    source = os.path.join(bench.ROOT, "data", "bench", "many-windows.windows.txt")
    output_dir = os.path.join(bench.ROOT, "data", "final_ab")
    os.makedirs(output_dir, exist_ok=True)
    input_hash = digest(source)

    for variant in VARIANTS:
        run(variant, source, os.path.join(output_dir, variant[0] + "_warm.fa"), args.device)
    rows = []
    for repeat in range(1, args.repeats + 1):
        order = VARIANTS if repeat % 2 else tuple(reversed(VARIANTS))
        pair = {}
        for position, variant in enumerate(order, 1):
            output = os.path.join(output_dir, f"r{repeat}_{variant[0]}.fa")
            row = {"repeat": repeat, "run_order": position,
                   "input_sha256": input_hash,
                   **run(variant, source, output, args.device)}
            rows.append(row)
            write_csv(args.out, rows)
            pair[variant[0]] = row
        if pair["original"]["output_sha256"] != pair["final"]["output_sha256"]:
            raise RuntimeError(f"FASTA mismatch in repeat {repeat}")
        print(f"repeat={repeat}: original={pair['original']['total_s']:.3f}s, "
              f"final={pair['final']['total_s']:.3f}s; FASTA identical", flush=True)

    for name, _ in VARIANTS:
        selected = [row for row in rows if row["variant"] == name]
        print(f"{name}: median total={statistics.median(row['total_s'] for row in selected):.3f}s")
    ratios = []
    for repeat in range(1, args.repeats + 1):
        original = next(row for row in rows if row["variant"] == "original" and row["repeat"] == repeat)
        final = next(row for row in rows if row["variant"] == "final" and row["repeat"] == repeat)
        ratios.append(original["total_s"] / final["total_s"])
    print(f"Paired total speedup median={statistics.median(ratios):.3f}x")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
