#!/usr/bin/env python3
"""Measure how window count changes the benefit of snapshot group size k.

Keeps reads per window, sequence length, error rates, and seed fixed. Writes
per-run timings and medians to separate CSV files; neither replaces bench.csv.
"""

import argparse
import csv
import hashlib
import os
import re
import statistics
import sys

import bench


ROOT = bench.ROOT
STAGES = ("align", "pack", "h2d", "kernel", "d2h", "unpack", "fuse", "toposort",
          "consensus", "total")


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_run(stderr):
    values = {f"{name}_s": bench.seconds(stderr, name) for name in STAGES}
    if any(v != v for v in values.values()):
        raise ValueError(f"missing stage timing:\n{stderr}")
    header = re.search(r"^windows (\d+)\s+reads (\d+)\s+k (\d+)\s+steps (\d+)",
                       stderr, re.M)
    batches = re.search(r"^align\s+[0-9.]+ s.*?(\d+) tasks in (\d+) batches",
                        stderr, re.M)
    duplicates = re.search(r"duplicate nodes \(([0-9.]+)%\)", stderr)
    if not (header and batches and duplicates):
        raise ValueError(f"missing benchmark metadata:\n{stderr}")
    values.update({
        "reads_total": int(header.group(2)),
        "steps": int(header.group(4)),
        "tasks": int(batches.group(1)),
        "batches": int(batches.group(2)),
        "duplicate_nodes_pct": float(duplicates.group(1)),
    })
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", default="100,500,2000")
    ap.add_argument("--ks", default="1,2,4,8")
    ap.add_argument("--reads", type=int, default=30)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--build", default=os.path.join(ROOT, "build", "bin"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "bench_3090_window_sweep.csv"))
    args = ap.parse_args()

    counts = [int(x) for x in args.windows.split(",")]
    ks = [int(x) for x in args.ks.split(",")]
    if not counts or not ks or min(counts) < 1 or min(ks) < 1 or args.repeats < 1:
        ap.error("window counts, k values, and repeats must be positive")
    if 1 not in ks:
        ap.error("--ks must include 1 for the consensus comparison")
    gpu = os.path.join(args.build, "poa_gpu")
    poa_eval = os.path.join(args.build, "poa_eval")
    raw_rows, summary_rows = [], []
    raw_out = os.path.splitext(args.out)[0] + "_runs.csv"

    for count in counts:
        if count == 2000 and args.reads == 30 and args.seed == 21:
            prefix = os.path.join(ROOT, "data", "bench", "many-windows")
        else:
            prefix = os.path.join(ROOT, "data", "window_sweep",
                                  f"w{count}_r{args.reads}_s{args.seed}")
        windows = prefix + ".windows.txt"
        truth = prefix + ".truth.fa"
        if not (os.path.exists(windows) and os.path.exists(truth)):
            bench.run([sys.executable, os.path.join(ROOT, "tools", "simulate.py"),
                       "-o", prefix, "--windows", str(count), "--reads", str(args.reads),
                       "--seed", str(args.seed)])
        with open(windows, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()

        # Warm the GPU once per dataset. Rotate k order across repeats to reduce
        # systematic clock and temperature bias.
        bench.run([gpu, "-d", str(args.device), "-k", "1", "-o", prefix + ".warmup.fa",
                   windows])
        by_k = {k: [] for k in ks}
        for repeat in range(args.repeats):
            order = ks[repeat % len(ks):] + ks[:repeat % len(ks)]
            for k in order:
                output = f"{prefix}.gpu.k{k}.fa"
                result = bench.run([gpu, "-d", str(args.device), "-k", str(k),
                                    "-o", output, windows])
                values = parse_run(result.stderr)
                row = {"windows": count, "reads_per_window": args.reads, "seed": args.seed,
                       "input_sha256": digest, "k": k, "repeat": repeat + 1, **values}
                raw_rows.append(row)
                by_k[k].append(row)
                write_csv(raw_out, raw_rows)
                print(f"windows={count:4d} k={k:2d} repeat={repeat + 1} "
                      f"total={values['total_s']:.3f}s kernel={values['kernel_s']:.3f}s",
                      flush=True)

        for k in ks:
            runs = by_k[k]
            output = f"{prefix}.gpu.k{k}.fa"
            identity, _ = bench.evaluate(poa_eval, output, truth)
            _, same_k1 = bench.evaluate(poa_eval, output, f"{prefix}.gpu.k1.fa")
            summary_rows.append({
                "windows": count, "reads_per_window": args.reads, "seed": args.seed,
                "input_sha256": digest, "k": k, "repeats": args.repeats,
                **{f"{stage}_s": statistics.median(r[f"{stage}_s"] for r in runs)
                   for stage in STAGES},
                "steps": runs[0]["steps"], "tasks": runs[0]["tasks"],
                "batches": statistics.median(r["batches"] for r in runs),
                "identity": identity, "same_as_k1_pct": same_k1,
                "duplicate_nodes_pct": runs[0]["duplicate_nodes_pct"],
            })
        write_csv(args.out, summary_rows)

    print(f"Wrote {args.out} and {raw_out}")


if __name__ == "__main__":
    main()
