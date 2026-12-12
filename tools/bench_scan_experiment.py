#!/usr/bin/env python3
"""Paired baseline/parallel-scan benchmark on the same window inputs.

Build the two variants in build/ (default) and build_scan/ (with
PARAPOA_PARALLEL_SCAN=ON). Each pair runs in alternating order and must produce
byte-identical consensus output before its timings are accepted.
"""

import argparse
import csv
import hashlib
import os
import statistics

import bench
from bench_window_sweep import parse_run


def write_rows(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--windows", default="500,2000")
    parser.add_argument("--ks", default="1,8")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--baseline", default=os.path.join(bench.ROOT, "build", "bin", "poa_gpu"))
    parser.add_argument("--scan", default=os.path.join(bench.ROOT, "build_scan", "bin", "poa_gpu"))
    parser.add_argument("--out", default=os.path.join(bench.ROOT, "results", "bench_3090_scan_ab.csv"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    runs = []
    summary = []
    raw_path = os.path.splitext(args.out)[0] + "_runs.csv"
    output_dir = os.path.join(bench.ROOT, "data", "scan_experiment")
    os.makedirs(output_dir, exist_ok=True)
    executables = {"baseline": args.baseline, "scan": args.scan}

    for windows in [int(x) for x in args.windows.split(",")]:
        if windows == 2000:
            input_path = os.path.join(bench.ROOT, "data", "bench", "many-windows.windows.txt")
        else:
            input_path = os.path.join(bench.ROOT, "data", "window_sweep",
                                      f"w{windows}_r30_s21.windows.txt")
        if not os.path.exists(input_path):
            parser.error(f"missing existing input: {input_path}")
        input_hash = digest(input_path)

        for k in [int(x) for x in args.ks.split(",")]:
            # Warm each executable with this configuration before paired runs.
            for variant, gpu in executables.items():
                warmup = os.path.join(output_dir, f"w{windows}_k{k}_{variant}_warmup.fa")
                bench.run([gpu, "-d", str(args.device), "-k", str(k), "-o", warmup, input_path])

            paired = []
            for repeat in range(1, args.repeats + 1):
                order = ("baseline", "scan") if repeat % 2 else ("scan", "baseline")
                pair = {}
                for variant in order:
                    output = os.path.join(output_dir, f"w{windows}_k{k}_{variant}.fa")
                    run = bench.run([executables[variant], "-d", str(args.device),
                                     "-k", str(k), "-o", output, input_path])
                    values = parse_run(run.stderr)
                    pair[variant] = values
                    pair[variant]["output_sha256"] = digest(output)
                    runs.append({"windows": windows, "k": k, "repeat": repeat,
                                 "run_order": order.index(variant) + 1,
                                 "variant": variant, "input_sha256": input_hash,
                                 **values})
                    write_rows(raw_path, runs)
                if pair["baseline"]["output_sha256"] != pair["scan"]["output_sha256"]:
                    raise RuntimeError(f"output mismatch: windows={windows} k={k} repeat={repeat}")
                paired.append(pair)
                print(f"w={windows} k={k} pair={repeat} "
                      f"kernel={pair['baseline']['kernel_s']:.3f}/{pair['scan']['kernel_s']:.3f}s "
                      f"total={pair['baseline']['total_s']:.3f}/{pair['scan']['total_s']:.3f}s "
                      "outputs=identical", flush=True)

            row = {"windows": windows, "k": k, "repeats": args.repeats,
                   "input_sha256": input_hash, "outputs_identical": True}
            for stage in ("kernel_s", "total_s", "fuse_s", "pack_s", "toposort_s"):
                row[f"baseline_{stage}"] = statistics.median(p["baseline"][stage] for p in paired)
                row[f"scan_{stage}"] = statistics.median(p["scan"][stage] for p in paired)
                row[f"paired_{stage}_speedup"] = statistics.median(
                    p["baseline"][stage] / p["scan"][stage] for p in paired)
            row["baseline_batches"] = statistics.median(p["baseline"]["batches"] for p in paired)
            row["scan_batches"] = statistics.median(p["scan"]["batches"] for p in paired)
            summary.append(row)
            write_rows(args.out, summary)

    print(f"Wrote {args.out} and {raw_path}")


if __name__ == "__main__":
    main()
