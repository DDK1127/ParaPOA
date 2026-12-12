#!/usr/bin/env python3
"""Paired CPU window-parallelism study with the same GPU prefix-scan kernel.

The serial build is build_scan/, and the OpenMP build is build_scan_windows/.
Each repetition runs one serial baseline and each requested thread count in
rotating order; matching FASTA hashes are required before accepting timings.
"""

import argparse
import csv
import hashlib
import os
import statistics

import bench
from bench_window_sweep import parse_run


STAGES = ("fuse_s", "toposort_s", "pack_s", "kernel_s", "total_s")


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def input_path(windows):
    if windows == 2000:
        return os.path.join(bench.ROOT, "data", "bench", "many-windows.windows.txt")
    return os.path.join(bench.ROOT, "data", "window_sweep",
                        f"w{windows}_r30_s21.windows.txt")


def run(executable, windows_file, output, k, device, threads):
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_DYNAMIC"] = "FALSE"
    env["OMP_PLACES"] = "cores"
    env["OMP_PROC_BIND"] = "close"
    command = [executable, "-d", str(device), "-k", str(k), "-o", output, windows_file]
    values = parse_run(bench.run(command, env=env).stderr)
    values["output_sha256"] = digest(output)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", default="500:8,2000:8,2000:1",
                        help="comma-separated windows:k pairs")
    parser.add_argument("--threads", default="1,2,4,8")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--baseline", default=os.path.join(
        bench.ROOT, "build_scan", "bin", "poa_gpu"))
    parser.add_argument("--parallel", default=os.path.join(
        bench.ROOT, "build_scan_windows", "bin", "poa_gpu"))
    parser.add_argument("--out", default=os.path.join(
        bench.ROOT, "results", "bench_3090_cpu_windows.csv"))
    args = parser.parse_args()
    configs = [tuple(map(int, entry.split(":"))) for entry in args.configs.split(",")]
    threads = [int(entry) for entry in args.threads.split(",")]
    if args.repeats < 1 or not configs or not threads or min(threads) < 1:
        parser.error("configs, thread counts, and repeats must be positive")
    if len(set(configs)) != len(configs) or len(set(threads)) != len(threads):
        parser.error("configs and thread counts must be unique")

    raw_path = os.path.splitext(args.out)[0] + "_runs.csv"
    output_dir = os.path.join(bench.ROOT, "data", "cpu_window_experiment")
    os.makedirs(output_dir, exist_ok=True)
    raw_rows, summaries = [], []

    for windows, k in configs:
        source = input_path(windows)
        if not os.path.isfile(source):
            parser.error(f"missing input: {source}")
        input_hash = digest(source)
        # Warm both binaries before recording this configuration.
        for variant, executable, count in (("serial", args.baseline, 1),
                                           ("parallel", args.parallel, max(threads))):
            output = os.path.join(output_dir, f"w{windows}_k{k}_{variant}_warm.fa")
            run(executable, source, output, k, args.device, count)

        pairs = []
        for repeat in range(1, args.repeats + 1):
            rotated = threads[(repeat - 1) % len(threads):] + threads[:(repeat - 1) % len(threads)]
            order = [("parallel", count) for count in rotated]
            if repeat % 2:
                order.insert(0, ("serial", 1))
            else:
                order.append(("serial", 1))
            measured = {}
            for position, (variant, count) in enumerate(order, 1):
                executable = args.baseline if variant == "serial" else args.parallel
                output = os.path.join(output_dir,
                                      f"w{windows}_k{k}_r{repeat}_{variant}_t{count}.fa")
                values = run(executable, source, output, k, args.device, count)
                measured[(variant, count)] = values
                raw_rows.append({"windows": windows, "k": k, "repeat": repeat,
                                 "run_order": position, "variant": variant,
                                 "threads": count if variant == "parallel" else 0,
                                 "input_sha256": input_hash, **values})
                write_csv(raw_path, raw_rows)
            baseline = measured[("serial", 1)]
            for count in threads:
                if measured[("parallel", count)]["output_sha256"] != baseline["output_sha256"]:
                    raise RuntimeError(f"FASTA mismatch: windows={windows} k={k} "
                                       f"repeat={repeat} threads={count}")
            pairs.append(measured)
            times = ", ".join(f"{count}t={measured[('parallel', count)]['total_s']:.3f}s"
                              for count in threads)
            print(f"w={windows} k={k} repeat={repeat}: "
                  f"serial={baseline['total_s']:.3f}s, {times}; FASTA identical",
                  flush=True)

        for count in threads:
            row = {"windows": windows, "k": k, "threads": count,
                   "repeats": args.repeats, "input_sha256": input_hash,
                   "outputs_identical": True}
            for stage in STAGES:
                row[f"serial_{stage}"] = statistics.median(
                    pair[("serial", 1)][stage] for pair in pairs)
                row[f"parallel_{stage}"] = statistics.median(
                    pair[("parallel", count)][stage] for pair in pairs)
                row[f"paired_{stage}_speedup"] = statistics.median(
                    pair[("serial", 1)][stage] / pair[("parallel", count)][stage]
                    for pair in pairs)
            summaries.append(row)
            write_csv(args.out, summaries)

    print(f"Wrote {args.out} and {raw_path}")


if __name__ == "__main__":
    main()
