#!/usr/bin/env python3
"""Profile the four-optimization GPU build over a fixed-k window sweep."""

import argparse
import hashlib
import os
import re
import statistics
import sys
import time

import bench
from bench_window_sweep import parse_run, write_csv


ROOT = bench.ROOT
DETAILS = ("batchsize", "graphpack", "readpack", "taskdesc", "packother",
           "taskbuild", "readfuse", "consgen", "graphstats", "initgraph")


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def memory(stderr, label):
    match = re.search(rf"^{label}\s+([0-9.]+)$", stderr, re.M)
    if not match:
        raise ValueError(f"missing {label}:\n{stderr}")
    return float(match.group(1))


def run(executable, source, output, device, env):
    start = time.perf_counter()
    stderr = bench.run([executable, "-d", str(device), "-k", "8", "-o", output,
                        source], env=env).stderr
    wall = time.perf_counter() - start
    return stderr, wall, sha256(output)


def dataset(count):
    if count == 2000:
        prefix = os.path.join(ROOT, "data", "bench", "many-windows")
    else:
        prefix = os.path.join(ROOT, "data", "window_sweep", f"w{count}_r30_s21")
    source, truth = prefix + ".windows.txt", prefix + ".truth.fa"
    if not (os.path.exists(source) and os.path.exists(truth)):
        bench.run([sys.executable, os.path.join(ROOT, "tools", "simulate.py"),
                   "-o", prefix, "--windows", str(count), "--window-len", "500",
                   "--reads", "30", "--seed", "21"])
    with open(source, encoding="utf-8") as stream:
        header = stream.readline()
    if not (f"'windows': {count}" in header and "'window_len': 500" in header
            and "'reads': 30" in header and "'seed': 21" in header):
        raise ValueError(f"unexpected input settings in {source}")
    return source, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", default="100,500,2000,5000,10000")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(
        ROOT, "results", "bench_3090_window_scaling_profile.csv"))
    parser.add_argument("--profile-build", default=os.path.join(
        ROOT, "build_scan_windows_dynamic_init_profile", "bin"))
    parser.add_argument("--reference-build", default=os.path.join(
        ROOT, "build_scan_windows_dynamic_init", "bin"))
    args = parser.parse_args()
    counts = [int(value) for value in args.windows.split(",")]
    if not counts or min(counts) <= 0 or args.repeats <= 0:
        parser.error("window counts and repeats must be positive")

    profile_gpu = os.path.join(args.profile_build, "poa_gpu")
    reference_gpu = os.path.join(args.reference_build, "poa_gpu")
    poa_eval = os.path.join(args.profile_build, "poa_eval")
    for executable in (profile_gpu, reference_gpu, poa_eval):
        if not os.path.isfile(executable):
            parser.error(f"missing executable: {executable}")

    env = dict(os.environ, OMP_NUM_THREADS="8", OMP_DYNAMIC="FALSE",
               OMP_PLACES="cores", OMP_PROC_BIND="close")
    raw_rows, summaries = [], []
    raw_out = os.path.splitext(args.out)[0] + "_runs.csv"
    output_dir = os.path.join(ROOT, "data", "window_scaling_profile")
    os.makedirs(output_dir, exist_ok=True)

    for count in counts:
        source, truth = dataset(count)
        input_sha = sha256(source)
        reference_path = os.path.join(output_dir, f"w{count}_reference.fa")
        warmup_path = os.path.join(output_dir, f"w{count}_warmup.fa")
        reference_stderr, reference_wall, reference_sha = run(
            reference_gpu, source, reference_path, args.device, env)
        reference_total = bench.seconds(reference_stderr, "total")
        _, _, warmup_sha = run(profile_gpu, source, warmup_path, args.device, env)
        if warmup_sha != reference_sha:
            raise RuntimeError(f"profile/reference FASTA mismatch for {count} windows")

        runs = []
        for repeat in range(1, args.repeats + 1):
            output = os.path.join(output_dir, f"w{count}_r{repeat}.fa")
            stderr, wall, output_sha = run(profile_gpu, source, output, args.device, env)
            if output_sha != reference_sha:
                raise RuntimeError(f"FASTA mismatch: {count} windows, repeat {repeat}")
            values = parse_run(stderr)
            if (values["reads_total"] != count * 30 or values["tasks"] != count * 30
                    or values["steps"] != 4):
                raise ValueError(f"unexpected workload size:\n{stderr}")
            details = {f"{name}_s": bench.seconds(stderr, name) for name in DETAILS}
            if any(value != value for value in details.values()):
                raise ValueError(f"missing detail timing:\n{stderr}")
            initial = memory(stderr, "vram_initial_mib")
            peak = memory(stderr, "vram_peak_mib")
            if peak < initial:
                raise ValueError("peak GPU memory is smaller than initial GPU memory")
            row = {"windows": count, "reads_per_window": 30, "window_bp": 500,
                   "seed": 21, "k": 8, "cpu_threads": 8, "repeat": repeat,
                   "input_sha256": input_sha, "output_sha256": output_sha,
                   **values, **details, "vram_initial_mib": initial,
                   "vram_peak_mib": peak, "vram_delta_mib": peak - initial,
                   "load_s": bench.seconds(stderr, "load"), "process_wall_s": wall,
                   "reads_per_s": values["reads_total"] / values["total_s"],
                   "wall_reads_per_s": values["reads_total"] / wall}
            raw_rows.append(row)
            runs.append(row)
            write_csv(raw_out, raw_rows)
            print(f"windows={count:5d} repeat={repeat} total={values['total_s']:.3f}s "
                  f"pack={values['pack_s']:.3f}s kernel={values['kernel_s']:.3f}s "
                  f"peak_vram={peak:.0f}MiB", flush=True)

        identity, exact = bench.evaluate(poa_eval, output, truth)
        metadata = ("windows", "reads_per_window", "window_bp", "seed", "k",
                    "cpu_threads", "input_sha256", "output_sha256", "reads_total",
                    "steps", "tasks", "batches")
        if any(row["batches"] != runs[0]["batches"] for row in runs):
            raise ValueError(f"GPU batch count changed across repeats for {count} windows")
        summary = {name: runs[0][name] for name in metadata}
        summary.update({"repeats": args.repeats, "identity_pct": identity * 100,
                        "exact_truth_pct": exact, "reference_total_s": reference_total,
                        "reference_process_wall_s": reference_wall})
        for name in runs[0]:
            if name.endswith("_s") or name.endswith("_mib"):
                if name not in summary:
                    summary[name] = statistics.median(row[name] for row in runs)
        summaries.append(summary)
        write_csv(args.out, summaries)
        print(f"windows={count:5d} median={summary['total_s']:.3f}s "
              f"reads/s={summary['reads_per_s']:.0f}, identity={identity * 100:.3f}%, "
              "FASTA matches reference", flush=True)

    print(f"Wrote {args.out} and {raw_out}")


if __name__ == "__main__":
    main()
