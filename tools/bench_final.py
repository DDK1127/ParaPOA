#!/usr/bin/env python3
"""Final comparison on one machine: CPU (1..N threads), hybrid GPU and
GPU-resident POA on the same inputs.

Every run's output must be byte-identical to single-threaded poa_seq with the
same k. Configurations are interleaved: one full pass per repeat. On a shared
machine, each run first waits until other processes use at most --max-busy
CPU threads; the load seen just before and after each run is recorded.

Build all variants first, for example:
    cmake -S . -B build-default && cmake --build build-default -j 4
    cmake -S . -B build-full -DPARAPOA_PARALLEL_WINDOWS=ON -DPARAPOA_WINDOWS_DYNAMIC=ON \\
        -DPARAPOA_PARALLEL_INIT=ON -DPARAPOA_PARALLEL_PACKING=ON -DPARAPOA_PARALLEL_CONSENSUS=ON \\
        -DPARAPOA_PARALLEL_UNPACKING=ON -DPARAPOA_PARALLEL_SCAN=ON \\
        -DPARAPOA_GPU_CSR_SNAPSHOT=ON -DPARAPOA_DP_INT16=ON && cmake --build build-full -j 4
    python3 tools/bench_final.py --out results/final/bench_final.csv

Linux only (reads /proc). Writes <out> (medians) and <out>_runs.csv.
"""
import argparse
import csv
import hashlib
import os
import re
import statistics
import subprocess
import sys
import time

from bench import DATASETS, QUICK, ROOT, evaluate


def busy_threads(seconds=1.0):
    """CPU threads in use on the whole machine, averaged over an interval."""
    def sample():
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:9]]
        return sum(v), v[3] + v[4]
    total0, idle0 = sample()
    time.sleep(seconds)
    total1, idle1 = sample()
    return os.cpu_count() * (1 - (idle1 - idle0) / max(1, total1 - total0))


def gpu_busy(device):
    out = subprocess.run(["nvidia-smi", "-i", str(device), "--query-gpu=utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(out.stdout.strip() or 0)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def field(err, name):
    m = re.search(rf"^\s*{name}\s+([0-9.]+) s", err, re.M)
    return float(m.group(1)) if m else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--default-build", default=os.path.join(ROOT, "build-default"))
    ap.add_argument("--full-build", default=os.path.join(ROOT, "build-full"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--ks", default="1,2,4,8")
    ap.add_argument("--cpu-threads", default="1,12,24")
    ap.add_argument("--hybrid-threads", type=int, default=12)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-busy", type=float, default=3.0)
    ap.add_argument("--max-wait", type=float, default=6 * 3600, help="seconds to wait in total")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "final", "bench_final.csv"))
    args = ap.parse_args()

    ks = [int(k) for k in args.ks.split(",")]
    data_dir = os.path.join(ROOT, "data", "bench" + ("-quick" if args.quick else ""))
    out_dir = os.path.join(ROOT, "data", "final")
    for d in (data_dir, out_dir, os.path.dirname(os.path.abspath(args.out))):
        os.makedirs(d, exist_ok=True)
    seq = os.path.join(args.default_build, "bin", "poa_seq")
    evaluator = os.path.join(args.default_build, "bin", "poa_eval")

    # name, command prefix, OpenMP threads, k values
    variants = [(f"cpu-{t}t", [seq, "-t", t], t, [1]) for t in args.cpu_threads.split(",")]
    variants += [
        ("hybrid", [os.path.join(args.default_build, "bin", "poa_gpu"), "-d", str(args.device)], "1", ks),
        (f"hybrid-omp{args.hybrid_threads}",
         [os.path.join(args.full_build, "bin", "poa_gpu"), "-d", str(args.device)],
         str(args.hybrid_threads), ks),
        ("resident", [os.path.join(args.full_build, "bin", "poa_gpu_resident"), "-d", str(args.device)],
         "1", ks),
    ]

    names = args.datasets.split(",")
    reference, accuracy, inputs = {}, {}, {}
    for name in names:
        prefix = os.path.join(data_dir, name)
        inputs[name] = prefix + ".windows.txt"
        if not os.path.exists(inputs[name]):
            subprocess.run([sys.executable, os.path.join(ROOT, "tools", "simulate.py"), "-o", prefix,
                            *(QUICK if args.quick else DATASETS)[name]], check=True)
        for k in ks:
            ref = os.path.join(out_dir, f"{name}.ref.k{k}.fa")
            subprocess.run([seq, "-t", str(max(1, os.cpu_count() // 4)), "-k", str(k), "-o", ref,
                            inputs[name]], check=True, capture_output=True)
            reference[name, k] = digest(ref)
            accuracy[name, k] = evaluate(evaluator, ref, prefix + ".truth.fa")[0]

    runs, waited = [], 0.0
    raw_path = os.path.splitext(args.out)[0] + "_runs.csv"
    for rep in range(args.repeats):
        for name in names:
            for variant, cmd, threads, variant_ks in variants:
                for k in variant_ks:
                    while True:
                        before = busy_threads()
                        gpu = 0 if variant.startswith("cpu") else gpu_busy(args.device)
                        if before <= args.max_busy and gpu <= 5:
                            break
                        if waited > args.max_wait:
                            sys.exit(f"machine stayed busy ({before:.1f} threads); stopped after "
                                     f"{len(runs)} runs, see {raw_path}")
                        time.sleep(20)
                        waited += 21
                    out = os.path.join(out_dir, f"{name}.{variant}.k{k}.fa")
                    env = dict(os.environ, OMP_NUM_THREADS=threads)
                    r = subprocess.run([*cmd, "-k", str(k), "-o", out, inputs[name]],
                                       capture_output=True, text=True, env=env)
                    if r.returncode:
                        sys.exit(f"{variant} {name} k={k} failed ({r.returncode}):\n{r.stderr}")
                    if digest(out) != reference[name, k]:
                        sys.exit(f"{variant} {name} k={k}: output differs from poa_seq")
                    dp = field(r.stderr, "align" if variant.startswith("cpu") else "kernel")
                    runs.append({"repeat": rep, "dataset": name, "variant": variant, "k": k,
                                 "total_s": field(r.stderr, "total"), "dp_s": dp,
                                 "busy_before": round(before, 2), "busy_after": round(busy_threads(), 2)})
                    with open(raw_path, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(runs[0]), lineterminator="\n")
                        w.writeheader()
                        w.writerows(runs)
                    print(runs[-1], flush=True)

    groups = {}
    for r in runs:
        groups.setdefault((r["dataset"], r["variant"], r["k"]), []).append(r)
    base = {key[0]: statistics.median(r["total_s"] for r in rs)
            for key, rs in groups.items() if key[1] == "cpu-1t"}
    multi = {n: min(statistics.median(r["total_s"] for r in rs) for key, rs in groups.items()
                    if key[0] == n and key[1].startswith("cpu-")) for n in names}
    rows = []
    for (name, variant, k), rs in groups.items():
        totals = [r["total_s"] for r in rs]
        med = statistics.median(totals)
        rows.append({"dataset": name, "variant": variant, "k": k, "runs": len(rs),
                     "total_s": round(med, 3), "min_s": min(totals), "max_s": max(totals),
                     # CPU DP time is summed over threads
                     "dp_s": round(statistics.median(r["dp_s"] for r in rs), 3),
                     "speedup_vs_cpu_1t": round(base[name] / med, 2) if name in base else "",
                     "speedup_vs_best_cpu": round(multi[name] / med, 2),
                     "identity": accuracy[name, k]})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("written to", args.out)


if __name__ == "__main__":
    main()
