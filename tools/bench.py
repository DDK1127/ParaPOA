#!/usr/bin/env python3
"""Benchmarks CPU sequential POA against GPU POA for several snapshot group
sizes k, and measures consensus accuracy.

Datasets are simulated on first use (into data/bench/). Each configuration is
run --repeats times and the median time is reported. Results are written to a
CSV file and printed as a Markdown table.

Example (on the lab server):
    python3 tools/bench.py --device 0
    python3 tools/bench.py --quick          # small datasets, one repeat
"""
import argparse
import csv
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# name: simulate.py arguments
DATASETS = {
    "many-windows": ["--windows", "2000", "--reads", "30", "--seed", "21"],
    "few-windows": ["--windows", "50", "--reads", "200", "--seed", "22"],
    "varied-reads": ["--windows", "1000", "--reads", "5", "--reads-max", "120", "--seed", "23"],
}
QUICK = {
    "many-windows": ["--windows", "200", "--reads", "30", "--seed", "21"],
    "few-windows": ["--windows", "10", "--reads", "100", "--seed", "22"],
}


def run(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.exit(f"command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr}")
    return r


def seconds(stderr, label):
    m = re.search(rf"^\s*{label}\s+([0-9.]+) s", stderr, re.M)
    return float(m.group(1)) if m else float("nan")


def evaluate(poa_eval, fa, ref):
    out = run([poa_eval, fa, ref]).stdout
    identity = float(re.search(r"identity ([0-9.]+)", out).group(1))
    exact = float(re.search(r"exact \d+ \(([0-9.]+)%\)", out).group(1))
    return identity, exact


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=os.path.join(ROOT, "build", "bin"))
    ap.add_argument("--device", type=int, default=0, help="GPU index")
    ap.add_argument("--ks", default="1,2,4,8", help="GPU snapshot group sizes")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--datasets", default=None, help="comma-separated subset")
    ap.add_argument("--no-cpu", action="store_true", help="skip the CPU baseline")
    ap.add_argument("--quick", action="store_true", help="small datasets, one repeat")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "bench.csv"))
    args = ap.parse_args()

    datasets = QUICK if args.quick else DATASETS
    if args.datasets:
        datasets = {k: v for k, v in datasets.items() if k in args.datasets.split(",")}
    repeats = 1 if args.quick else args.repeats
    ks = [int(k) for k in args.ks.split(",")]
    exe = lambda name: os.path.join(args.build, name + (".exe" if os.name == "nt" else ""))
    data_dir = os.path.join(ROOT, "data", "bench" + ("-quick" if args.quick else ""))
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    env = dict(os.environ)

    rows = []
    for name, sim_args in datasets.items():
        prefix = os.path.join(data_dir, name)
        if not os.path.exists(prefix + ".windows.txt"):
            run([sys.executable, os.path.join(ROOT, "tools", "simulate.py"), "-o", prefix, *sim_args])
        windows = prefix + ".windows.txt"
        truth = prefix + ".truth.fa"

        configs = [] if args.no_cpu else [("cpu", 1)]
        configs += [("gpu", k) for k in ks]
        ref_k1 = None
        for impl, k in configs:
            out = f"{prefix}.{impl}.k{k}.fa"
            if impl == "cpu":
                cmd = [exe("poa_seq"), "-k", str(k), "-o", out, windows]
            else:
                cmd = [exe("poa_gpu"), "-d", str(args.device), "-k", str(k), "-o", out, windows]
            times, kernels = [], []
            for _ in range(repeats):
                err = run(cmd, env).stderr
                times.append(seconds(err, "total"))
                kernels.append(seconds(err, "kernel") if impl == "gpu" else seconds(err, "align"))
            m = re.search(r"([0-9.]+) duplicate nodes \(([0-9.]+)%\)", err) or \
                re.search(r"(\d+) duplicate nodes \(([0-9.]+)%\)", err)
            dup_pct = float(m.group(2)) if m else float("nan")
            identity, exact = evaluate(exe("poa_eval"), out, truth)
            if impl == "gpu" and k == 1:
                ref_k1 = out
            same_k1 = evaluate(exe("poa_eval"), out, ref_k1)[1] if ref_k1 else float("nan")
            rows.append({
                "dataset": name, "impl": impl, "k": k,
                "total_s": statistics.median(times),
                "dp_s": statistics.median(kernels),
                "identity": identity, "exact_windows_pct": exact,
                "same_as_k1_pct": same_k1, "duplicate_nodes_pct": dup_pct,
            })
            print(f"{name:13s} {impl} k={k:<2d} total {rows[-1]['total_s']:8.3f} s  "
                  f"identity {identity:.5f}", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nwritten to {args.out}\n")
    print("| dataset | impl | k | total (s) | DP (s) | speedup vs CPU | DP speedup vs GPU k=1 "
          "| identity | same as k=1 | duplicate nodes |")
    print("|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|")
    for r in rows:
        cpu = next((x for x in rows if x["dataset"] == r["dataset"] and x["impl"] == "cpu"), None)
        g1 = next((x for x in rows if x["dataset"] == r["dataset"] and x["impl"] == "gpu"
                   and x["k"] == 1), None)
        sp = f"{cpu['total_s'] / r['total_s']:.1f}x" if cpu else "-"
        dsp = f"{g1['dp_s'] / r['dp_s']:.1f}x" if g1 and r["impl"] == "gpu" else "-"
        same = "-" if r["same_as_k1_pct"] != r["same_as_k1_pct"] else f"{r['same_as_k1_pct']:.0f}%"
        print(f"| {r['dataset']} | {r['impl']} | {r['k']} | {r['total_s']:.2f} | {r['dp_s']:.2f} "
              f"| {sp} | {dsp} | {100 * r['identity']:.3f}% | {same} "
              f"| {r['duplicate_nodes_pct']:.2f}% |")


if __name__ == "__main__":
    main()
