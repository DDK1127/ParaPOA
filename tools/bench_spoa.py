#!/usr/bin/env python3
"""Times spoa (tools/spoa_baseline.cpp) on the benchmark inputs.

Interleaves spoa with GPU-resident POA (k = 8), which serves as a check that the
machine behaves as in bench_final.py. Waits for a quiet machine like that
script. The consensus of spoa may differ from ours, so its identity to the
truth is reported and its output must not depend on the number of threads.

Linux only. Writes <out> (medians) and <out>_runs.csv.
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys
import tempfile
import time

from bench import ROOT, evaluate
from bench_final import busy_threads, digest, field


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spoa", required=True, help="spoa_baseline binary")
    ap.add_argument("--full-build", default=os.path.join(ROOT, "build-full"))
    ap.add_argument("--datasets", default="many-windows,few-windows,varied-reads,real-new,real-new-few")
    ap.add_argument("--threads", default="1,12,24")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-busy", type=float, default=3.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "spoa", "spoa.csv"))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    evaluator = os.path.join(args.full_build, "bin", "poa_eval")
    variants = [(f"spoa-{t}t", [args.spoa, "-t", t]) for t in args.threads.split(",")]
    variants.append(("resident-k8", [os.path.join(args.full_build, "bin", "poa_gpu_resident"), "-k", "8"]))
    runs, outputs, identity = [], {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for rep in range(args.repeats):
            for name in args.datasets.split(","):
                prefix = os.path.join(ROOT, "data", "bench", name)
                for variant, cmd in variants:
                    while (before := busy_threads()) > args.max_busy:
                        time.sleep(20)
                    out = os.path.join(tmp, "out.fa")
                    r = subprocess.run([*cmd, "-o", out, prefix + ".windows.txt"],
                                       capture_output=True, text=True)
                    if r.returncode:
                        sys.exit(f"{variant} {name} failed:\n{r.stderr}")
                    key = name, variant.split("-")[0]
                    if outputs.setdefault(key, digest(out)) != digest(out):
                        sys.exit(f"{variant} {name}: output changed between runs")
                    if key not in identity:
                        identity[key] = evaluate(evaluator, out, prefix + ".truth.fa")[0]
                    runs.append({"repeat": rep, "dataset": name, "variant": variant,
                                 "total_s": field(r.stderr, "total"), "busy_before": round(before, 2),
                                 "busy_after": round(busy_threads(), 2)})
                    print(runs[-1], flush=True)
    rows = []
    for name, variant in dict.fromkeys((r["dataset"], r["variant"]) for r in runs):
        t = [r["total_s"] for r in runs if (r["dataset"], r["variant"]) == (name, variant)]
        rows.append({"dataset": name, "variant": variant, "runs": len(t),
                     "total_s": round(statistics.median(t), 3), "min_s": min(t), "max_s": max(t),
                     "identity": identity[name, variant.split("-")[0]]})
    for path, table in ((args.out, rows), (os.path.splitext(args.out)[0] + "_runs.csv", runs)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    print("written to", args.out)


if __name__ == "__main__":
    main()
