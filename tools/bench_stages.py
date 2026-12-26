#!/usr/bin/env python3
"""Measures where the time goes in the GPU versions at k = 8.

Runs hybrid (1 and 12 CPU threads) and GPU-resident POA in interleaved passes
and groups the stage times that the programs print:
    kernel     DP alignment and traceback on the GPU
    transfer   packing, copies between CPU and GPU, unpacking
    graph      graph initialization, fusion, topological sort, CSR snapshot
    other      consensus, statistics and everything not timed separately
Reports the median of each group. Linux only; same builds as bench_final.py.
"""
import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
import time

from bench import ROOT
from bench_final import busy_threads

HYBRID = {"kernel": ["kernel"], "transfer": ["pack", "h2d", "d2h", "unpack"], "graph": ["fuse", "toposort"]}
RESIDENT = {"kernel": ["kernel"], "transfer": ["packgpu", "outpack", "h2d", "d2h"],
            "graph": ["initgpu", "fusegpu", "topogpu", "csrgpu"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="many-windows,few-windows,varied-reads")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-busy", type=float, default=3.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "stages", "stages.csv"))
    args = ap.parse_args()
    variants = [("hybrid", "build-default/bin/poa_gpu", "1", HYBRID),
                ("hybrid-omp12", "build-full/bin/poa_gpu", "12", HYBRID),
                ("resident", "build-full/bin/poa_gpu_resident", "1", RESIDENT)]
    runs = []
    for rep in range(args.repeats):
        for name in args.datasets.split(","):
            for variant, binary, threads, groups in variants:
                while (busy := busy_threads()) > args.max_busy:
                    time.sleep(20)
                r = subprocess.run([os.path.join(ROOT, binary), "-k", "8", "-o", os.devnull,
                                    os.path.join(ROOT, "data", "bench", name + ".windows.txt")],
                                   capture_output=True, text=True,
                                   env=dict(os.environ, OMP_NUM_THREADS=threads))
                if r.returncode:
                    sys.exit(f"{variant} {name} failed:\n{r.stderr}")
                stage = {m[1]: float(m[2]) for m in re.finditer(r"^\s*(\w+)\s+([0-9.]+) s\b", r.stderr, re.M)}
                row = {g: sum(stage[s] for s in names) for g, names in groups.items()}
                row["other"] = stage["total"] - sum(row.values())
                if row["other"] < 0:
                    sys.exit(f"{variant} {name}: stages exceed the total")
                runs.append({"repeat": rep, "dataset": name, "variant": variant,
                             **{g: round(t, 6) for g, t in row.items()}, "total": stage["total"],
                             "busy_before": round(busy, 2)})
    rows = []
    for key in dict.fromkeys((r["dataset"], r["variant"]) for r in runs):
        group = [r for r in runs if (r["dataset"], r["variant"]) == key]
        rows.append({"dataset": key[0], "variant": key[1], "k": 8, "runs": len(group),
                     **{c: round(statistics.median(r[c] for r in group), 4)
                        for c in ("kernel", "transfer", "graph", "other", "total")}})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for path, table in ((args.out, rows), (os.path.splitext(args.out)[0] + "_runs.csv", runs)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
