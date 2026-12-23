#!/usr/bin/env python3
"""Measures how snapshot size k changes consensus accuracy.

For each dataset prefix (<prefix>.windows.txt, <prefix>.truth.fa) runs poa_seq
for every k, plus k = 1 with shuffled read order as a noise reference. Reports
the consensus error against the truth and the paired difference from k = 1
with a 95% bootstrap interval over windows. The CPU program gives the same
output as the GPU programs, so no GPU is needed. "inner" ignores errors within
20 bases of the window ends, where the consensus often has a few extra bases.

Needs edlib (pip install edlib; also installed with Badread).

Example:
    python3 tools/accuracy_sweep.py --poa build/bin/poa_seq --out results/badread/accuracy.csv data/ont
"""
import argparse
import csv
import os
import random
import subprocess
import sys
import tempfile

import edlib

HERE = os.path.dirname(os.path.abspath(__file__))


def read_fasta(path):
    with open(path) as f:
        return [r.split("\n", 1)[1].replace("\n", "") for r in f.read().split(">")[1:]]


def distance(a, b):
    return edlib.align(a, b, task="distance")["editDistance"]


def inner_distance(consensus, truth, margin=20):
    """Errors against the truth without its first and last bases, with free
    ends in the consensus: excludes errors at the window boundaries."""
    return edlib.align(truth[margin:-margin], consensus, mode="HW", task="distance")["editDistance"]


def read_error(prefix, truth, sample=2000):
    """Mean edit distance of the reads to their window, per true base."""
    pairs, w = [], -1
    with open(prefix + ".windows.txt") as f:
        lines = [x.strip() for x in f if not x.startswith("#")]
    i = 0
    while i < len(lines):
        w += 1
        n = int(lines[i].split()[2])
        pairs += [(r, truth[w]) for r in lines[i + 2:i + 2 + n]]
        i += 2 + n
    pairs = random.Random(1).sample(pairs, min(sample, len(pairs)))
    return sum(distance(r, t) for r, t in pairs) / sum(len(t) for _, t in pairs)


def paired(errors, base, bases):
    """Extra errors per 10 kb compared with k = 1, and a 95% bootstrap interval."""
    diff = [a - b for a, b in zip(errors, base)]
    rng = random.Random(1)
    boot = sorted(sum(rng.choices(diff, k=len(diff))) for _ in range(2000))
    return tuple(round(1e4 * x / bases, 2) for x in (sum(diff), boot[50], boot[1949]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--poa", required=True, help="poa_seq binary")
    ap.add_argument("--ks", default="1,2,4,8,16,32")
    ap.add_argument("--shuffles", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for prefix in args.prefixes:
        truth = read_fasta(prefix + ".truth.fa")
        bases = sum(map(len, truth))
        raw = read_error(prefix, truth)
        base = base_inner = None
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [(f"k={k}", k, prefix + ".windows.txt") for k in map(int, args.ks.split(","))]
            for s in range(1, args.shuffles + 1):
                path = os.path.join(tmp, f"shuffle{s}.txt")
                subprocess.run([sys.executable, os.path.join(HERE, "shuffle_reads.py"),
                                prefix + ".windows.txt", path, "--seed", str(s)], check=True,
                               capture_output=True)
                jobs.append((f"k=1 shuffled {s}", 1, path))
            for label, k, windows in jobs:
                out = os.path.join(tmp, "out.fa")
                log = subprocess.run([args.poa, "-t", str(args.threads), "-k", str(k), "-o", out, windows],
                                     check=True, capture_output=True, text=True).stderr
                consensus = read_fasta(out)
                errors = [distance(a, b) for a, b in zip(consensus, truth)]
                inner = [inner_distance(a, b) for a, b in zip(consensus, truth)]
                if base is None:
                    base, base_inner = errors, inner
                extra, low, high = paired(errors, base, bases)
                extra_inner, low_inner, high_inner = paired(inner, base_inner, bases - 40 * len(truth))
                rows.append({
                    "dataset": os.path.basename(prefix), "config": label, "windows": len(truth),
                    "read_error_pct": round(100 * raw, 2),
                    "identity_pct": round(100 * (1 - sum(errors) / bases), 4),
                    "exact_windows_pct": round(100 * errors.count(0) / len(errors), 1),
                    "extra_errors_per_10kb": extra, "ci95_low": low, "ci95_high": high,
                    "inner_identity_pct": round(100 * (1 - sum(inner) / (bases - 40 * len(truth))), 4),
                    "inner_extra_per_10kb": extra_inner, "inner_ci95_low": low_inner,
                    "inner_ci95_high": high_inner,
                    "duplicate_nodes_pct": float(log.split("duplicate nodes (")[1].split("%")[0]),
                })
                print(*rows[-1].values(), sep="\t", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
