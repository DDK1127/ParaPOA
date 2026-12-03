#!/usr/bin/env python3
"""End-to-end test: simulate a small dataset, run poa_seq, and check the
consensus accuracy with poa_eval. Run by ctest; works on every platform."""
import argparse
import os
import re
import subprocess
import sys

MIN_IDENTITY = 0.995


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poa-seq", required=True)
    ap.add_argument("--poa-eval", required=True)
    ap.add_argument("--workdir", required=True)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    prefix = os.path.join(args.workdir, "sim")
    out = os.path.join(args.workdir, "k1.fa")

    run([sys.executable, os.path.join(here, "..", "tools", "simulate.py"),
         "-o", prefix, "--windows", "50", "--reads", "20", "--seed", "7"])
    r = run([args.poa_seq, "-o", out, prefix + ".windows.txt"])
    print(r.stderr, end="")
    r = run([args.poa_eval, out, prefix + ".truth.fa"])
    print(r.stdout, end="")

    m = re.search(r"identity ([0-9.]+)", r.stdout)
    identity = float(m.group(1)) if m else 0.0
    if identity < MIN_IDENTITY:
        print(f"FAIL: identity {identity} < {MIN_IDENTITY}")
        return 1
    print(f"PASS: identity {identity} >= {MIN_IDENTITY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
