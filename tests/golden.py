#!/usr/bin/env python3
"""Runs a POA binary on the fixed datasets in tests/data and checks that its
output is identical to the expected files (<dataset>.k<K>.fa, produced by
poa_seq). Used for both poa_seq and poa_gpu.

Exit code 77 (ctest: skipped) if the binary reports that no GPU is available.
"""
import argparse
import glob
import os
import re
import subprocess
import sys

NO_GPU = 77


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poa", required=True, help="poa_seq or poa_gpu binary")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("extra", nargs="*", help="extra arguments for the binary")
    args = ap.parse_args()

    data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(args.workdir, exist_ok=True)
    expected_files = sorted(glob.glob(os.path.join(data, "*.k*.fa")))
    if not expected_files:
        print("no expected outputs found in", data)
        return 1

    failed = 0
    for expected in expected_files:
        name = os.path.basename(expected)
        dataset, k = re.match(r"(.+)\.k(\d+)\.fa$", name).groups()
        out = os.path.join(args.workdir, name)
        cmd = [args.poa, "--check", "-k", k, "-o", out, *args.extra,
               os.path.join(data, dataset + ".windows.txt")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == NO_GPU:
            print(r.stderr, end="")
            return NO_GPU
        if r.returncode != 0:
            print(f"FAIL {name}: exit code {r.returncode}\n{r.stderr}")
            failed += 1
            continue

        with open(expected) as f:
            want = f.read().split("\n")
        with open(out) as f:
            got = f.read().split("\n")
        diff = [i for i in range(max(len(want), len(got)))
                if i >= len(want) or i >= len(got) or want[i] != got[i]]
        windows = sorted({(want[i - 1] if i % 2 else want[i]) for i in diff if i < len(want)})
        if diff:
            print(f"FAIL {name}: {len(windows)} window(s) differ, first: {windows[:5]}")
            failed += 1
        else:
            print(f"PASS {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
