#!/usr/bin/env python3
"""Shuffles the order of the reads inside every window of a windows file
(the backbone stays first). Used to measure how much standard POA depends on
the order in which reads are added.

Example:
    python3 tools/shuffle_reads.py data/small.windows.txt data/small.shuf1.windows.txt --seed 1
"""
import argparse
import random


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    with open(args.input) as f:
        lines = f.read().splitlines()

    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("W "):
            n = int(line.split()[2])
            reads = lines[i + 2:i + 2 + n]
            rng.shuffle(reads)
            out += [line, lines[i + 1]] + reads
            i += 2 + n
        else:
            out.append(line)
            i += 1

    with open(args.output, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
