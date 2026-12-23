#!/usr/bin/env python3
"""Simulates POA windows: a random true sequence per window, a backbone
(draft) with a few errors, and noisy reads with substitutions, insertions and
deletions.

Writes <prefix>.windows.txt (input of poa_seq) and <prefix>.truth.fa.

Example:
    python3 tools/simulate.py -o data/small --windows 100 --reads 30
"""
import argparse
import itertools
import os
import random

BASES = "ACGT"


def mutate(seq, rng, sub, ins, dele):
    out = []
    for c in seq:
        r = rng.random()
        if r < dele:
            pass
        elif r < dele + sub:
            out.append(rng.choice([b for b in BASES if b != c]))
        else:
            out.append(c)
        if rng.random() < ins:
            out.append(rng.choice(BASES))
    return "".join(out)


def run_lengths(seq):
    """Length of the homopolymer run that each base belongs to."""
    out = []
    for _, group in itertools.groupby(seq):
        n = len(list(group))
        out += [n] * n
    return out


def mutate_homopolymer(seq, rng, sub, ins, dele, factor):
    """Like mutate, but indels are `factor` times as likely in runs of three or
    more equal bases, where an insertion repeats the base. The rates are scaled
    so that the expected number of indels stays the same."""
    weights = [factor if n >= 3 else 1 for n in run_lengths(seq)]
    scale = len(seq) / sum(weights)
    out = []
    for c, w in zip(seq, weights):
        r = rng.random()
        d = min(0.45, dele * w * scale)
        if r < d:
            pass
        elif r < d + sub:
            out.append(rng.choice([b for b in BASES if b != c]))
        else:
            out.append(c)
        if rng.random() < min(0.45, ins * w * scale):
            out.append(c if w > 1 else rng.choice(BASES))
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--prefix", required=True, help="output path prefix")
    ap.add_argument("--windows", type=int, default=100)
    ap.add_argument("--window-len", type=int, default=500)
    ap.add_argument("--reads", type=int, default=30,
                    help="reads per window (or the minimum, with --reads-max)")
    ap.add_argument("--reads-max", type=int, default=None,
                    help="if set, reads per window is uniform in [--reads, --reads-max]")
    ap.add_argument("--sub", type=float, default=0.04, help="substitution rate per base")
    ap.add_argument("--ins", type=float, default=0.03, help="insertion rate per base")
    ap.add_argument("--del", dest="dele", type=float, default=0.03, help="deletion rate per base")
    ap.add_argument("--backbone-error", type=float, default=0.02,
                    help="total error rate of the backbone (split evenly sub/ins/del)")
    ap.add_argument("--homopolymer-factor", type=float, default=1,
                    help="how much likelier read indels are in runs of >= 3 equal bases "
                         "(default 1: uniform errors)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    be = args.backbone_error / 3
    os.makedirs(os.path.dirname(args.prefix) or ".", exist_ok=True)

    with open(args.prefix + ".windows.txt", "w") as wf, open(args.prefix + ".truth.fa", "w") as tf:
        info = vars(args)
        if args.homopolymer_factor == 1:  # keep the files of existing benchmarks unchanged
            info = {k: v for k, v in info.items() if k != "homopolymer_factor"}
        wf.write(f"# simulate.py {info}\n")
        for w in range(args.windows):
            truth = "".join(rng.choice(BASES) for _ in range(args.window_len))
            n = args.reads if args.reads_max is None else rng.randint(args.reads, args.reads_max)
            wf.write(f"W {w} {n}\n{mutate(truth, rng, be, be, be)}\n")
            for _ in range(n):
                if args.homopolymer_factor == 1:
                    read = mutate(truth, rng, args.sub, args.ins, args.dele)
                else:
                    read = mutate_homopolymer(truth, rng, args.sub, args.ins, args.dele,
                                              args.homopolymer_factor)
                wf.write(read + "\n")
            tf.write(f">w{w}\n{truth}\n")


if __name__ == "__main__":
    main()
