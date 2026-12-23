#!/usr/bin/env python3
"""Makes POA windows from a real genome with reads sequenced by Badread.

Each window is a random piece of the reference. Badread's error model then
sequences it once per read, half of the reads from the reverse strand (and
turned back, as an aligner would do). Compared with simulate.py, errors depend
on the sequence: nanopore models concentrate them in homopolymers. Use
--error-model random for a control with the same genome and identity.

The backbone is a separate read of the window with --backbone-identity.
Writes <prefix>.windows.txt and <prefix>.truth.fa.

Needs the Python version of Badread (v0.5+ is a Rust program):
    pip install "git+https://github.com/rrwick/Badread.git@v0.4.2"

Example:
    python3 tools/simulate_badread.py --reference ecoli.fa -o data/ont --windows 100 --reads 30
"""
import argparse
import io
import multiprocessing
import os
import random

import numpy as np
from badread.error_model import ErrorModel
from badread.identities import Identities
from badread.qscore_model import QScoreModel
from badread.simulate import sequence_fragment

COMPLEMENT = str.maketrans("ACGT", "TGCA")
state = {}


def init(args):
    log = io.StringIO()
    state["args"] = args
    state["errors"] = ErrorModel(args.error_model, log)
    state["quals"] = QScoreModel("ideal", log)  # base qualities are not used
    state["identity"] = Identities(args.identity, args.identity_sd, args.identity_max, log)


def sequence(truth, identity, reverse):
    fragment = truth.translate(COMPLEMENT)[::-1] if reverse else truth
    seq = sequence_fragment(fragment, identity, state["errors"], state["quals"])[0]
    return seq.translate(COMPLEMENT)[::-1] if reverse else seq


def make_window(job):
    index, truth = job
    args = state["args"]
    # Seeded per window, so the output does not depend on the process count.
    random.seed(f"{args.seed}/{index}")
    np.random.seed([args.seed, index])
    backbone = sequence(truth, args.backbone_identity, False)
    reads = [sequence(truth, state["identity"].get_identity(), r % 2 == 1) for r in range(args.reads)]
    random.shuffle(reads)
    return index, truth, backbone, reads


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, help="genome FASTA (first sequence is used)")
    ap.add_argument("-o", "--prefix", required=True)
    ap.add_argument("--windows", type=int, default=100)
    ap.add_argument("--window-len", type=int, default=500)
    ap.add_argument("--reads", type=int, default=30, help="reads per window")
    ap.add_argument("--error-model", default="nanopore2023",
                    help="Badread model: nanopore2018/2020/2023, pacbio2016/2021 or random")
    ap.add_argument("--identity", type=float, default=95, help="mean read identity (%%)")
    ap.add_argument("--identity-max", type=float, default=99)
    ap.add_argument("--identity-sd", type=float, default=2.5)
    ap.add_argument("--backbone-identity", type=float, default=0.98)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()

    with open(args.reference) as f:
        genome = "".join(f.read().split(">")[1].split("\n")[1:]).upper()
    rng = random.Random(args.seed)
    jobs = []
    while len(jobs) < args.windows:
        start = rng.randrange(len(genome) - args.window_len)
        truth = genome[start:start + args.window_len]
        if set(truth) <= set("ACGT"):
            jobs.append((len(jobs), truth))

    os.makedirs(os.path.dirname(args.prefix) or ".", exist_ok=True)
    with multiprocessing.Pool(args.jobs, init, (args,)) as pool, \
            open(args.prefix + ".windows.txt", "w") as wf, open(args.prefix + ".truth.fa", "w") as tf:
        info = {k: v for k, v in vars(args).items() if k not in ("reference", "prefix", "jobs")}
        wf.write(f"# simulate_badread.py {info}\n")
        for index, truth, backbone, reads in pool.imap(make_window, jobs):
            wf.write(f"W {index} {len(reads)}\n{backbone}\n" + "\n".join(reads) + "\n")
            tf.write(f">w{index}\n{truth}\n")


if __name__ == "__main__":
    main()
