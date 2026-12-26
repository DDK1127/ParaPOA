#!/usr/bin/env python3
"""Cuts POA windows out of real sequencing reads.

Maps reads to a reference genome with minimap2 (mappy), divides the genome into
windows, and takes from every read the piece that is aligned to the window.
Only reads that span a whole window are used. The first piece of a window becomes the
backbone, so the reference is used to place reads and to measure accuracy, but
never enters the graph. Writes <prefix>.windows.txt and <prefix>.truth.fa.

Reads are used in file order. Reads shorter than --min-length, with a mean
quality below --min-quality or with an ambiguous mapping are skipped, and
so are windows with too few reads (for example in repeats).

Needs mappy (pip install mappy).

Example (every window of the genome, 30 reads each):
    python3 tools/prepare_real_reads.py --reference ecoli.fa --reads reads.fastq.gz \\
        -o data/real/genome --reads-per-window 30
"""
import argparse
import bisect
import gzip
import math
import multiprocessing
import os
import random

import mappy

state = {}


def read_fastq(path, max_reads):
    """Yields (sequence, quality); a truncated download simply ends early."""
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        try:
            for _ in range(max_reads):
                header, seq, _, qual = f.readline(), f.readline(), f.readline(), f.readline()
                if not header or not qual.endswith("\n"):
                    return
                yield seq.strip().upper(), qual.strip()
        except EOFError:
            return


def init(args, starts):
    state["args"], state["starts"] = args, starts
    state["aligner"] = mappy.Aligner(args.reference, preset="map-ont", best_n=5)


def cut(job):
    """Pieces of one read as (window index, sequence)."""
    seq, qual = job
    args, starts = state["args"], state["starts"]
    if len(seq) < args.min_length:
        return "short", []
    error = sum(10 ** (-(ord(c) - 33) / 10) for c in qual) / len(qual)
    if -10 * math.log10(max(error, 1e-9)) < args.min_quality:
        return "low quality", []
    hits = [h for h in state["aligner"].map(seq) if h.is_primary]
    if not hits:
        return "unmapped", []
    hit = max(hits, key=lambda h: h.blen)
    if hit.mapq < 20 or hit.q_en - hit.q_st < 0.8 * len(seq):
        return "ambiguous or partial", []

    first = bisect.bisect_left(starts, hit.r_st)
    last = bisect.bisect_right(starts, hit.r_en - args.window_len)
    if first >= last:
        return "used", []
    edges = sorted({p for s in starts[first:last] for p in (s, s + args.window_len)})
    # Walk the alignment and note the read position at every window edge.
    if hit.strand < 0:
        seq = mappy.revcomp(seq)
        q = len(seq) - hit.q_en
    else:
        q = hit.q_st
    r, at, e = hit.r_st, {}, 0
    for length, op in hit.cigar:
        if op in (0, 7, 8):
            while e < len(edges) and edges[e] <= r + length:
                at[edges[e]] = q + edges[e] - r
                e += 1
            r, q = r + length, q + length
        elif op in (2, 3):
            while e < len(edges) and edges[e] <= r + length:
                at[edges[e]] = q
                e += 1
            r += length
        else:
            q += length
    pieces = [(i, seq[at[starts[i]]:at[starts[i] + args.window_len]]) for i in range(first, last)]
    # A piece of very different length is a large structural error, not noise.
    lo, hi = 0.7 * args.window_len, 1.3 * args.window_len
    return "used", [(i, p) for i, p in pieces if lo <= len(p) <= hi and set(p) <= set("ACGT")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--reads", required=True, help="FASTQ, may be gzipped")
    ap.add_argument("-o", "--prefix", required=True)
    ap.add_argument("--windows", type=int, default=0, help="random subset; 0 = whole genome")
    ap.add_argument("--window-len", type=int, default=500)
    ap.add_argument("--reads-per-window", type=int, default=30, help="besides the backbone")
    ap.add_argument("--min-length", type=int, default=1000)
    ap.add_argument("--min-quality", type=float, default=7)
    ap.add_argument("--max-reads", type=int, default=10 ** 9)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()

    genome = next(s for _, s, _ in mappy.fastx_read(args.reference)).upper()
    starts = list(range(0, len(genome) - args.window_len + 1, args.window_len))
    if args.windows:
        # A few spare windows replace the ones without enough reads.
        starts = sorted(random.Random(args.seed).sample(starts, min(len(starts), args.windows * 5 // 4)))
    need = args.reads_per_window + 1
    windows = [[] for _ in starts]
    full, seen, reasons = 0, 0, {}
    with multiprocessing.Pool(args.jobs, init, (args, starts)) as pool:
        for reason, pieces in pool.imap(cut, read_fastq(args.reads, args.max_reads), chunksize=64):
            seen += 1
            reasons[reason] = reasons.get(reason, 0) + 1
            for i, piece in pieces:
                if len(windows[i]) < need:
                    windows[i].append(piece)
                    full += len(windows[i]) == need
            if full == len(starts):
                pool.terminate()
                break

    complete = [i for i, w in enumerate(windows) if len(w) == need]
    if args.windows:
        complete = sorted(random.Random(args.seed + 1).sample(complete, min(args.windows, len(complete))))
    os.makedirs(os.path.dirname(args.prefix) or ".", exist_ok=True)
    with open(args.prefix + ".windows.txt", "w") as wf, open(args.prefix + ".truth.fa", "w") as tf:
        wf.write(f"# prepare_real_reads.py {os.path.basename(args.reads)} "
                 f"reads_per_window={args.reads_per_window} window_len={args.window_len}\n")
        for n, i in enumerate(complete):
            wf.write(f"W {n} {need - 1}\n" + "\n".join(windows[i]) + "\n")
            tf.write(f">w{n}\n{genome[starts[i]:starts[i] + args.window_len]}\n")
    print(f"{args.prefix}: {len(complete)} windows of {len(starts)} candidates; "
          f"{seen} reads examined: {reasons}")


if __name__ == "__main__":
    main()
