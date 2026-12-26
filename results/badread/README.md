# Snapshot Accuracy with Sequence-Dependent Errors

The other accuracy results in this repository use uniform errors on random
sequences. This study checks whether snapshot grouping costs more accuracy on
real genome sequence and with errors that favor homopolymers.

## Data

500 bp windows; 300 windows with 30 reads (`r30`) or 60 windows with 200 reads
(`r200`). The number in a dataset name is the mean read identity.

| name | sequence | read errors | deletions in homopolymers |
|:--|:--|:--|--:|
| `random` | E. coli K-12 MG1655 (U00096.3) | Badread v0.4.2, `random` model | 14.7% |
| `nanopore2023` | same windows | Badread v0.4.2, `nanopore2023` model | 24.7% |
| `homopolymer` | random | `simulate.py --homopolymer-factor 5` | 37.9% |

The last column is the share of read deletions in runs of three or more equal
bases, measured on the 90% / 30-read data. Such runs hold about 16% of all bases.
All reads in this study are simulated; see [real nanopore reads](../real/README.md) for real data.

## Results

Extra consensus errors per 10 kb compared with k = 1, with a 95% bootstrap
interval over windows. Positive is worse. The outer 20 bases of each window are
ignored (see below). "Shuffled order" is standard POA (k = 1) with the reads in
another order, which shows the noise level of POA itself.

| dataset | k = 1 inner identity | k=2 | k=4 | k=8 | k=16 | k=32 | shuffled order (3 seeds) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| random-95-r30 | 99.999% | +0.2 [0.0, 0.5] | +0.2 [0.0, 0.5] | +0.4 [0.1, 0.7] | +1.4 [0.8, 2.1] | +69.3 [65.4, 73.3] | +0.0 to +0.2 |
| random-90-r30 | 99.992% | +0.3 [-0.1, 0.7] | +0.7 [0.1, 1.4] | +0.9 [0.3, 1.7] | +5.4 [4.1, 6.9] | +74.3 [70.4, 78.2] | +0.4 to +0.6 |
| random-95-r200 | 100.000% | +0.4 [0.0, 1.1] | +0.4 [0.0, 1.1] | +0.4 [0.0, 1.1] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 to +1.1 |
| random-90-r200 | 99.982% | -0.7 [-2.9, 1.4] | -0.4 [-2.9, 2.9] | +0.7 [-1.8, 3.6] | -0.4 [-2.9, 2.9] | -0.4 [-2.9, 2.2] | -0.4 to +1.8 |
| nanopore2023-95-r30 | 99.997% | +0.1 [-0.1, 0.4] | +0.3 [-0.1, 0.7] | +0.4 [-0.1, 1.0] | +2.5 [1.6, 3.4] | +77.0 [72.2, 81.8] | +0.1 to +0.2 |
| nanopore2023-90-r30 | 99.967% | +0.5 [-0.4, 1.3] | +0.2 [-0.9, 1.2] | +2.6 [1.2, 4.1] | +11.8 [9.5, 14.3] | +83.0 [78.2, 88.0] | +0.3 to +1.5 |
| nanopore2023-95-r200 | 99.993% | +0.7 [0.0, 1.8] | +0.0 [-1.8, 1.8] | +0.7 [0.0, 1.8] | +1.1 [0.0, 2.5] | +0.4 [-1.4, 2.2] | -0.7 to +0.0 |
| nanopore2023-90-r200 | 99.949% | -2.5 [-5.8, 0.0] | -1.1 [-5.8, 3.6] | +1.8 [-3.3, 6.9] | +2.2 [-1.8, 6.5] | +1.4 [-2.9, 5.4] | -1.4 to +1.8 |
| homopolymer-90-r30 | 99.882% | -1.6 [-2.7, -0.6] | -2.5 [-4.2, -0.9] | -4.2 [-6.2, -2.2] | -0.8 [-3.1, 1.4] | +52.5 [48.0, 57.2] | -0.5 to +0.4 |
| homopolymer-90-r200 | 99.938% | -0.4 [-2.5, 1.4] | +0.7 [-2.5, 4.3] | -2.5 [-6.2, 1.1] | -2.2 [-5.8, 1.4] | -2.9 [-6.5, 0.7] | -1.4 to +2.2 |

Full numbers, including whole-window identity: [accuracy.csv](accuracy.csv).

- **k = 2 and 4:** every difference is at most 1 error per 10 kb, or an improvement.
- **k = 8:** with 30 reads the cost is small but measurable on E. coli windows,
  up to 2.6 errors per 10 kb (0.026 percentage points) with `nanopore2023` at
  90% identity. With 200 reads it is not distinguishable from zero.
- **k = 16 with 30 reads:** up to 12 errors per 10 kb. With 200 reads there is
  still no measurable loss.
- **k = 32 with 30 reads:** all reads align to the backbone only, and accuracy
  drops by 0.5 to 0.8 percentage points. What matters is k relative to the
  number of reads, so k should stay well below the coverage.
- **Homopolymer errors:** they lower the accuracy of standard POA, but do not
  make snapshots worse. In `homopolymer-90-r30`, k = 2 to 8 was slightly better
  than k = 1. The cause was not investigated.

## Why 200 reads look less accurate than 30

Whole-window identity falls with coverage (for example 99.87% with 30 reads and
99.68% with 200, `nanopore2023-95`). Nearly all of the loss is extra bases at
the window ends: without the outer 20 bases, both are above 99.99%. The
consensus is the path with the highest total weight, so it also takes
low-support insertions before the first and after the last true base, and more
reads make such insertions more likely. It affects every k alike. Trimming
low-coverage ends would avoid it; this is not implemented.

## Reproduce

```bash
python3 -m venv venv && venv/bin/pip install "git+https://github.com/rrwick/Badread.git@v0.4.2"
# ecoli.fa: NCBI nucleotide U00096.3 in FASTA format
venv/bin/python tools/simulate_badread.py --reference ecoli.fa -o data/badread/nanopore2023-90-r30 \
    --windows 300 --reads 30 --seed 31 --error-model nanopore2023 --identity 90 --identity-max 94
python3 tools/simulate.py -o data/badread/homopolymer-90-r30 --windows 300 --reads 30 --seed 41 \
    --homopolymer-factor 5
venv/bin/python tools/accuracy_sweep.py --poa build/bin/poa_seq --out accuracy.csv \
    data/badread/nanopore2023-90-r30 data/badread/homopolymer-90-r30
```

The 200-read sets use `--windows 60 --reads 200` with seed 32 (Badread) or 42
(`simulate.py`). The 95% sets use `--identity 95 --identity-max 99`.
