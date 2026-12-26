# Real Nanopore Reads

Speed and accuracy on real reads of *E. coli* K-12 MG1655.

## Data

- **Reads:** [ERR17025883](https://www.ebi.ac.uk/ena/browser/view/ERR17025883), PromethION,
  study PRJEB85558 (MicroBench, Aalborg University). Only the first 400 MB of the 1.6 GB
  FASTQ file are used.
- **Reference:** GenBank U00096.3.

`tools/prepare_real_reads.py` drops reads that are shorter than 1,000 bases, have a mean
quality below 7 or map ambiguously, maps the rest with minimap2, and cuts out the piece of
each read that spans a 500 bp window. The first piece is the backbone. The reference places
the reads and measures accuracy, but never enters the graph.

| dataset | name in the CSV files | windows | reads per window | mean read error |
|:--|:--|--:|--:|--:|
| real-many | `real-new` | 2,000 | 30 | 1.2% |
| real-few | `real-new-few` | 50 | 50 | 1.4% |

## Speed

Same machine, programs and protocol as the [final comparison](../final/README.md).
Median of five passes; speedup over the best CPU run in parentheses. All outputs were
byte-identical to single-threaded `poa_seq` with the same k.

| variant | k | real-many | real-few |
|:--|--:|--:|--:|
| cpu-1t | 1 | 13.327 s (0.1x) | 0.613 s (0.1x) |
| cpu-12t | 1 | 1.476 s (0.8x) | 0.080 s (0.9x) |
| cpu-24t | 1 | 1.237 s (1.0x) | 0.075 s (1.0x) |
| hybrid | 1 | 2.526 s (0.5x) | 0.213 s (0.4x) |
| hybrid | 2 | 1.558 s (0.8x) | 0.117 s (0.6x) |
| hybrid | 4 | 1.226 s (1.0x) | 0.074 s (1.0x) |
| hybrid | 8 | 1.005 s (1.2x) | 0.053 s (1.4x) |
| hybrid-omp12 | 1 | 0.879 s (1.4x) | 0.185 s (0.4x) |
| hybrid-omp12 | 2 | 0.591 s (2.1x) | 0.100 s (0.7x) |
| hybrid-omp12 | 4 | 0.532 s (2.3x) | 0.060 s (1.2x) |
| hybrid-omp12 | 8 | 0.482 s (2.6x) | 0.041 s (1.8x) |
| resident | 1 | 0.404 s (3.1x) | 0.169 s (0.4x) |
| resident | 2 | 0.335 s (3.7x) | 0.095 s (0.8x) |
| resident | 4 | 0.310 s (4.0x) | 0.061 s (1.2x) |
| resident | 8 | 0.294 s (4.2x) | 0.044 s (1.7x) |

Speedups of `resident` at k = 8:

| dataset | vs. 1 CPU thread | vs. best CPU | gain from k (k = 1 to 8) | vs. hybrid-omp12, k = 8 |
|:--|--:|--:|--:|--:|
| real-many | 45.3x | 4.2x | 1.4x | 1.6x |
| real-few | 13.9x | 1.7x | 3.8x | 0.9x |

On real-few the whole input takes less than 0.1 s on the CPU, so there is little to
speed up, and `hybrid-omp12` is slightly faster than `resident`.

## Accuracy

Extra consensus errors per 10 kb compared with k = 1, with a 95% bootstrap interval. The
outer 20 bases of each window are ignored.

| dataset | k = 1 inner identity | k=2 | k=4 | k=8 | k=16 | k=32 |
|:--|--:|--:|--:|--:|--:|--:|
| real-many | 100.0% | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +22.3 [19.57, 25.18] |
| real-few | 100.0% | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] |

For k up to 16 every consensus matched the reference exactly inside the window ends. With
30 reads, k = 32 puts all reads in one group, so no read sees another one.

This is one run of one bacterium with a low error rate. The accuracy result does not
carry over to noisier reads, which can lose more accuracy; use a smaller k there.

Files: [speed.csv](speed.csv), [speed_runs.csv](speed_runs.csv), [accuracy.csv](accuracy.csv).

## Reproduce

```bash
curl -r 0-399999999 -o ERR17025883.fastq.gz \
    https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR170/083/ERR17025883/ERR17025883.fastq.gz
pip install mappy edlib
# ecoli.fa: NCBI nucleotide U00096.3 in FASTA format
python3 tools/prepare_real_reads.py --reference ecoli.fa --reads ERR17025883.fastq.gz \
    -o data/bench/real-new --windows 2000 --reads-per-window 30
python3 tools/prepare_real_reads.py --reference ecoli.fa --reads ERR17025883.fastq.gz \
    -o data/bench/real-new-few --windows 50 --reads-per-window 50
python3 tools/bench_final.py --datasets real-new,real-new-few --out results/real/speed.csv
python3 tools/accuracy_sweep.py --poa build/bin/poa_seq --out accuracy.csv \
    data/bench/real-new data/bench/real-new-few
```
