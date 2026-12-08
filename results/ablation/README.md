# Ablation Study: Snapshot Grouping and GPU DP Optimizations

The fresh sweep is complete. At k=8, the four-factor configuration achieves
5.76x total and 10.10x kernel global speedup across the three full datasets.
All four factors help simultaneously in two of those datasets; Queue remains
workload-dependent. The production source is restored and unchanged.

This study covers four factors: Snapshot group size **S**, Parallel Prefix
Scan **P**, packed 16-bit DP scores **I**, and the GPU alignment Work Queue
**Q**. It measures their combined performance and conditional contributions,
including the accuracy tradeoff introduced by Snapshot grouping.

## Production source and experiment isolation

The previous unpublished commit `1e4bb29` was withdrawn. Production code and
the existing [results README](../../results/README.md) were restored to
`ea4c9bb2c2e989fb57ba507ab8a3b455db20459f`.

The production command-line interface, library headers, kernels, and tests
are not modified by this study. [prepare.sh](prepare.sh) exports that pinned
Git revision to an external working directory and applies
[benchmark-only.patch](benchmark-only.patch) there. The patch affects only
the temporary copy of the CUDA alignment implementation. It builds two
executables with the left-move scan compiled on and off, and fixes shared
DP/staging allocation caps. It does not add runtime switches to the
production program.

With P disabled, predecessor candidates are computed with the same score
format and table layout; lane zero then resolves the row's left dependency
serially. With P enabled, the original warp prefix scan is used. Both
variants retain one warp per alignment. Static scheduling uses one warp
per block; Q uses four independent warp workers per block. This common
baseline isolates the row scan and does not undo the older change from
128-thread alignment blocks to one-warp alignment blocks. These are
component ablations, rather than speedups between entire historical commits.

## Factors and configurations

| Factor | Disabled/reference level | Enabled level |
|:--|:--|:--|
| S: Snapshot grouping | k=1, standard read-by-read POA | k=8 in the primary binary study |
| P: Parallel Prefix Scan | Serial lane-zero left-move pass | Warp prefix scan |
| I: DP score storage | Forced int32 | Packed int16 when the conservative bound is safe; otherwise int32 |
| Q: GPU alignment Work Queue | Static task grid | Forced persistent work queue |

The primary study is the complete **2^4 factorial**, using k=1 and k=8:
16 configurations per dataset. Additional complete sweeps at k=2 and k=4
provide Snapshot sensitivity measurements, including the requested k=4
configuration. Together these form a **4 x 2 x 2 x 2 mixed-level factorial**:
32 configurations per dataset, or 96 across the three full datasets.

The eight P/I/Q settings are `none`, `P`, `I`, `Q`, `PI`, `PQ`, `IQ`, and
`PIQ`. A separate `PIQ-auto` setting measures the production scheduling
policy at all four k levels; it is excluded from the binary Q factor because
Auto may select the static grid.

## Inputs and protocol

| Full dataset | Windows | Reads per window | Simulation seed |
|:--|--:|:--|--:|
| many-windows | 2,000 | 30 | 21 |
| few-windows | 50 | 200 | 22 |
| varied-reads | 1,000 | 5 to 120 | 23 |

The versioned simulator generates approximately 500-bp windows with about
10% read errors. Correctness checks additionally cover both fixed datasets
and both quick datasets. Scoring is fixed at match=3, mismatch=-5, gap=-4.

Each of the 108 full-data configurations, including Auto, receives one
checked warm-up and **three timed repetitions**, giving **324 timed runs**.
All 36 k/variant configurations are rotated and reversed within each dataset
and repetition. Snapshot levels are interleaved with the other factors,
rather than measuring all repetitions of one k before moving to another k.
Runs are serial so two experiments do not compete for the GPU.

Both executables use the same compiler, build options, data, and configured
allocation limits: **6,144 MiB for DP buffers** and **2,048 MiB for the queue
staging estimate**. The existing free-memory safeguards can lower these
limits on smaller GPUs. Worker counts remain adaptive to each compiled
kernel's occupancy, task count, and byte budget; actual configured counts
are recorded, and are not measurements of active GPU occupancy.
Production retains its existing free-memory-based defaults; the fixed caps
are controls in the benchmark copies only.

GPU total time includes graph initialization, host packing, transfers,
alignment/traceback, CPU fusion, topological sorting, and consensus. It
excludes input loading, aligner initialization, and FASTA output. Kernel
timing includes the existing launch/synchronization overhead. Statistics
use medians of the three runs and retain sample minima and maxima.
CPU references are used for correctness, not as an independently timed
performance baseline in this factorial experiment.

## Baselines and effect definitions

The **global GPU baseline** for each dataset is `none, k=1`: all four
factors disabled. Every global speedup uses this same reference. The
summary also provides within-k speedups, but those do not include the
benefit of changing Snapshot k.

For a target k and elapsed time T:

```text
Combined four-factor speedup = T(k=1, none) / T(k, PIQ)

Remove Snapshot: T(k=1, PIQ) / T(k, PIQ)
Remove P:        T(k, IQ)    / T(k, PIQ)
Remove I:        T(k, PQ)    / T(k, PIQ)
Remove Q:        T(k, PI)    / T(k, PIQ)
```

A leave-one-out ratio above one means that keeping the factor helped in
the presence of the other three. Ratios near one require caution given
the small sample count. Sample ranges are descriptive and are not
confidence intervals or significance tests. Standalone speedups are not
multiplied to predict the combined result.

Cross-dataset aggregate speedups use an equal-weight geometric mean at a
fixed k. Snapshot-off and Snapshot-on configurations are shown separately;
their contributions are not hidden by resetting the baseline at every k.

## Correctness and Snapshot accuracy

P, I, and Q preserve the result at a **fixed k**. Every warm-up runs graph
and path checks; every timed and checked output is compared byte for byte
with the CPU reference at that k. Final node/duplicate-node statistics must
also match the CPU reference. Input and executable hashes key reference
caches, and compiled scan/cap markers verify the requested experimental
variant. Forced-Q runs must actually queue every task.

Snapshot k changes the graph seen by a read and can change the consensus.
Outputs across different k values are therefore not required to be equal.
For each dataset/k, the study records truth identity, its change from k=1
in **percentage points**, the exact number/fraction of windows whose
consensus matches k=1, identity to the k=1 consensus, and duplicate nodes.
GPU equality to the CPU at the same k establishes that P/I/Q do not add
another accuracy change.
Truth identity uses the evaluator's five-decimal fraction, so percentage-point
deltas inherit that reporting precision. Exact-match window percentages are
computed from integer window counts, rather than its rounded percentage text.

Before the sweep, the restored production CUDA build passed 5/5 CTest tests,
and its CPU-only build passed 3/3. Both experimental builds passed 5/5:
the scan-off build checked 9,641 complete CPU/GPU alignment paths and the
scan-on build checked 8,745. The path-test count adapts to the kernel's
runtime occupancy ceiling; these are 18,386 path comparisons across the
two builds.

## Fresh results

Measured on **2026-12-07, Asia/Taipei**, using an Intel Core i5-13400F,
an NVIDIA RTX 3060 with 12 GiB VRAM, WSL2, driver 610.88, GCC 13.3.0,
and CUDA 13.3.73. Builds used Release mode and CUDA architecture 86.
UTC start/end timestamps are in the environment file. No performance
measurements from the withdrawn commit were pooled into these results.

**The four methods can provide simultaneous benefits, but forcing Q on is
not beneficial for every workload.** At k=8, all four factors improve the
combined configuration in many-windows and varied-reads. In few-windows,
removing Q is faster. The combined speedup still remains positive there
because S, P, and I provide substantial gains.

### Primary complete 2^4 factorial

These are equal-weight geometric means across the **three full datasets**.
Every row uses `none, k=1` on its own dataset as the global reference.
S means k=8; its absence means k=1.

| Configuration | k | Global total speedup | Global kernel speedup |
|:--|--:|--:|--:|
| none | 1 | 1.00x | 1.00x |
| P | 1 | 1.71x | 2.72x |
| I | 1 | 1.25x | 1.45x |
| Q | 1 | 0.72x | 0.65x |
| P+I | 1 | 2.07x | 4.53x |
| P+Q | 1 | 1.62x | 2.87x |
| I+Q | 1 | 1.04x | 1.11x |
| P+I+Q | 1 | 1.96x | 5.00x |
| S | 8 | 1.55x | 1.22x |
| S+P | 8 | 3.81x | 3.99x |
| S+I | 8 | 2.47x | 2.16x |
| S+Q | 8 | 0.91x | 0.69x |
| S+P+I | 8 | 5.54x | 7.44x |
| S+P+Q | 8 | 3.78x | 4.84x |
| S+I+Q | 8 | 1.82x | 1.53x |
| S+P+I+Q | 8 | 5.76x | 10.10x |

The complete combined configuration reaches **5.76x total**
and **10.10x kernel** speedup. S alone is
1.55x total, while S+P+I is 5.54x.
Q alone, and S+Q without the other DP optimizations, are slower than the
global reference in the aggregate. Thus the benefit of Q depends strongly
on its context; it cannot be predicted from its standalone result.

### Snapshot sensitivity

The table keeps the **same global k=1 baseline** in every row. Columns
specify the P/I/Q configuration; k specifies Snapshot grouping.

| k | none | PI | PIQ, forced queue | PIQ-auto |
|--:|--:|--:|--:|--:|
| 1 | 1.00x | 2.07x | 1.96x | 2.05x |
| 2 | 1.30x | 3.25x | 3.20x | 3.33x |
| 4 | 1.45x | 4.54x | 4.59x | 4.74x |
| 8 | 1.55x | 5.54x | 5.76x | 5.88x |

Holding P/I/Q fixed at PIQ, increasing k from 1 to 8 provides another
**2.94x total** speedup across the three datasets.
This differs from the 1.55x standalone S effect:
optimizing DP shifts the balance toward host packing and sorting costs,
which grouping can then reduce.

For k=8, the actual elapsed-time results are:

| Dataset | Global baseline, seconds | All four, seconds | Total speedup | Kernel speedup | Auto, seconds |
|:--|--:|--:|--:|--:|--:|
| many-windows | 9.652 | 1.934 | 4.99x | 11.36x | 1.946 |
| few-windows | 4.292 | 0.638 | 6.73x | 9.98x | 0.592 |
| varied-reads | 14.744 | 2.597 | 5.68x | 9.07x | 2.607 |

### Leave one factor out

Each entry is the elapsed time **after removing that factor divided by
the full configuration's time**. A value above one means keeping it helped.
The S removal always goes back to k=1 with PIQ; other removals retain the
target k. The CSV also includes k=2 and sample ranges.

| Dataset | Target k | Keep S | Keep P | Keep I | Keep Q |
|:--|--:|--:|--:|--:|--:|
| many-windows | 4 | 1.874x | 3.106x | 1.387x | 1.128x |
| many-windows | 8 | 2.276x | 3.494x | 1.459x | 1.096x |
| few-windows | 4 | 3.095x | 2.497x | 1.404x | 0.912x |
| few-windows | 8 | 4.099x | 2.235x | 1.586x | 0.925x |
| varied-reads | 4 | 2.205x | 3.427x | 1.410x | 1.003x |
| varied-reads | 8 | 2.711x | 4.056x | 1.521x | 1.106x |

For many-windows at k=8, the full time is **1.934 seconds**.
Removing S gives 4.401 seconds, removing P 6.757 seconds,
removing I 2.821 seconds, and removing Q 2.120 seconds.
All four factors therefore have a positive conditional contribution in
the same workload. Varied-reads at k=8 provides a second such example.

Q's conditional median total-time effect is positive in 5 of the 12
dataset/k cases, including varied-reads at k=4 at only about 1.003x.
That case has overlapping sample ranges and is treated as effectively
flat. The three many-windows cases k=2,4,8 and varied-reads k=8 have
separated observed PI/PIQ sample ranges in the faster direction.
These descriptions do not constitute a significance test.

At few-windows, k=8, forcing Q increases total time from 0.590 to
0.638 seconds, about **8.1% longer**. S, P, and I still help, but a positive
combined speedup alone would conceal Q's negative marginal effect.

### Where Snapshot saves time

The following are individual phase medians for PIQ, in seconds. They need
not add up exactly to the median total.

| Dataset | k | Total | Kernel | Pack | Toposort |
|:--|--:|--:|--:|--:|--:|
| many-windows | 1 | 4.401 | 0.641 | 1.036 | 1.365 |
| many-windows | 8 | 1.934 | 0.529 | 0.140 | 0.215 |
| few-windows | 1 | 2.615 | 1.596 | 0.293 | 0.452 |
| few-windows | 8 | 0.638 | 0.324 | 0.038 | 0.061 |
| varied-reads | 1 | 7.040 | 1.430 | 1.725 | 2.479 |
| varied-reads | 8 | 2.597 | 1.035 | 0.226 | 0.336 |

In many-windows, changing k from 1 to 8 lowers the number of CPU snapshot
rounds from 30 to 4. Kernel time changes only from 0.641 to 0.529 seconds,
while pack falls from 1.036 to 0.140 and toposort from 1.365 to 0.215.
This supports an important part of the combined effect: Snapshot grouping
reduces host work and synchronization rounds after DP itself is faster.

In few-windows, grouping also exposes more independent alignments per
round: up to 400 at k=8 instead of 50 at k=1. Kernel time falls from
1.596 to 0.324 seconds in PIQ. Varied-reads combines changing task counts
with fewer rounds; it remains a host/GPU pipeline, not a fully GPU-resident
window loop.

### Snapshot accuracy and graph growth

Percentages below come from the same-k CPU references, which all GPU
variants match exactly. A delta is a change in **percentage points**, not a
relative percentage change.

| Dataset | k | Truth identity | Delta from k=1, pp | Windows identical to k=1 | Duplicate nodes |
|:--|--:|--:|--:|--:|--:|
| many-windows | 1 | 99.817% | 0.000 | 100.00% | 0.02% |
| many-windows | 2 | 99.815% | -0.002 | 93.40% | 0.73% |
| many-windows | 4 | 99.815% | -0.002 | 86.45% | 1.91% |
| many-windows | 8 | 99.811% | -0.006 | 76.45% | 3.94% |
| few-windows | 1 | 99.616% | 0.000 | 100.00% | 1.06% |
| few-windows | 2 | 99.628% | +0.012 | 86.00% | 1.73% |
| few-windows | 4 | 99.624% | +0.008 | 68.00% | 3.01% |
| few-windows | 8 | 99.588% | -0.028 | 62.00% | 5.25% |
| varied-reads | 1 | 99.729% | 0.000 | 100.00% | 0.24% |
| varied-reads | 2 | 99.726% | -0.003 | 87.80% | 0.97% |
| varied-reads | 4 | 99.723% | -0.006 | 77.80% | 2.23% |
| varied-reads | 8 | 99.701% | -0.028 | 61.10% | 4.49% |

At k=8, truth identity decreases by 0.006 pp in many-windows and by
0.028 pp in the other two datasets. The number of exactly unchanged
consensus sequences is a separate metric: e.g. only 62% of few-windows
consensuses equal k=1 even though the truth-identity difference is small.
Snapshot accuracy is not monotonic: few-windows at k=2 and k=4 slightly
improves truth identity over k=1. These results apply to the simulated
inputs and do not imply a universal accuracy guarantee.

P, I, and Q introduce **no additional output change at a fixed k** in this
validation matrix. Snapshot grouping is the factor that changes the graph
state used for alignment. Duplicate-node growth is another cost of that
grouping, rather than a score-format or scheduling error.

### Memory and GPU batching

DP allocation peaks are shown in **MiB**, excluding other GPU buffers.

| Dataset | k=1, none | k=8, none | k=8, PI | k=8, PIQ | Full / global-baseline bytes |
|:--|--:|--:|--:|--:|--:|
| many-windows | 6144.0 | 6144.0 | 6144.0 | 1112.8 | 0.18x |
| few-windows | 242.0 | 2033.0 | 1017.6 | 1088.7 | 4.50x |
| varied-reads | 2156.2 | 6144.0 | 6144.0 | 2520.9 | 1.17x |

At fixed k=8, PIQ reduces many-windows DP bytes by **81.89%** relative to
none and varied-reads DP bytes by **58.97%**. However, the global k=1
comparison is different: few-windows uses about **4.50 times** the baseline
DP space after grouping, despite using compact scores. Snapshot increases
concurrency and therefore can increase memory use; memory savings from I/Q
must not be confused with a guarantee that the entire four-factor stack
uses less memory than k=1.

GPU memory batches at fixed k=8 are:

| Dataset | none | PI | PIQ |
|:--|--:|--:|--:|
| many-windows | 17 | 10 | 4 |
| few-windows | 25 | 25 | 25 |
| varied-reads | 33 | 21 | 15 |

For many-windows, I lowers batches from 17 to 10, then Q's reusable worker
slots lower them to 4. These four GPU batches correspond to the four CPU
snapshot rounds. In few-windows, there is little DP-slot reuse within a
round: the task count is below the resident-worker capacity. Sizing every
slot for the largest task can even make Q's DP pool slightly larger than
the sum of static compact tables.

### Production scheduling policy

This is the existing Auto policy under the same experimental byte caps.

| Dataset, k=8 | PI, seconds | PIQ forced, seconds | PIQ-auto, seconds | Auto queued tasks |
|:--|--:|--:|--:|--:|
| many-windows | 2.120 | 1.934 | 1.946 | 60,000 |
| few-windows | 0.590 | 0.638 | 0.592 | 0 |
| varied-reads | 2.872 | 2.597 | 2.607 | 58,701 |

PIQ-auto at k=8 reaches **5.88x total** and
**9.55x kernel** global speedup across datasets.
Auto uses static scheduling for all few-windows cases, and for many k=1
and varied k=1,2. It queues all many-windows tasks at k=2,4,8 and a subset
of varied-reads tasks at k=4,8. Thus it is a deployment policy, not proof
that Q executed on every input.

The results support retaining P/I, choosing Snapshot k with its accuracy
tradeoff in view, and using Auto for Q rather than forcing it everywhere.
Auto is not a per-input timing oracle. Small differences between two runs
using the same static or queue kernel are not attributed to a new
optimization.

### Verification and limits

- All **324 timed FASTA outputs** match their CPU reference at the same k.
- All **252 checked configurations** pass graph/path checks, byte equality, and final node/duplicate-node statistics.
- I-enabled timed cases actually use int16 for all tasks in these datasets; every forced-Q case actually queues every task.
- An independent numerical audit confirms all 108 median/range summaries, 144 P/I/Q conditional effects, 81 Snapshot effects, 36 leave-one-out effects, all 16 factorial cells per dataset, accuracy deltas, and recorded hashes.
- The restored production build and both experimental builds pass 5/5 CUDA CTest tests; the CPU-only build passes 3/3.
- A clean Git snapshot rebuilds both experimental binaries with the default architecture targets (75, 80, 86, 89), passes 5/5 tests for each, and completes the full runner smoke test at k=1,8: 18 configurations and 54 timed runs. Those small-fixture timings are excluded from the published data.
- The timing sample count is three per configuration. Frequencies are not locked; ratios near one are treated cautiously.
- Hardware-profiler counters were not collected. Timing results establish the observed combination effects, not a unique cache/warp-level explanation for every interaction.
- These measurements are specific to this RTX 3060/WSL setup and the stated simulated datasets. The earlier A6000 timings use a separate setup and are not pooled into this study.

## Result files

- [measurements.csv](data/measurements.csv): every timed run, ordering position, phase times, DP bytes, task counts, and input/output/binary hashes.
- [summary.csv](data/summary.csv): 108 configurations with medians, ranges, global/within-k/Snapshot speedups, and accuracy.
- [primary16.csv](data/primary16.csv): the 48 dataset/configuration rows in the primary 2^4 study.
- [effects.csv](data/effects.csv): conditional P/I/Q effects at every k.
- [snapshot-effects.csv](data/snapshot-effects.csv): changing k from 1 while holding the P/I/Q setting fixed.
- [leave-one-out.csv](data/leave-one-out.csv): remove S, P, I, or Q from the combined configuration at k=2,4,8.
- [accuracy.csv](data/accuracy.csv): truth and k=1 comparisons for all 28 dataset/k validation cases.
- [validation.csv](data/validation.csv): all 252 checked dataset/k/variant combinations.
- [environment.txt](data/environment.txt): pinned source revision, patch and executable hashes, compiler/device information, and run settings.

## Reproduce on Linux or WSL

From the repository root, with a compatible CUDA toolkit and GPU:

```bash
bash results/ablation/run.sh /tmp/parapoa-four-factor-study 3
```

This creates temporary sources, two builds, generated inputs, CPU reference
caches, and results outside the repository. The default output is
`/tmp/parapoa-four-factor-study/results`; an optional third argument selects
another output directory. Existing measurements are not overwritten.

For a local GPU-specific build or existing generated inputs:

```bash
ABLATION_ARCHS=86 \
ABLATION_DATA_DIR=/absolute/path/to/generated-data \
bash results/ablation/run.sh /tmp/parapoa-four-factor-study-86 3 /tmp/my-ablation-results
```

`ABLATION_DP_MIB`, `ABLATION_STAGING_MIB`, and `ABLATION_BUILD_JOBS` control
the experimental builds. Reuse a working directory only with the same
source/patch/build configuration. `ABLATION_CASES` and `ABLATION_KS` can
restrict a smoke run; k levels must start with 1. Only `bench/` datasets
receive timed repetitions; fixed and quick datasets receive checked runs.
Smoke measurements on small fixtures are not included in the published
performance data. Production sources and existing README files are not
rewritten by the runner.
