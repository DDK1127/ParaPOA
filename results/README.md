# Results

**Final comparison of all variants on one machine: [final/README.md](final/README.md).** Accuracy with sequence-dependent errors: [badread/README.md](badread/README.md). Speed and accuracy on real nanopore reads: [real/README.md](real/README.md). Comparison with spoa: [spoa/README.md](spoa/README.md). Work queue on the RTX A6000: [load/README.md](load/README.md). Time per stage: [stages/README.md](stages/README.md).

Raw numbers: [bench.csv](bench.csv), produced by `python3 tools/bench.py --device 0`.

For the concise Traditional Chinese final report of the RTX 3090 experiments and the direct original-versus-final comparison, see [report_3090_zh.md](report_3090_zh.md). The six paired runs are in [bench_3090_final_ab_runs.csv](bench_3090_final_ab_runs.csv), with a [figure](bench_3090_final_ab.png).
For the RTX 3090 reproduction and `k` × window-count study, see [bench_3090_window_sweep.md](bench_3090_window_sweep.md).
For the follow-up parallel prefix-scan experiment and paired 3090 measurements, see [bench_3090_scan_experiment.md](bench_3090_scan_experiment.md).
For the subsequent CPU window-parallelism study, see [bench_3090_cpu_windows.md](bench_3090_cpu_windows.md).
For the follow-up study of CPU fusion scaling and window scheduling, see [bench_3090_cpu_scaling.md](bench_3090_cpu_scaling.md).
For the worker CPU-time check and initial graph parallelism experiment, see [bench_3090_cpu_init.md](bench_3090_cpu_init.md).
For the four-optimization RTX 3090 CPU-stage profile and 100–10,000 window scalability experiment, see [bench_3090_window_scaling_profile.md](bench_3090_window_scaling_profile.md).
For the controlled CPU packing/consensus regression analysis (affinity, OpenMP waiting, optimization toggles, NUMA, and matched substage profiling), see [bench_3090_cpu_regression.md](bench_3090_cpu_regression.md).
For the paired `PROFILE_STAGES=ON/OFF` overhead check at 2,000 windows, see [bench_3090_profile_overhead.md](bench_3090_profile_overhead.md).

For the GPU-resident POA architecture, correctness checks, paired Hybrid comparison, and transfer-volume measurements, see [bench_3090_gpu_resident.md](bench_3090_gpu_resident.md).
For the GPU-resident alignment-kernel bottleneck analysis with five paired runs and Nsight raw counters, see [gpu_alignment_bottleneck_zh.md](gpu_alignment_bottleneck_zh.md).
For the GPU-side CSR snapshot implementation, paired timing, Nsight comparison, and Traditional Chinese report, see [gpu_csr_snapshot_zh.md](gpu_csr_snapshot_zh.md).
For GPU-side CSR alignment block-size tuning (32–512 threads), five paired runs per setting, Nsight counters, and the Traditional Chinese analysis, see [gpu_block_tuning_zh.md](gpu_block_tuning_zh.md).
For the three CPU post-processing optimizations and their paired RTX 3090 benchmark, see [bench_3090_cpu_postprocess.md](bench_3090_cpu_postprocess.md).

Setup: lab server, Intel Xeon w5-3423 (CPU runs are single-threaded), one RTX A6000, CUDA 12.4. Times are the median of 3 runs and exclude file loading. "DP" is the alignment time: `align` for the CPU, the kernel time for the GPU. Identity is measured against the simulated truth.

The A6000 tables below describe the original GPU kernel with a serial left-move pass. Measurements of the current warp prefix scan on a different GPU are listed separately below.

Datasets (simulated with `tools/simulate.py`, 500 bp windows, about 10% read errors):

| dataset | windows | reads per window |
|:--|--:|--:|
| many-windows | 2000 | 30 |
| few-windows | 50 | 200 |
| varied-reads | 1000 | 5 to 120 |

| dataset | impl | k | total (s) | DP (s) | speedup vs CPU | DP speedup vs GPU k=1 | identity | same as k=1 | duplicate nodes |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| many-windows | cpu | 1 | 29.99 | 28.32 | 1.0x | - | 99.817% | - | 0.02% |
| many-windows | gpu | 1 | 7.17 | 2.40 | 4.2x | 1.0x | 99.817% | 100% | 0.02% |
| many-windows | gpu | 2 | 5.34 | 2.37 | 5.6x | 1.0x | 99.815% | 93% | 0.73% |
| many-windows | gpu | 4 | 4.94 | 2.32 | 6.1x | 1.0x | 99.815% | 86% | 1.91% |
| many-windows | gpu | 8 | 4.58 | 2.19 | 6.5x | 1.1x | 99.811% | 76% | 3.94% |
| few-windows | cpu | 1 | 10.81 | 10.49 | 1.0x | - | 99.616% | - | 1.06% |
| few-windows | gpu | 1 | 7.66 | 6.59 | 1.4x | 1.0x | 99.616% | 100% | 1.06% |
| few-windows | gpu | 2 | 3.92 | 3.32 | 2.8x | 2.0x | 99.628% | 86% | 1.73% |
| few-windows | gpu | 4 | 2.03 | 1.68 | 5.3x | 3.9x | 99.624% | 68% | 3.01% |
| few-windows | gpu | 8 | 1.14 | 0.90 | 9.5x | 7.3x | 99.588% | 62% | 5.25% |
| varied-reads | cpu | 1 | 49.44 | 47.54 | 1.0x | - | 99.729% | - | 0.24% |
| varied-reads | gpu | 1 | 11.42 | 4.10 | 4.3x | 1.0x | 99.729% | 100% | 0.24% |
| varied-reads | gpu | 2 | 8.01 | 3.91 | 6.2x | 1.0x | 99.726% | 88% | 0.97% |
| varied-reads | gpu | 4 | 6.31 | 3.77 | 7.8x | 1.1x | 99.723% | 78% | 2.23% |
| varied-reads | gpu | 8 | 5.59 | 3.76 | 8.8x | 1.1x | 99.701% | 61% | 4.49% |

GPU k=1 output is identical to the CPU output in every dataset.

## Observations

- With many windows, the GPU is already full from parallelism across windows, so k does not shorten the DP. The total time still drops with k because the CPU side does one topological sort per group of k reads instead of one per read.
- With few windows and many reads, k gives almost linear DP speedup: 2.0x for k = 2, 3.9x for k = 4, 7.3x for k = 8. This is the case snapshot-parallel POA is meant for.
- On varied-reads, k barely helps the DP (1.1x): the steps where only the few long windows are left are a small part of the total.
- Accuracy against the truth changes very little: at most 0.03 percentage points lower at k = 8. The consensus differs from k = 1 in up to 39% of the windows, but those differences are mostly not errors.
- Duplicate nodes grow roughly linearly with k (about 0.5 to 1 percentage point per extra read in a group).
- With few windows, GPU k=1 is only 1.4x faster than one CPU core: each block computes the left-move running maximum of every row with one thread, so a single alignment is slow. A parallel prefix scan would address this.
- With many windows, the CPU side (packing, fusion, topological sort) takes about half of the GPU run time.

## Warp prefix scan on RTX 3060/WSL

The first implementation attempt replaces the serial left-move pass with a
32-lane warp prefix scan. Each lane computes one column per tile, combines
scores with shuffle offsets 1, 2, 4, 8 and 16, and carries the last score into
the next tile. A warp synchronization makes the completed row visible before
its successors run. Scores remain 32-bit and CPU traceback tie-breaking is
unchanged. Each alignment now uses one warp rather than a 128-thread block.

Measured on 2026-12-06 with an NVIDIA GeForce RTX 3060, driver 610.88,
CUDA compiler 13.3.73, WSL and a Release build for architecture 86. The
unchanged original executable was preserved before rebuilding. Each binary
received one warm-up run; the table reports medians of five further runs,
alternating which binary runs first. Both versions use the same existing
input file and k. Every pair's output FASTA was compared byte for byte.
Times exclude input loading, as reported by the POA driver. Kernel time
includes the existing launch/synchronization timing overhead.

| dataset | windows × reads | k | serial total (s) | scan total (s) | total speedup | serial kernel (s) | scan kernel (s) | kernel speedup |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| few-windows | 50 × 200 | 1 | 7.115 | 2.904 | 2.45× | 5.972 | 1.849 | 3.23× |
| few-windows | 50 × 200 | 8 | 2.353 | 0.973 | 2.42× | 2.072 | 0.703 | 2.95× |
| many-windows, quick size | 200 × 30 | 1 | 0.965 | 0.559 | 1.73× | 0.612 | 0.218 | 2.81× |
| many-windows, quick size | 200 × 30 | 8 | 0.769 | 0.466 | 1.65× | 0.571 | 0.270 | 2.11× |

Raw measurements: [few k=1](prefix-scan-3060-few-k1.csv),
[few k=8](prefix-scan-3060-few-k8.csv),
[many quick k=1](prefix-scan-3060-many-quick-k1.csv),
[many quick k=8](prefix-scan-3060-many-quick-k8.csv).
These results demonstrate a speedup on this RTX 3060; they do not establish
the speedup on the A6000 or on other datasets.

Correctness checks include the existing unit, CPU/GPU golden and end-to-end
tests, plus `test_gpu_align`: 1,050 complete GPU alignment paths must match
CPU paths exactly. Its cases include branched graphs, ties, empty reads,
read lengths around warp boundaries up to 1,025 bases, and seven scoring
configurations including zero and positive gap scores.

To compare a preserved pre-change executable with the rebuilt program:

```bash
bash tools/bench_prefix.sh build-wsl-3060/bin/poa_gpu_serial \
  build-wsl-3060/bin/poa_gpu data/bench/few-windows.windows.txt 1 5 \
  results/prefix-scan-3060-few-k1.csv
```

The comparison script warms up both versions, alternates their order,
checks identical output and writes individual measurements to CSV. Preserve
the old binary before rebuilding; the local original binary and CUDA source
are kept in the build directory, outside the versioned source.

The serial executable is a local measurement artifact. To reproduce the
isolated Prefix Scan comparison after a fresh clone, rebuild both source
versions from Git instead of relying on that executable:

```bash
# Choose the CUDA compiler installed on your machine.
export CUDACXX=/usr/local/cuda/bin/nvcc
git worktree add --detach /tmp/parapoa-serial '5d0f76d^'
git worktree add --detach /tmp/parapoa-prefix 5d0f76d
cmake -S /tmp/parapoa-serial -B /tmp/parapoa-serial/build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/parapoa-serial/build -j 4
cmake -S /tmp/parapoa-prefix -B /tmp/parapoa-prefix/build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/parapoa-prefix/build -j 4
bash tools/prepare_bench.sh data
bash tools/bench_prefix.sh /tmp/parapoa-serial/build/bin/poa_gpu \
  /tmp/parapoa-prefix/build/bin/poa_gpu data/bench/few-windows.windows.txt 1 5 \
  build/prefix-local.csv
```

Use unused temporary paths for the worktrees. The current HEAD includes
both Prefix Scan and 16-bit storage; the separate prefix checkout above
keeps the Prefix Scan comparison at 32-bit scores.

### Full prefix-scan validation

Before starting the next optimization, all three full datasets were run
with CPU k=1 and GPU k=1,2,4,8, using three timing repetitions per
configuration. See [full prefix32 measurements](bench-3060-prefix32-full.csv).

| dataset | CPU k=1 total (s) | GPU k=1 | GPU k=2 | GPU k=4 | GPU k=8 |
|:--|--:|--:|--:|--:|--:|
| many-windows (2,000 × 30) | 22.301 | 5.164 | 3.835 | 3.138 | 2.625 |
| few-windows (50 × 200) | 7.279 | 2.819 | 1.515 | 1.083 | 0.935 |
| varied-reads (1,000 × 5–120) | 33.767 | 7.767 | 5.360 | 4.467 | 3.537 |

The [strict validation matrix](validation-3060-prefix32.csv) covers seven
datasets (two fixed, two quick, three full) at k=1,2,4,8: all 28 combinations
passed graph/path checks with `--check`, CPU/GPU FASTA equality and truth
evaluation. Both CUDA CTest (5/5) and CPU-only CTest (3/3) passed.
`tools/validate_gpu.sh` reproduces the matrix. `--reuse-cpu` can reuse its
CPU references for GPU-only changes after checking input hashes; regenerate
references whenever CPU alignment/fusion behavior changes. Set
`PARAPOA_DATA_DIR` if generated data is kept outside the checkout.

Generated build files, simulated inputs and local CPU reference caches are
kept in a system temporary directory during further work. Only sources,
tests, documentation and comparison CSVs are versioned.

## Packed 16-bit DP scores

The default `--score-bits auto` uses int16 storage when
`(|V| + read_length) * max(abs(match), abs(mismatch), abs(gap)) <= 32767`.
This conservative bound covers every DP path. Its calculation widens the
scoring parameters before taking absolute values. Unsafe tasks use the
existing int32 kernel; `--score-bits 32` selects that kernel explicitly.
DP arithmetic and traceback comparisons remain int32 in both modes.

The compact kernel reads/writes two adjacent scores in one aligned 32-bit
word. Each lane resolves a local pair, scans the pairs' right endpoints,
then resolves the left endpoints from the preceding lane. A tile covers
64 columns. Rows with an odd column count have one extra padding cell;
that padding is included in the byte budget and initialized. The inactive
precision's buffer is released before allocating the other precision, so
mixed batches share the same memory budget.

The first attempt, which used scalar int16 transfers, was slower. The
second attempt added paired transfers and improved time. Both trials use
one warm-up per mode followed by five paired repetitions with alternating
execution order and identical FASTA output:

| attempt | int32 total (s) | int16 total (s) | int32 kernel (s) | int16 kernel (s) | outcome |
|:--|--:|--:|--:|--:|:--|
| scalar int16 | 2.802 | 3.159 | 1.821 | 2.166 | slower; rejected |
| paired int16 | 2.729 | 2.400 | 1.798 | 1.473 | 1.14× total, 1.22× kernel |

Raw trials: [attempt 1](scores16-3060-attempt1-few-k1.csv),
[attempt 2](scores16-3060-attempt2-few-k1.csv).

Peak DP allocation for the same few-windows k=1 workload changed from
253,762,908 to 127,008,138 bytes, a 49.95% reduction including row padding.
For larger workloads the compact kernel can fit more tasks per batch, so
the peak allocation can stay near the byte budget while batch counts fall.
These measurements describe DP storage; graph, read, traceback and runtime
allocations also consume GPU memory.

The complete comparison uses the same RTX 3060/WSL Release setup, all three
full datasets and k=1,2,4,8. Each configuration receives one warm-up and
three further repetitions in each mode, with alternating execution order
and a byte-for-byte FASTA comparison after every pair.
Raw measurements are in [the full score-storage matrix](bench-3060-scores16-full.csv).

All 12 configurations improved total time and kernel time. Medians are
listed below; the [summary CSV](bench-3060-scores16-summary.csv) also records
kernel times, allocated DP capacity and batch counts.

| dataset | k | int32 total (s) | int16 total (s) | total speedup | kernel speedup |
|:--|--:|--:|--:|--:|--:|
| many-windows | 1 | 5.094 | 4.282 | 1.19× | 1.85× |
| many-windows | 2 | 3.849 | 3.205 | 1.20× | 1.63× |
| many-windows | 4 | 3.107 | 2.632 | 1.18× | 1.53× |
| many-windows | 8 | 2.605 | 1.904 | 1.37× | 1.91× |
| few-windows | 1 | 2.674 | 2.352 | 1.14× | 1.21× |
| few-windows | 2 | 1.493 | 1.292 | 1.16× | 1.26× |
| few-windows | 4 | 1.049 | 0.765 | 1.37× | 1.57× |
| few-windows | 8 | 0.878 | 0.583 | 1.51× | 1.81× |
| varied-reads | 1 | 7.690 | 6.553 | 1.17× | 1.61× |
| varied-reads | 2 | 5.361 | 4.239 | 1.26× | 1.80× |
| varied-reads | 4 | 4.459 | 3.189 | 1.40× | 1.90× |
| varied-reads | 8 | 3.607 | 2.876 | 1.25× | 1.56× |

The expanded GPU alignment test compares 2,437 complete CPU/GPU paths in
automatic and forced-int32 modes. Cases include scores above 32,767 and
below -32,768, mixed-precision batches, a small explicit byte budget, and
padded rows. CUDA CTest (5/5), CPU-only CTest (3/3) and the GPU smoke kernel
also passed. Timed results here are specific to this RTX 3060; A6000
measurements remain to be collected.

The [final strict matrix](validation-3060-scores16.csv) passed all 28
dataset/k combinations with `--check`. Its CPU/GPU equality, window counts
and truth identity values exactly match the prefix32 validation matrix.
CPU references were reused after input-hash checks; CPU alignment and
fusion behavior were unchanged.

## Clean-checkout verification

The optimization commits were checked out independently into fresh local
clones with no build directory, generated inputs or CPU reference cache.
Both the Prefix Scan snapshot and the combined 16-bit snapshot built with
CUDA and passed all five CTest tests. The CPU build passed all three tests.
The historical serial binary was also rebuilt from `5d0f76d^` and the
Prefix Scan comparison script completed on a fixed dataset.

This exposed two setup gaps, fixed separately from the optimization commits:
CMake now finds a standard `/usr/local/cuda/bin/nvcc` installation outside
PATH while honoring explicit compiler selections, and the full benchmark
and validator prepare missing inputs through `tools/prepare_bench.sh`.
The preparation helper was run on an empty data directory and rerun to
confirm that existing inputs are retained. The full score-benchmark wrapper
was smoke-tested with fixed fixtures under the three dataset names; those
smoke timings are not used as performance measurements.

The strict 28-case validation was rerun with freshly generated full/quick
datasets and newly computed CPU references. See
[clean-checkout validation](validation-3060-clean-checkout.csv). This check
does not depend on the earlier temporary build or cached references.

## GPU alignment work queue

The queue schedules ready sequence-to-graph alignments from the current
immutable snapshots. CPU fusion, topological sorting, consensus and read
order are preserved. Windows still advance in snapshot rounds; a fully
GPU-resident window loop remains separate work.

Queue blocks contain four independent warp workers (128 threads). Lane
zero claims a job with `atomicAdd`, and the warp processes it and finishes
traceback before taking another job. A device job list orders estimated
DP work (`graph nodes × read length`) largest first. Packed graph/read
buffers and returned alignments retain the caller's task order.

Each worker reuses one private DP slot sized for the largest table in its
batch. CUDA occupancy, the selected device's SM count, the DP byte budget
and an optional worker cap bound the pool. DP storage uses at most the
existing 60%-of-free-memory budget. Conservative input/output estimates
limit staging batches to a quarter of free memory and count shared graph
storage for every task. Both budgets can be reduced through the library
options. Mixed score formats are grouped and use the existing safe int16
selection/int32 fallback. Host output buffers grow without copying or
zeroing paths that the next device transfer overwrites.

`--scheduler static` uses the original one-warp block per task.
`--scheduler queue` forces persistent workers, including on small inputs.
The default `auto` requires at least two waves of the larger score-kernel
occupancy ceiling and a pool estimate no larger than the tasks' combined
DP tables. Small sets and outlier-heavy sets can therefore keep the static
grid. `--queue-workers N` caps warp workers rather than thread blocks.
The reported maximum worker count is the configured pool size, not a
measurement of active occupancy.

### Measurements

RTX 3060/WSL, CUDA 13.3.73, Release, architecture 86. Static and Auto use
the same binary, scoring and input. Each receives one warm-up followed by
three paired repetitions with alternating execution order and byte-identical
FASTA checks after every pair. All 12 standard dataset/k configurations are
included in [raw measurements](bench-3060-queue-full.csv) and the
[summary](bench-3060-queue-summary.csv).

| dataset | k | static total (s) | Auto total (s) | total speedup | kernel speedup | queued tasks |
|:--|--:|--:|--:|--:|--:|--:|
| many-windows | 1 | 4.328 | 4.299 | 1.01× | 1.00× | 0 |
| many-windows | 2 | 3.199 | 2.957 | 1.08× | 1.61× | 60,000 |
| many-windows | 4 | 2.630 | 2.305 | 1.14× | 1.71× | 60,000 |
| many-windows | 8 | 1.848 | 1.859 | 0.99× | 1.39× | 60,000 |
| few-windows | 1 | 2.486 | 2.342 | 1.06× | 1.04× | 0 |
| few-windows | 2 | 1.389 | 1.387 | 1.00× | 0.99× | 0 |
| few-windows | 4 | 0.817 | 0.828 | 0.99× | 1.00× | 0 |
| few-windows | 8 | 0.616 | 0.616 | 1.00× | 0.99× | 0 |
| varied-reads | 1 | 6.611 | 6.763 | 0.98× | 0.98× | 0 |
| varied-reads | 2 | 4.231 | 4.257 | 0.99× | 1.00× | 0 |
| varied-reads | 4 | 3.148 | 3.106 | 1.01× | 1.11× | 44,653 |
| varied-reads | 8 | 2.817 | 2.637 | 1.07× | 1.24× | 58,701 |

Rows with zero queued tasks execute the same static kernel; their timing
differences are not attributed to the work queue. Benefits depend on the
workload. Many-windows k=2/k=4 and varied-reads k=8 improve total time, while
many-windows k=8 has a faster kernel and nearly unchanged total time.
Host preparation, transfers and fusion still contribute to the total.

Peak DP allocation drops from 7,070,063,920 to 1,166,817,792 bytes (83.50%)
for many-windows k=8; batches fall from 10 to 4. Many-windows k=4 drops from
7,070,338,248 to 1,587,999,168 bytes (77.54%), with 11 to 8 batches. These are
DP allocations; other GPU buffers also use memory. The A6000 requires its
own measurements.

### Tuning and validation

Four earlier five-repeat many-windows k=8 comparisons are retained:
[one-warp prototype](queue-3060-attempt1-many-k8.csv),
[device job order](queue-3060-attempt2-many-k8.csv),
[four-warp blocks](queue-3060-attempt3-many-k8.csv), and
[host output/pool guard](queue-3060-attempt4-many-k8.csv).
The [earlier full matrix](bench-3060-queue-attempt4-full.csv) precedes the
final, more conservative two-wave Auto policy. Final results above include
all configurations, including regressions and static fallbacks.

Tests cover single and partial-block worker caps (1 and 3), repeated calls,
task reordering, mixed int16/int32 jobs, DP slot reuse, staging-limited
batches, rejected undersized budgets, empty input and outlier fallback.
The automatic-mode test sizes its task set from runtime occupancy so it
adapts to different GPUs.

To reproduce after building:

```bash
bash tools/bench_queue_all.sh build/bin/poa_gpu data 3 build/queue-local.csv
PARAPOA_GPU_SCHEDULER=queue bash tools/validate_gpu.sh build build/cpu-reference build/queue-validation.csv
PARAPOA_GPU_SCHEDULER=auto bash tools/validate_gpu.sh build build/cpu-reference build/auto-validation.csv --reuse-cpu
```

Missing simulated inputs are generated automatically. Forced queue
validation exercises the persistent kernel even on fixed/small datasets
where Auto selects the static grid.

Final validation passed CUDA CTest (5/5), CPU-only CTest (3/3), and 8,745
complete CPU/GPU alignment-path comparisons on this RTX 3060. The path
test count adapts to the GPU's occupancy ceiling. The forced queue and
Auto each passed all 28 fixed/quick/full dataset/k combinations with
graph/path checks, CPU/GPU FASTA equality and truth evaluation:
[forced queue](validation-3060-queue-forced.csv),
[Auto](validation-3060-queue-auto.csv).
Both validation matrices exactly match the pre-queue identity/window
results. A CLI smoke check also combined forced queue, three workers,
forced int32 and `--check`, matching CPU output.

To rerun after a fresh clone and build (missing inputs are generated
automatically from the committed simulator and seeds):

```bash
bash tools/bench_scores_all.sh build/bin/poa_gpu data 3 build/scores-local.csv
bash tools/validate_gpu.sh build build/cpu-reference build/validation-local.csv
```

`tools/bench_scores.sh` also accepts a single dataset/k combination. All
benchmark scripts accept an external executable or data directory, and
strict validation accepts generated data through `PARAPOA_DATA_DIR`.
