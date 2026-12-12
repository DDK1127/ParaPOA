# RTX 3090: testing the serial DP-row scan bottleneck

This experiment follows the [window-count study](bench_3090_window_sweep.md). Its question is whether the one-thread left-move scan inside each GPU DP row causes the high barrier stalls observed even at 500–2,000 independent windows. All runs used the local `brandon/dev` branch, a Release build for CUDA architecture 86, GPU 0 (RTX 3090), and the same 30-read, 500 bp, seed-21 inputs as the preceding study.

## Controlled change and validation

The default build retains the original `AlignKernel`. The experimental build sets `PARAPOA_PARALLEL_SCAN=ON`, changing only the left-move phase in [gpu_align.cu](../src/gpu/gpu_align.cu). For predecessor-only row values `raw[j]`, the original recurrence is

`H[j] = max(raw[j], H[j-1] + gap)`.

The scan build uses the equivalent expression

`H[j] = j*gap + max_{0≤i≤j}(raw[i] - i*gap)`.

CUDA CUB's 128-thread `BlockScan` computes the inclusive prefix maximum for each tile; a carry connects consecutive tiles. The rest of the DP, traceback, batching, graph fusion, and CPU stages are identical. This is a small A/B algorithm experiment, not a general replacement of all proposed optimizations.

Both builds passed all four CTest cases. In the paired benchmark below, all **20 baseline/scan pairs** produced byte-identical consensus FASTA files. This checks the final output on these inputs; it does not formally prove equivalence for every possible graph and score.

Build commands, from the repository root in the `parapoa` conda environment:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPARAPOA_CUDA_ARCHS=86 \
  -DPARAPOA_PARALLEL_SCAN=OFF
cmake --build build -j 8

cmake -S . -B build_scan -DCMAKE_BUILD_TYPE=Release -DPARAPOA_CUDA_ARCHS=86 \
  -DPARAPOA_PARALLEL_SCAN=ON
cmake --build build_scan -j 8

CUDA_VISIBLE_DEVICES=0 python3 tools/bench_scan_experiment.py \
  --windows 500,2000 --ks 1,8 --repeats 5
```

The local build additionally selected the conda CUDA 12.2 compiler and its GCC 12 host compiler via `CMAKE_CUDA_COMPILER`, `CMAKE_CUDA_HOST_COMPILER`, and `CMAKE_CXX_COMPILER`. The existing [environment setup](../README.md) gives the general CUDA requirements.

## Paired, unprofiled timing

Each executable was warmed once per configuration. Five pairs then alternated baseline-first and scan-first order. The table shows the median of each version's measured time and the **median of the five within-pair speedups**. The program's `kernel` timer includes launch and synchronization overhead; the Nsight Systems section measures GPU execution directly. Raw timing and SHA-256 checks are in [all 40 runs](bench_3090_scan_ab_runs.csv); [summary CSV](bench_3090_scan_ab.csv) has stage medians and paired speedups.

| Windows | k | Program `kernel`, baseline → scan | Paired kernel speedup | Total, baseline → scan | Paired total speedup | GPU batches, both |
|--:|--:|:--|--:|:--|--:|--:|
| 500 | 1 | 0.616 → 0.112 s | 5.50× | 2.588 → 2.065 s | 1.25× | 30 |
| 500 | 8 | 0.370 → 0.067 s | 5.52× | 1.156 → 0.819 s | 1.38× | 4 |
| 2,000 | 1 | 1.859 → 0.325 s | 5.70× | 10.050 → 8.679 s | 1.18× | 30 |
| 2,000 | 8 | 1.486 → 0.275 s | 5.42× | 4.461 → 3.191 s | 1.39× | 9 |

The 2,000-window `k=8` case still uses nine GPU batches in both versions, so the kernel improvement is not a batching artifact. The results are consistent across the five pairs; absolute total times can differ from the earlier study because the shared machine and measurement session differ. Compare paired runs within this session.

## Nsight Systems: actual GPU execution

One additional profiled run per version at `k=8` was traced with Nsight Systems 2023.2.3. These are **not part of the five unprofiled pairs**. [Trace summary CSV](nsys_3090_scan_ab.csv) includes all kernel grid sizes, gaps, and raw `.nsys-rep` paths. The raw reports are retained locally in the ignored `data/profiles/` directory.

| Windows | GPU launches, both | GPU kernel sum, baseline → scan | GPU kernel speedup |
|--:|--:|:--|--:|
| 500 | 4 | 0.387 → 0.069 s | 5.59× |
| 2,000 | 9 | 1.505 → 0.276 s | 5.45× |

The launch counts and block counts match between versions. Actual GPU execution time falls by about the same factor as the program `kernel` stage, so this improvement happens inside the GPU kernel.

## Nsight Compute: what changed inside the kernel

Nsight Compute 2023.2.2 profiled one corresponding `k=8` launch per version: launch 2 with 4,000 blocks at 500 windows, and launch 5 with 7,500 blocks at 2,000 windows. These runs use kernel replay, so their program total times cannot be compared with the unprofiled benchmark. [Counter CSV](ncu_3090_scan_ab.csv) includes raw `.ncu-rep` paths.

| Windows | Variant | Achieved occupancy | Cycles with no eligible warp | Barrier / issued-instruction interval | Active threads / warp | DRAM throughput |
|--:|:--|--:|--:|--:|--:|--:|
| 500 | baseline | 79.04% | 79.22% | 31.46 / 45.80 (68.7%) | 9.99 / 32 | 7.82% |
| 500 | scan | 71.01% | 38.21% | 2.41 / 13.96 (17.3%) | 30.40 / 32 | 37.03% |
| 2,000 | baseline | 80.26% | 79.17% | 31.60 / 46.28 (68.3%) | 10.33 / 32 | 8.59% |
| 2,000 | scan | 74.06% | 37.31% | 2.42 / 14.27 (17.0%) | 30.59 / 32 | 39.52% |

The change lowers occupancy slightly because the CUB variant uses 48 rather than 46 registers per thread, yet it makes far more warps eligible to issue instructions. Barrier stalls drop sharply and more threads participate in executed instructions. This is causal evidence that the **serial left-move scan and its waiting barrier** were the main recoverable GPU bottleneck in the original kernel. The percentages in the barrier column describe warp issue intervals, not wall-time fractions or theoretical speedups. Higher DRAM throughput in the scan variant means the GPU can now process DP data faster; it does not by itself prove that external DRAM bandwidth is the new limit.

## Implication for the final report

The study now has a concrete chain: (1) `k` helps less once many windows already fill the GPU; (2) high occupancy still leaves roughly 79% of scheduler cycles with no eligible warp; (3) source-level profiling locates the wait after the one-thread left-move scan; (4) replacing just that scan gives a reproducible 5.4–5.7× kernel-stage gain while preserving the tested outputs. End-to-end improvement is smaller because CPU stages remain. At 2,000 windows, `k=8`, the scan run's median fusion stage is 1.541 s versus only 0.275 s in the kernel stage; fusion is now the largest measured stage. This is a natural stopping point for a focused two-day parallel-programming report.
