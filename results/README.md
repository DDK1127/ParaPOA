# Results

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
