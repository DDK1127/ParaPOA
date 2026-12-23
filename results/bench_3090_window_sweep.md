# RTX 3090: k and window count baseline

Run on local branch `brandon/dev`, commit `d05032de3e5dd19aeb442b1e05ff1233755f2c33`. This is a baseline for studying why increasing the snapshot group size `k` helps less when there are many independent windows.

## Setup and method

- GPU: one GeForce RTX 3090 (GPU 0, 24 GiB), driver 535.183.01; CUDA Toolkit 12.2.2; Release build for CUDA architecture 86.
- Host: two Intel Xeon E5-2620 v4 CPUs, Ubuntu 24.04.2; CPU stages in `poa_gpu` run sequentially.
- Synthetic data from `tools/simulate.py`: 100, 200, 300, 500, or 2,000 windows; 30 reads per window; 500 bp target length; seed 21; default error rates. The 2,000-window input is the same generated `many-windows` input used in the reproduction benchmark. Input SHA-256 hashes are in the CSV files.
- One warm-up run per window count, then three measured runs per `(windows, k)`. The order of `k=1,2,4,8` rotates between repetitions. The table gives the median of each metric. Input loading and output writing are excluded from `total` by the program timer. Stage medians are taken separately, so they need not sum exactly to the median `total`.
- Command, from the repository root after building:

```sh
CUDA_VISIBLE_DEVICES=0 conda run -n parapoa --no-capture-output -- \
  python3 tools/bench_window_sweep.py --device 0 \
  --windows 100,500,2000 --ks 1,2,4,8 --repeats 3

CUDA_VISIBLE_DEVICES=0 conda run -n parapoa --no-capture-output -- \
  python3 tools/bench_window_sweep.py --device 0 \
  --windows 200,300 --ks 1,2,4,8 --repeats 3 \
  --out results/bench_3090_transition.csv
```

## Reproduction of existing many-windows result

First, the repository's existing `tools/bench.py` was run on the 2,000-window dataset, including the CPU baseline. GPU `k=1` output was byte-identical to CPU `k=1`. All identity and duplicate-node percentages matched the published A6000 table in [README.md](README.md). Timing differs because the GPU, CPU, CUDA version, and system load differ.

| Implementation | k | Total (s) | Alignment / kernel (s) | Identity |
|:--|--:|--:|--:|--:|
| CPU | 1 | 47.425 | 44.162 | 99.817% |
| RTX 3090 | 1 | 10.978 | 1.875 | 99.817% |
| RTX 3090 | 2 | 8.019 | 1.590 | 99.815% |
| RTX 3090 | 4 | 6.041 | 1.568 | 99.815% |
| RTX 3090 | 8 | 5.155 | 1.491 | 99.811% |

Source: [bench_3090_many.csv](bench_3090_many.csv). The CPU `align` time and GPU `kernel` time cover different code paths; compare their total times for end-to-end speedup.

## Window sweep

| Windows | k | Total (s) | Kernel (s) | Pack (s) | Fuse (s) | Toposort (s) | GPU batches |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 100 | 1 | 0.901 | 0.517 | 0.099 | 0.111 | 0.130 | 30 |
| 100 | 2 | 0.520 | 0.252 | 0.047 | 0.102 | 0.071 | 15 |
| 100 | 4 | 0.335 | 0.141 | 0.025 | 0.086 | 0.036 | 8 |
| 100 | 8 | 0.250 | 0.080 | 0.012 | 0.084 | 0.020 | 4 |
| 500 | 1 | 2.590 | 0.566 | 0.545 | 0.526 | 0.769 | 30 |
| 500 | 2 | 1.826 | 0.568 | 0.264 | 0.455 | 0.364 | 15 |
| 500 | 4 | 1.389 | 0.438 | 0.146 | 0.428 | 0.205 | 8 |
| 500 | 8 | 1.212 | 0.370 | 0.078 | 0.424 | 0.125 | 4 |
| 2,000 | 1 | 10.420 | 1.865 | 2.339 | 2.249 | 3.309 | 30 |
| 2,000 | 2 | 7.041 | 1.555 | 1.178 | 1.918 | 1.552 | 15 |
| 2,000 | 4 | 6.177 | 1.555 | 0.706 | 1.865 | 0.934 | 11 |
| 2,000 | 8 | 4.562 | 1.521 | 0.275 | 1.670 | 0.480 | 9 |

Sources: [summary CSV](bench_3090_window_sweep.csv) and [all 36 measured runs](bench_3090_window_sweep_runs.csv). Identity remains 99.798–99.817% for 100 windows, 99.806–99.814% for 500, and 99.811–99.817% for 2,000; the summary CSV gives each configuration's exact value.

Additional 200- and 300-window results: [summary CSV](bench_3090_transition.csv) and [all 24 measured runs](bench_3090_transition_runs.csv).

## Interpretation

The benchmark program prints a `kernel` stage time measured on the **CPU**, from just before each kernel launch until `cudaDeviceSynchronize()` returns. It sums this time across all batches. The table and figure below divide the three-run median time for `k=1` by the median for `k=8`, **without Nsight running**. This is separate from the actual GPU execution duration measured in the Nsight section.

| Windows | k=1→8 total speedup | k=1→8 program `kernel` stage speedup |
|--:|--:|--:|
| 100 | 3.60× | 6.46× |
| 200 | 2.68× | 3.24× |
| 300 | 2.32× | 2.22× |
| 500 | 2.14× | 1.53× |
| 2,000 | 2.28× | 1.23× |

![Total and kernel speedup versus window count](bench_3090_speedup.png)

Figure: speedups calculated from three-run median program times for each `k`, relative to `k=1` at the same window count. **No Nsight profiling was active** for these runs. A vector version is available as [PDF](bench_3090_speedup.pdf); regenerate both with `conda run -n parapoa python3 tools/plot_window_sweep.py`.

### Why the 500-window `k=2` kernel point is near 1×

In the original three-run benchmark, the 500-window kernel-stage medians were 0.566 s (`k=1`) and 0.568 s (`k=2`), giving 0.996×. The 0.002 s difference is too small to conclude that `k=2` is slower. A follow-up with ten interleaved runs per configuration measured 0.6105 s (`k=1`) and 0.5835 s (`k=2`), or 1.05×. All ten paired repetitions had `k=2` slightly faster, but the absolute times changed between sessions on this shared server. The result supports **near-flat GPU alignment time** at 500 windows, not a meaningful slowdown or a 2× gain. In the follow-up, total time improved from 3.1185 to 2.137 s (1.46×) because CPU packing and topological sorting still became cheaper. The figure retains the original consistent three-run sweep; the follow-up data are in [summary CSV](bench_3090_w500_k1_k2_verify.csv) and [all 20 runs](bench_3090_w500_k1_k2_verify_runs.csv).

The kernel benefit decreases progressively from 100 to 500 windows; the measured points do not identify an abrupt saturation threshold. At 2,000 windows, that timer is nearly flat from `k=2` onward, while total time still falls because packing and topological sorting become cheaper. For 2,000 windows at `k=1`, topological sort (3.309 s), packing (2.339 s), and fusion (2.249 s) together exceed the kernel timer (1.865 s). At `k=8`, fusion (1.670 s) and the kernel timer (1.521 s) are the largest measured stages. `k=4` and `k=8` require 11 and 9 GPU batches rather than only 8 and 4 algorithmic steps, respectively, because the GPU aligner splits work by its memory budget.

In the initial three-run sweep, total speedup at 2,000 windows (2.28×) was slightly larger than at 500 windows (2.14×), but paired-run speedups overlapped: 2.04–2.45× and 1.95–2.20×, respectively. The ten-run check below tests this apparent ordering. The GPU kernel-stage trend is less ambiguous.

### Ten-run check of the key points

The initial three runs also showed a high total-time value at 300 windows and appreciable CPU-stage variation at 2,000 windows. To test whether these affected the main interpretation, 300, 500, and 2,000 windows were each measured ten more times with `k=1/8` interleaved. These are a **separate session** and are not mixed into the original three-run figure.

| Windows | Total k=1→8 (s) | Total speedup | Program `kernel` k=1→8 (s) | Kernel-stage speedup |
|--:|:--|--:|:--|--:|
| 300 | 1.858 → 0.761 | 2.44× | 0.5485 → 0.2440 | 2.25× |
| 500 | 2.946 → 1.2425 | 2.37× | 0.6000 → 0.3925 | 1.53× |
| 2,000 | 11.9945 → 5.1650 | 2.32× | 1.8755 → 1.4860 | 1.26× |

Sources: [ten-run summary](bench_3090_keypoints_verify.csv) and [all 60 measured runs](bench_3090_keypoints_verify_runs.csv). The kernel-stage speedup still declines with window count. The slight 500-vs-2,000 ordering of **total** speedup reverses relative to the original sweep (2.37× vs 2.32× here), so the report should make no claim about that small difference. Paired total-time speedup ranges overlap substantially: 1.88–2.83× at 500 windows and 2.01–2.63× at 2,000 windows. Absolute run times shifted between sessions on the shared server; compare trends within each session. Small differences between adjacent `k` values in the three-run figure remain exploratory.

### Nsight Systems check

Six representative runs were traced with Nsight Systems 2023.2.3 (`--trace=cuda --sample=none --cpuctxsw=none`). This is **one profiled run per configuration**, separate from the three-run benchmark above. Raw `.nsys-rep` files are retained locally under the ignored `data/profiles/` directory; [profile summary CSV](nsys_3090_window_transition.csv) records the measurements.

Example profile command, with the Nsight Systems executable from the `parapoa` environment (the other cases change `w100` and `k1`):

```sh
CUDA_VISIBLE_DEVICES=0 conda run -n parapoa --no-capture-output -- \
  /mnt/es/mammoth/brandon/miniforge3/envs/parapoa/nsight-compute/2023.2.2/host/target-linux-x64/nsys \
  profile --trace=cuda --sample=none --cpuctxsw=none \
  -o /tmp/parapoa_w100_k1 ./build/bin/poa_gpu -d 0 -k 1 \
  -o /tmp/parapoa_w100_k1.fa data/window_sweep/w100_r30_s21.windows.txt
```

| Windows | k | Kernel launches | Blocks per launch | GPU kernel sum (s) | Gaps between kernels (s) |
|--:|--:|--:|--:|--:|--:|
| 100 | 1 | 30 | 100 | 0.527 | 0.347 |
| 100 | 8 | 4 | 800 | 0.091 | 0.106 |
| 500 | 1 | 30 | 500 | 0.616 | 1.888 |
| 500 | 8 | 4 | 4,000 | 0.385 | 0.611 |
| 2,000 | 1 | 30 | 2,000 | 1.886 | 7.696 |
| 2,000 | 8 | 9 | 968–15,027 | 1.479 | 2.949 |

The two measurements should be compared as **separate experiments**:

| Windows | Benchmark program `kernel` stage, k=1→8 (s) | Benchmark speedup | Nsight GPU kernel execution, k=1→8 (s) | Nsight speedup |
|--:|:--|--:|:--|--:|
| 100 | 0.517 → 0.080 | 6.46× | 0.527 → 0.091 | 5.81× |
| 500 | 0.566 → 0.370 | 1.53× | 0.616 → 0.385 | 1.60× |
| 2,000 | 1.865 → 1.521 | 1.23× | 1.886 → 1.479 | 1.27× |

The Nsight runs were profiled separately and only once per configuration, while the benchmark used three unprofiled runs. Profiling overhead and run-to-run variation can change individual times; these data do not isolate their separate contributions. The matching **trend** corroborates that CUDA launch/API overhead is not the main reason the kernel-stage speedup shrinks. The aligner launches one block per read task. At 100 windows, `k=1→8` raises blocks per launch from 100 to 800; at 500 windows, from 500 to 4,000. The smaller benefit at 500 windows is consistent with more existing cross-window GPU parallelism. Gaps between kernel executions include CPU work, allocations, and transfers, so they are not a direct measure of CPU compute time. Their growth at 500 and 2,000 windows is consistent with the measured packing, fusion, and topological-sort times.

The 2,000-window `k=8` result was already present in the unprofiled benchmark above; its **selected-kernel NCU profile** was missing. The memory-budget batching makes its launches unequal, which complicates selecting a comparable launch but does not justify leaving the configuration out. In this Nsight Systems run, the four algorithmic steps have 16,000, 16,000, 16,000, and 12,000 read tasks. They split into 2, 2, 3, and 2 GPU batches, respectively: block counts of `15,027; 973; 9,563; 6,437; 7,517; 7,515; 968; 6,390; 5,610`. The selected NCU launch below is one of the substantial batches, not the tiny 968-block batch. Batch boundaries can move slightly with available GPU memory.

Doubling `k` does not halve the number of read alignments: both `k=1` and `k=8` align all 60,000 reads once. The program reports 26.8 billion DP cells at `k=1` and 25.4 billion at `k=8` in these traced runs, only about a 5% reduction in this work measure. Larger `k` exposes more read tasks **at the same time**. Once the 2,000 independent windows already supply enough tasks, that change need not yield another 2× GPU speedup.

### Nsight Compute check of GPU occupancy

Nsight Compute (`ncu` 2023.2.2, `--set basic`) profiled **one selected `AlignKernel` launch per configuration**. For `k=1`, the 15th launch was selected; for `k=8`, the second launch was selected at 100 and 500 windows, and the fifth at 2,000 windows. Basic profiles used nine replay passes; the 2,000-window `k=8` profile additionally collected scheduler and warp-state sections and used 14 passes. The detailed 500-window `k=8` source-counter profile used 18 passes. A profiled run's program total time is therefore unsuitable for comparison with the unprofiled benchmark. Full `.ncu-rep` reports are retained locally under the ignored `data/profiles/` directory; [selected-kernel metrics CSV](ncu_3090_selected_kernels.csv) contains the values below and the report paths.

| Windows | k | Blocks in selected launch | Waves per SM | Achieved occupancy | Selected launch duration (ms) | DRAM throughput |
|--:|--:|--:|--:|--:|--:|--:|
| 100 | 1 | 100 | 0.12 | 9.95% | 23.30 | 0.88% |
| 100 | 8 | 800 | 0.98 | 76.61% | 25.39 | 7.26% |
| 500 | 1 | 500 | 0.61 | 47.20% | 24.67 | 4.42% |
| 500 | 8 | 4,000 | 4.88 | 79.41% | 117.53 | 7.86% |
| 2,000 | 1 | 2,000 | 2.44 | 71.92% | 76.97 | 7.09% |
| 2,000 | 8 | 7,500 | 9.15 | 80.26% | 283.17 | 8.59% |

The theoretical occupancy is 83.33% in all six selected launches, limited by registers (46 per thread). Achieved occupancy here is the fraction of possible active warps during **that kernel**, not whole-program GPU utilization. Increasing windows at `k=1` raises it from about 10% to 47% to 72%, supporting the cross-window parallelism hypothesis. At 100 windows, `k=8` raises occupancy substantially while the selected launch duration stays near that of `k=1`; at 500 windows, `k=8` also raises occupancy but its selected launch is much longer because it contains more work. This explains qualitatively why fewer launches give a much larger aggregate kernel speedup at 100 than at 500 windows. These selected launches differ in graph state and workload, so their durations should not be used to calculate the whole-run speedup. Low measured DRAM throughput suggests external DRAM bandwidth is unlikely to be the primary limit in these selected launches; scheduler and warp-state counters test the remaining bottleneck below.

Example command for the 100-window `k=1` sample (the profiling permission on this server requires `sudo`):

```sh
sudo -n env CUDA_VISIBLE_DEVICES=0 \
  LD_LIBRARY_PATH=/mnt/es/mammoth/brandon/miniforge3/envs/parapoa/lib \
  /mnt/es/mammoth/brandon/miniforge3/envs/parapoa/nsight-compute/2023.2.2/ncu \
  --set basic --launch-skip 14 --launch-count 1 \
  -o /tmp/parapoa_ncu_w100_k1_mid \
  ./build/bin/poa_gpu -d 0 -k 1 -o /tmp/parapoa_ncu_w100_k1_mid.fa \
  data/window_sweep/w100_r30_s21.windows.txt
```

### Deeper GPU bottleneck: many resident warps, few ready warps

The occupancy result only describes how many warps reside on the GPU. To find out whether those warps can make progress, three selected launches were additionally profiled with NCU `SchedulerStats` and `WarpStateStats`; the 500-window `k=8` profile also collected `SourceCounters`. These are **single profiled launches**, not whole-program averages. The [warp-stall CSV](ncu_3090_warp_stalls.csv) retains their full numeric summaries and report paths.

| Windows | k | Selected blocks | Achieved occupancy | Scheduler cycles with no eligible warp | Barrier cycles / issued instruction | Long-scoreboard cycles / issued instruction | Active threads / warp | DRAM throughput |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 500 | 8 | 4,000 | 79.04% | 79.22% | 31.46 / 45.80 (68.7%) | 10.50 / 45.80 (22.9%) | 9.99 / 32 | 7.82% |
| 2,000 | 1 | 2,000 | 71.85% | 80.83% | 30.54 / 44.78 (68.2%) | 10.44 / 44.78 (23.3%) | 10.25 / 32 | 7.07% |
| 2,000 | 8 | 7,500 | 80.26% | 79.17% | 31.60 / 46.28 (68.3%) | 10.85 / 46.28 (23.4%) | 10.33 / 32 | 8.59% |

The counters expose the distinction that occupancy alone misses: the selected 2,000-window `k=8` kernel has 9.64 active warps per scheduler on average, but only **0.23 eligible warps**; the scheduler has no eligible warp on 79.17% of cycles. These resident warps are predominantly waiting at block barriers. The barrier ratio is a fraction of **warp cycles between issued instructions**, not a claim that 68% of kernel wall time can be removed. Long-scoreboard stalls are the next largest category and may reflect dependency on global-memory loads, including predecessor DP rows; the current counters do not isolate their exact producer. External DRAM throughput is below 9%, while L1/TEX throughput is around 50–54%, so an external-DRAM bandwidth ceiling is not supported by these samples.

The source points to a specific mechanism. [The baseline kernel](../src/gpu/gpu_align.cu) computes predecessor scores across 128 threads, synchronizes, then **thread 0 alone** performs the running maximum over every read column (`j=1..cols-1`), followed by another block-wide synchronization, **for each graph row**. In the 500-window `k=8` source-counter profile, 2,502,278 of 2,523,426 barrier-stall samples (99.2%) were attributed to the instruction immediately following the `BAR.SYNC` generated for the **second** synchronization. In the pre-experiment source used for that profile, it was line 94; the first synchronization was line 86 and accounted for 21,148 samples (0.8%). The compiler associates the post-barrier instruction with the outer-loop line 69, so a source view that reports line 69 alone is misleading; the SASS addresses place it directly after the second barrier. [The source-sample CSV](ncu_3090_w500_k8_barrier_source.csv) records the original source attribution and instruction addresses. The later conditional scan variant shifted current source line numbers. These samples pinpoint the wait for thread 0's serial left-move scan, rather than only insufficient blocks from too few windows. Average active threads per executing warp of about 10/32 are consistent with this phase and the serial traceback; this metric alone cannot separate the two.

Reproduce the detailed 2,000-window `k=8` profile (this server requires `sudo` for GPU performance counters):

```sh
sudo -n env CUDA_VISIBLE_DEVICES=0 \
  LD_LIBRARY_PATH=/mnt/es/mammoth/brandon/miniforge3/envs/parapoa/lib \
  /mnt/es/mammoth/brandon/miniforge3/envs/parapoa/nsight-compute/2023.2.2/ncu \
  --set basic --section SchedulerStats --section WarpStateStats \
  --launch-skip 4 --launch-count 1 -o /tmp/parapoa_ncu_w2000_k8_launch5 \
  ./build/bin/poa_gpu -d 0 -k 8 -o /tmp/parapoa_ncu_w2000_k8_launch5.fa \
  data/bench/many-windows.windows.txt
```

The resulting bottleneck hypothesis is **serial left-move DP work plus the block synchronization that waits for it**. It persists when windows are plentiful and occupancy is near its register-limited ceiling. The recurrence can be rewritten as `H[j] = j*gap + max_{i≤j}(base[i] - i*gap)`, so the inner running maximum has a parallel-scan formulation. The follow-up [parallel scan A/B experiment](bench_3090_scan_experiment.md) implements that one kernel variant, verifies output equivalence on the tested inputs, and compares aggregate GPU time, barrier stalls, and total time at 500 and 2,000 windows with `k=1/8`. The host fusion stage and 9-way GPU batching still constrain end-to-end gains.

Three-run timing ranges for 2,000 windows are 10.316–11.183 s (`k=1`), 6.880–8.144 s (`k=2`), 5.808–6.518 s (`k=4`), and 4.539–5.104 s (`k=8`), so small differences should not be over-interpreted on this shared machine. [NVIDIA's Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) explains the scheduler, eligible-warp, and stall metrics used here.

The follow-up [parallel scan A/B experiment](bench_3090_scan_experiment.md) tests this bottleneck directly.
