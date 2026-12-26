# Final Comparison on One Machine

All variants of the merged code on the same machine and inputs. Use these
numbers for overall speedups. The other studies in `results/` ran on different
GPUs and code versions, so their times and speedups must not be combined.

Setup: Intel Xeon w5-3423 (12 cores, 24 threads), one RTX A6000, CUDA 12.4,
measured on 2026-12-26. Each value is the median of five interleaved passes and
excludes file loading. Every output was byte-identical to single-threaded
`poa_seq` with the same k.

| variant | program |
|:--|:--|
| `cpu-Nt` | `poa_seq -t N`: standard POA, one window per thread |
| `hybrid` | `poa_gpu`: GPU alignment, one CPU thread for the rest |
| `hybrid-omp12` | `poa_gpu` with all OpenMP options, 12 CPU threads |
| `resident` | `poa_gpu_resident` with block scan, CSR snapshot and 16-bit scores |

## Total time and speedup over the best CPU run

| variant | k | many-windows | few-windows | varied-reads |
|:--|--:|--:|--:|--:|
| cpu-1t | 1 | 26.14 s (0.1x) | 9.10 s (0.1x) | 41.56 s (0.1x) |
| cpu-12t | 1 | 2.78 s (0.9x) | 1.19 s (1.0x) | 4.48 s (1.0x) |
| cpu-24t | 1 | 2.48 s (1.0x) | 1.31 s (0.9x) | 4.37 s (1.0x) |
| hybrid | 1 | 4.66 s (0.5x) | 2.33 s (0.5x) | 7.56 s (0.6x) |
| hybrid | 2 | 2.98 s (0.8x) | 1.25 s (1.0x) | 4.34 s (1.0x) |
| hybrid | 4 | 2.37 s (1.0x) | 0.70 s (1.7x) | 2.79 s (1.6x) |
| hybrid | 8 | 1.95 s (1.3x) | 0.43 s (2.8x) | 2.11 s (2.1x) |
| hybrid-omp12 | 1 | 1.58 s (1.6x) | 1.78 s (0.7x) | 2.53 s (1.7x) |
| hybrid-omp12 | 2 | 1.08 s (2.3x) | 0.94 s (1.3x) | 1.56 s (2.8x) |
| hybrid-omp12 | 4 | 0.99 s (2.5x) | 0.51 s (2.3x) | 1.11 s (3.9x) |
| hybrid-omp12 | 8 | 0.90 s (2.8x) | 0.32 s (3.7x) | 0.97 s (4.5x) |
| resident | 1 | 0.58 s (4.3x) | 1.56 s (0.8x) | 1.34 s (3.3x) |
| resident | 2 | 0.49 s (5.0x) | 0.85 s (1.4x) | 0.96 s (4.5x) |
| resident | 4 | 0.45 s (5.6x) | 0.49 s (2.4x) | 0.79 s (5.5x) |
| resident | 8 | 0.41 s (6.1x) | 0.32 s (3.8x) | 0.71 s (6.1x) |

Speedups of `resident` at k = 8:

| dataset | vs. 1 CPU thread | vs. best CPU | gain from k (k = 1 to 8) | vs. hybrid-omp12, k = 8 |
|:--|--:|--:|--:|--:|
| many-windows | 64.1x | 6.1x | 1.4x | 2.2x |
| few-windows | 28.6x | 3.8x | 4.9x | 1.0x |
| varied-reads | 58.1x | 6.1x | 1.9x | 1.4x |

## Conclusions

- **Fastest variant:** `resident` with k = 8, 29x to 64x faster than one CPU thread and
  3.8x to 6.1x faster than the best multi-threaded CPU run.
- **Snapshots matter most when windows are scarce.** On few-windows the GPU at
  k = 1 is slower than the multi-threaded CPU, and k = 8 makes it 3.8x faster. On
  many-windows, windows alone already provide most of the parallelism.
- **Keeping the graph on the GPU** helps with many windows (2.2x over
  `hybrid-omp12` at k = 8) and makes almost no difference on few-windows.
- **Accuracy:** on simulated reads, k = 8 costs at most 2.6 extra errors per 10 kb
  ([accuracy study](../badread/README.md)). On real reads with about 1% errors,
  k up to 16 with 30 reads had no measurable cost ([real data](../real/README.md)).

## Limits

- The server is shared, but it was quiet: other processes used at most 0.4 CPU
  threads before or after any run. The five runs of a configuration differ by at most 5%.
- Our CPU code has no hand-written SIMD. See the [comparison with spoa](../spoa/README.md).
  abPOA and cudapoa were not measured.
- Reads are simulated here; see [real data](../real/README.md) for real reads.

Files: [bench_final.csv](bench_final.csv) (medians),
[bench_final_runs.csv](bench_final_runs.csv) (every run).
Reproduce with `python3 tools/bench_final.py`.
