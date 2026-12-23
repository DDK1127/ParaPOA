# Final Comparison on One Machine

All variants of the merged code on the same machine and inputs. Use these
numbers for overall speedups. The other studies in `results/` ran on different
GPUs and code versions, so their times and speedups must not be combined.

Setup: Intel Xeon w5-3423 (12 cores, 24 threads), one RTX A6000, CUDA 12.4,
measured on 2026-12-23. Each value is the median of three interleaved passes and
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
| cpu-1t | 1 | 27.43 s (0.1x) | 9.77 s (0.1x) | 45.23 s (0.1x) |
| cpu-12t | 1 | 2.96 s (0.9x) | 1.21 s (1.0x) | 4.77 s (0.9x) |
| cpu-24t | 1 | 2.54 s (1.0x) | 1.33 s (0.9x) | 4.45 s (1.0x) |
| hybrid | 1 | 4.75 s (0.5x) | 2.45 s (0.5x) | 7.77 s (0.6x) |
| hybrid | 2 | 3.09 s (0.8x) | 1.30 s (0.9x) | 4.49 s (1.0x) |
| hybrid | 4 | 2.46 s (1.0x) | 0.72 s (1.7x) | 2.87 s (1.5x) |
| hybrid | 8 | 2.00 s (1.3x) | 0.43 s (2.8x) | 2.19 s (2.0x) |
| hybrid-omp12 | 1 | 1.62 s (1.6x) | 1.79 s (0.7x) | 2.61 s (1.7x) |
| hybrid-omp12 | 2 | 1.10 s (2.3x) | 0.94 s (1.3x) | 1.59 s (2.8x) |
| hybrid-omp12 | 4 | 1.00 s (2.5x) | 0.52 s (2.3x) | 1.13 s (3.9x) |
| hybrid-omp12 | 8 | 0.91 s (2.8x) | 0.32 s (3.7x) | 0.99 s (4.5x) |
| resident | 1 | 0.59 s (4.3x) | 1.55 s (0.8x) | 1.35 s (3.3x) |
| resident | 2 | 0.50 s (5.1x) | 0.85 s (1.4x) | 0.97 s (4.6x) |
| resident | 4 | 0.45 s (5.7x) | 0.49 s (2.5x) | 0.79 s (5.6x) |
| resident | 8 | 0.41 s (6.2x) | 0.32 s (3.8x) | 0.71 s (6.2x) |

Speedups of `resident` at k = 8:

| dataset | vs. 1 CPU thread | vs. best CPU | gain from k (k = 1 to 8) | vs. hybrid-omp12, k = 8 |
|:--|--:|--:|--:|--:|
| many-windows | 66.7x | 6.2x | 1.4x | 2.2x |
| few-windows | 30.9x | 3.8x | 4.9x | 1.0x |
| varied-reads | 63.3x | 6.2x | 1.9x | 1.4x |

## Conclusions

- **Fastest variant:** `resident` with k = 8, 31x to 67x faster than one CPU thread and
  3.8x to 6.2x faster than the best multi-threaded CPU run.
- **Snapshots matter most when windows are scarce.** On few-windows the GPU at
  k = 1 is slower than the multi-threaded CPU, and k = 8 makes it 3.8x faster. On
  many-windows, windows alone already provide most of the parallelism.
- **Keeping the graph on the GPU** helps with many windows (2.2x over
  `hybrid-omp12` at k = 8) and makes almost no difference on few-windows.
- **Accuracy:** k = 8 costs at most 2.6 extra errors per 10 kb in the
  [accuracy study](../badread/README.md), as long as k stays well below the
  number of reads per window.

## Limits

- The server is shared. Runs started only when other processes used at most
  three CPU threads, also checked after each run. Five passes were planned; the
  benchmark was stopped early, during the fourth, after long waits for a quiet
  machine. The table uses the three complete passes, all within that limit. The
  raw file also has the partial fourth pass; one run there (hybrid-omp12,
  few-windows, k = 1) was disturbed (`busy_after` 14.76).
- Our CPU code has no hand-written SIMD. These results do not show a speedup
  over spoa, abPOA or cudapoa, which were not measured.
- All reads are simulated.

Files: [bench_final.csv](bench_final.csv) (medians),
[bench_final_runs.csv](bench_final_runs.csv) (every run).
Reproduce with `python3 tools/bench_final.py`.
