# Where the Time Goes at k = 8

Stage times of the GPU versions on the machine of the [final comparison](../final/README.md).
Medians of five interleaved passes, in seconds, with the share of the total. Medians are
taken per column, so the stages may not add up exactly to the total.

- **kernel:** DP alignment and traceback on the GPU
- **transfer:** packing, copies between CPU and GPU, unpacking
- **graph:** graph initialization, fusion, topological sort, CSR snapshot
- **other:** consensus, statistics and everything not timed separately

| dataset | variant | kernel | transfer | graph | other | total |
|:--|:--|--:|--:|--:|--:|--:|
| many-windows | hybrid | 0.221 (12%) | 0.589 (31%) | 0.946 (50%) | 0.150 (8%) | 1.907 |
| many-windows | hybrid-omp12 | 0.221 (25%) | 0.477 (55%) | 0.149 (17%) | 0.025 (3%) | 0.870 |
| many-windows | resident | 0.283 (70%) | 0.019 (5%) | 0.056 (14%) | 0.045 (11%) | 0.404 |
| few-windows | hybrid | 0.205 (49%) | 0.083 (20%) | 0.120 (29%) | 0.011 (3%) | 0.420 |
| few-windows | hybrid-omp12 | 0.205 (66%) | 0.068 (22%) | 0.034 (11%) | 0.003 (1%) | 0.311 |
| few-windows | resident | 0.155 (50%) | 0.003 (1%) | 0.130 (42%) | 0.021 (7%) | 0.310 |
| varied-reads | hybrid | 0.415 (20%) | 0.532 (25%) | 0.999 (48%) | 0.130 (6%) | 2.088 |
| varied-reads | hybrid-omp12 | 0.417 (44%) | 0.362 (38%) | 0.155 (16%) | 0.023 (2%) | 0.957 |
| varied-reads | resident | 0.487 (69%) | 0.023 (3%) | 0.133 (19%) | 0.061 (9%) | 0.702 |

With one CPU thread, graph updates and transfer dominate. With 12 threads, transfer is the
largest part when there are many windows. The resident version removes most of the transfer. With
few windows its graph updates are slow, because each window is updated by one GPU thread.

Files: [stages.csv](stages.csv), [stages_runs.csv](stages_runs.csv). Reproduce with
`python3 tools/bench_stages.py`.
