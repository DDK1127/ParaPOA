# Comparison with spoa

[spoa](https://github.com/rvaser/spoa) 4.1.4 is the SIMD POA library used by Racon. It is an
external baseline and not part of ParaPOA.

`tools/spoa_baseline.cpp` runs it on our window files with the settings of `poa_seq` at k = 1:
global alignment, linear gaps, scores 3 / -5 / -4, one window per OpenMP thread. spoa was
built in Release mode with `-march=native` (GCC 11.4). Medians of five passes on the machine
of the [final comparison](../final/README.md); the ParaPOA columns come from there and from
[real data](../real/README.md).

| dataset | spoa, 1 thread | 12 threads | 24 threads | best ParaPOA CPU | resident, k = 8 | resident vs. best spoa | identity, spoa | identity, resident k = 8 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| many-windows | 20.98 s | 2.320 s | 1.543 s | 2.481 s | 0.408 s | 3.8x | 0.99807 | 0.99811 |
| few-windows | 6.63 s | 0.849 s | 0.670 s | 1.194 s | 0.318 s | 2.1x | 0.99576 | 0.99588 |
| varied-reads | 31.38 s | 3.488 s | 2.442 s | 4.371 s | 0.715 s | 3.4x | 0.99705 | 0.99701 |
| real-many | 11.95 s | 1.338 s | 0.849 s | 1.237 s | 0.294 s | 2.9x | 0.99976 | 0.99977 |
| real-few | 0.53 s | 0.075 s | 0.060 s | 0.075 s | 0.044 s | 1.4x | 0.99964 | 0.99968 |

One GPU is compared with one 12-core CPU. Ties are broken differently, so the consensus of
spoa can differ from ours. Identity here covers whole windows, including their ends.

abPOA and cudapoa were not measured, so these results do not show that ParaPOA is faster
than every existing tool.

Files: [spoa.csv](spoa.csv), [spoa_runs.csv](spoa_runs.csv). Reproduce with
`tools/spoa_baseline.cpp` (build command in its header) and `tools/bench_spoa.py`.
