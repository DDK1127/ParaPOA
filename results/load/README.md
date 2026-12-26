# Work Queue on the RTX A6000

`poa_gpu` with all OpenMP options (12 CPU threads) at k = 8. *static* gives every alignment
its own block; *queue* forces the persistent-worker queue. Medians of seven interleaved
pairs with identical output, measured with `tools/bench_queue.sh`.

| dataset | static | queue | queue / static, paired (range) | static DP memory | queue DP memory |
|:--|--:|--:|--:|--:|--:|
| many-windows | 0.828 s | 0.867 s | 1.05 (1.03 to 1.06) | 17.64 GiB | 3.26 GiB |
| few-windows | 0.315 s | 0.355 s | 1.12 (1.12 to 1.15) | 0.99 GiB | 1.06 GiB |
| varied-reads | 0.915 s | 1.018 s | 1.11 (1.11 to 1.12) | 8.39 GiB | 4.92 GiB |

The queue is slower on this GPU for all three datasets. It saves memory when there are
far more alignments than workers. On an RTX 3060 it was about 10% faster on two of the
three datasets ([ablation](../ablation/README.md)); we did not isolate the cause of the difference.
