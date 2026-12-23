# GPU-side CSR Snapshot：成本與效益

## 問題與實作

前次 [alignment bottleneck 分析](gpu_alignment_bottleneck_zh.md) 顯示，GPU-resident 的 linked-list predecessor／DP 迴圈有較低 L2 hit、較多 DRAM 讀取及 long scoreboard 等待。本實驗從 `brandon/gpu-resident` commit `75e7d99` 出發，只增加 `PARAPOA_GPU_CSR_SNAPSHOT` CMake flag；OFF 是同一份 source 的原 resident linked-list alignment，ON 才建立並使用 GPU-side CSR snapshot。Hybrid 與 Fusion 演算法沒有改動。

每個 snapshot round 在 GPU 執行三個 kernel：`CsrSizeKernel` 依 topological row 寫入 `base`、`sink` 與 predecessor count；`CsrPrefixKernel` 使用每 window 的 128-thread block scan 產生 `pred_off`；`CsrFillKernel` 由多個 threads 分 row 走原入邊鏈，依原順序填入 `preds`。無入邊的 row 寫入 virtual row 0。每輪的所有 alignment batches 共用同一個 CSR；Fusion 仍修改原 linked-list node／edge pools，下一輪才重建 snapshot。CSR 容量按既有 per-window node／edge pool 上限預留，超界會設 graph error。原 scoring、traceback tie-breaking、128 threads 與 snapshot k 語意保留。

## 公平比較與正確性

固定 2,000 windows、每 window 30 reads、500 bp、k=8、RTX 3090 GPU 0、8 CPU threads、`taskset -c 0-7`、`OMP_WAIT_POLICY=PASSIVE`、`OMP_DYNAMIC=FALSE`、`OMP_PLACES=cores`、`OMP_PROC_BIND=close`。兩版均為 Release、sm86、原七項 Hybrid 優化 flags 與 `PARAPOA_PARALLEL_SCAN=ON`、`PROFILE_STAGES=OFF`；只有 CSR flag 不同。以 `PARAPOA_H_BUDGET_CELLS=2700000000` 固定 DP batch 容量，兩版各 warm-up 一次，再交錯配對五次。每一對的 11 個 batch 在 window 範圍、task 數、DP cells 完全相同；合計 **25,436,188,654 DP cells**。輸入 SHA-256 為 `083040e3fd32be3cd21ad34cdde0f7aa4c9f08ca24475e5181161b59e4003bfc`。

兩版在 k=1、2、4、8 的 2,000-window `--check` 執行中，FASTA SHA-256 與 graph statistics 逐一一致；k=8 SHA-256 為 `7a4452f12bfef6990f1c5cfc4cb90ba77cb618d4e666040e1a5b24b48d1b9eb3`。兩個 build 的五項 `ctest` 均通過。

![五次同場次配對：alignment 加 CSR 建立與 total runtime](gpu_csr_paired_plot.svg)

| 五次正式測量的中位數 | Linked resident | GPU-side CSR |
|---|---:|---:|
| CSR 建立（全部四輪） | 0 | **2.601 ms** |
| Alignment kernel | **332.107 ms** | **294.031 ms** |
| Total runtime（含 CSR） | **498.326 ms** | **463.678 ms** |
| Peak VRAM | 13,271.8 MiB | 13,809.8 MiB |
| Batches／DP cells | 11／25.436×10⁹ | 11／25.436×10⁹ |

以同一對的數值相減，alignment kernel 節省中位數 **37.727 ms**；扣除 CSR 建立後，alignment 階段淨節省中位數 **35.091 ms**。Total runtime 的配對節省中位數 **36.571 ms**，配對 speedup 中位數 **1.079×**。五對 total 節省介於 16.820–50.998 ms，CPU／系統時間有波動；所有五對的 **alignment + CSR** 均比 linked alignment 快。CSR 多用約 **538 MiB** peak VRAM，主要因 snapshot buffer 按各 window 的最大 node／edge pool 容量預留。這些效益均由本次同場次測量取得，沒有使用歷史 benchmark 計算 speedup。

## Nsight 的機制檢查

Nsight Systems 2023.2.3（NSYS）為另一次追蹤：兩版均有 11 次 alignment launch，GPU 執行時間合計 **335.265 → 296.884 ms**。CSR 版另有四輪共 12 次建構 launch，GPU 時間合計 **2.362 ms**，其中 sizing 0.570、prefix 0.085、fill 1.707 ms。正式計時的 2.601 ms 還包含 launch 與同步等 host 可見成本。NSYS 追蹤時間不與正式五對時間混算。

Nsight Compute 2023.2.2（NCU）選擇兩版同為 snapshot 第 3 輪、第一個 alignment batch：**5,376 tasks、2,698,375,175 DP cells、128 threads**。NCU 使用 32-pass kernel replay；driver 設為 `RmProfilingAdminOnly=1`，故診斷取樣由 `sudo -n` 執行。Replay 的時間不能當正式效能結果。

| NCU 指標：同工作量單一 launch | Linked | CSR |
|---|---:|---:|
| L1/TEX hit | 84.37% | 85.66% |
| Global load L1 hit | 89.56% | 92.30% |
| **L2 hit** | **88.29%** | **94.89%** |
| DRAM read／DP cell | 1.517 bytes | **0.592 bytes** |
| DRAM read + write／DP cell | 5.849 bytes | **4.900 bytes** |
| DRAM throughput | 373.9 GB/s | 347.5 GB/s |
| Achieved occupancy | 87.36% | 73.08% |
| **Eligible warps／scheduler／cycle** | **1.315** | **1.626** |
| **Long scoreboard／issued instruction** | **7.544** | **3.226** |
| Barrier／issued instruction | 2.107 | 2.427 |

CSR 的 occupancy 反而較低，但 eligible warps 增加、long scoreboard 減少，L2 hit 提高且每 cell DRAM read 約減少 61%。這支持「原 predecessor 鏈與 rank 間接讀取造成較多 cache miss／等待」的解釋，也說明原先不是單純 occupancy 不足。DRAM throughput 下降同時 kernel 變快，符合資料搬運量減少；單一 NCU launch 無法精確拆出 predecessor、DP table、traceback 各自貢獻，也不能當全程平均。CSR 仍須付出建構與 VRAM 成本；本次量到的建構成本低於 kernel 回收時間，因此在此設定有淨收益。尚未測其他 window 數、k 的效能，無法外推。

## 原始資料與重現

- [k=1／2／4／8 correctness CSV](gpu_csr_correctness.csv)、[五對正式 raw CSV](gpu_csr_paired_runs.csv)、[五對摘要](gpu_csr_paired_summary.csv)、[逐 batch 相同工作量](gpu_csr_batch_partitions.csv)。
- [NSYS 摘要](gpu_csr_nsys_summary.csv)、[Linked 原始 trace](gpu_csr_nsys_linked_trace.csv)、[CSR 原始 trace](gpu_csr_nsys_csr_trace.csv)。
- [NCU 摘要](gpu_csr_ncu_summary.csv)、[Linked 原始 counters](gpu_csr_ncu_linked_raw.csv)、[CSR 原始 counters](gpu_csr_ncu_csr_raw.csv)。完整 `.nsys-rep`／`.ncu-rep` 存在本機忽略的 `data/profiles/gpu_csr_*`。
- 執行 `python3 tools/bench_gpu_csr_snapshot.py` 可重跑 correctness 與五對；`python3 tools/analyze_gpu_csr_snapshot.py` 可由既有 raw CSV 重生 Nsight 摘要與圖。兩個 build 需使用前述相同 CMake flags，僅 `PARAPOA_GPU_CSR_SNAPSHOT=ON/OFF` 不同。
