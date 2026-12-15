# GPU-resident POA：16-bit DP Storage

## 問題與實作

基於 `brandon/gpu-resident` 的 `232c582`，保留 GPU-side CSR、每筆 alignment 一個 128-thread block、既有 scoring、prefix scan、traceback、fusion 與 snapshot 順序。新增獨立 CMake flag `PARAPOA_DP_INT16`（預設 OFF）。開啟時僅將 DP matrix 的元素改為 `int16_t`；候選分數、scan 與 traceback 比較仍使用 `int32`。

每輪 snapshot 由 CPU 已取得的 graph node 數和 read 長度檢查保守上界：`(nodes + read_length) × max(|match|, |mismatch|, |gap|)`。有限 DP 路徑至多含這麼多 scoring 步驟。上界 ≤ 32767 才使用 int16；否則該輪整體改用 int32，並將可用 DP cells 上限減半，讓同一塊已配置記憶體容納 int32。int32 路徑還要求上界 ≤ `INT_MAX/8`，保留 prefix scan 中間值及 `INT_MIN/2` negative-infinity accumulator 的安全距離；超界會明確報錯。CSR 的 virtual row 0 保證每列有有限 predecessor score，因此 sentinel 不會寫入 int16 DP 表。這個檢查偏保守，可能提早 fallback，但不會默默截斷分數。

## 設定與正確性

RTX 3090（GPU 0）、2,000 windows、每 window 30 reads、500 bp、`k=8`、8 CPU threads、CPU 0–7、`OMP_WAIT_POLICY=PASSIVE`。Release、SM 86、GPU-side CSR 與既有七項優化均開啟，`PARAPOA_PROFILE_STAGES=OFF`；僅 `PARAPOA_DP_INT16` 不同。輸入 SHA-256 為 `083040e3fd32be3cd21ad34cdde0f7aa4c9f08ca24475e5181161b59e4003bfc`。

`k=1、2、4、8` 的 int16 與同場次 int32 baseline：FASTA SHA-256、**精確 graph node 總數**與 duplicate nodes 均一致；預設 scoring 沒有 fallback。`k=8` FASTA SHA-256 為 `7a4452f12bfef6990f1c5cfc4cb90ba77cb618d4e666040e1a5b24b48d1b9eb3`，graph 統計為 2,573,643 nodes、101,313 duplicate nodes。額外以 match score 100 測試，四輪皆 fallback 至 int32 且輸出一致；score 1,000,000 被安全檢查明確拒絕。`ctest --test-dir build_gpu_dp16 --output-on-failure` 的 5/5 測試通過。

## 五次交錯配對測量

每組先對兩版各 warm-up 一次，再交錯執行五對。數字為五次各版中位數；加速比則為**每對 int32/int16 比值的中位數**。兩組總 DP cells 都是 25,436,188,654。

| 控制條件 | 指標 | int32 | int16 | 配對加速 |
|---|---:|---:|---:|---:|
| 固定 2.7×10⁹ DP cells，逐批 partition 相同 | alignment | 0.2904 s | 0.2834 s | 1.028× |
|  | total | 0.4638 s | 0.4522 s | 1.025× |
|  | batches | 11 | 11 | — |
|  | peak VRAM | 13,809.8 MiB | 8,659.8 MiB | — |
| 固定 10.8×10⁹ DP bytes | alignment | 0.2938 s | 0.2814 s | 1.042× |
|  | total | 0.4649 s | 0.4475 s | 1.041× |
|  | batches | 11 | 7 | — |
|  | peak VRAM | 13,809.8 MiB | 13,861.8 MiB | — |

固定 cells 組隔離 storage type，int16 少用約 5,150 MiB peak VRAM，alignment 提升約 2.8%。固定 bytes 組讓 int16 的 DP cells 額度增為 5.4×10⁹，batch 減少 11→7，alignment 提升約 4.2%；相對固定 cells 組，多出的效益與較少 batching 相符，但本實驗無法把兩種效應完全相加拆解。該組 int16 peak VRAM 比 int32 多 52 MiB，與較大 batch 的 task/output 暫存空間相符；不能解讀成 DP 表本身更大。

![五次配對中位數](gpu_dp16_paired_plot.svg)

## Nsight Compute：selected alignment launch

用 NCU 2023.2.2 對未修改的兩個執行檔各擷取單一 alignment launch；三次 replay pass。固定 cells 選第 6 個 launch（snapshot step 3，5,376 tasks、2.698×10⁹ DP cells），兩版工作量及 partition 一致。固定 bytes 的 int16 選第 4 個 launch（step 3，10,752 tasks、5.396×10⁹ cells）。int32 固定 bytes 和固定 cells 都是同一個 10.8 GB budget、同一 partition，故沿用其第 6 個 launch 指標。NCU replay 會顯著放大程式計時，不用它估算上述 speedup。

| 指標 | int32，固定 cells/bytes | int16，固定 cells | int16，固定 bytes |
|---|---:|---:|---:|
| DRAM bytes / DP cell | 4.90 | 2.16 | 2.16 |
| DRAM read / write | 1.60 / 11.63 GB | 0.37 / 5.45 GB | 0.75 / 10.91 GB |
| L1 sector hit | 85.66% | 85.47% | 85.44% |
| L2 sector hit | 94.90% | 98.19% | 98.17% |
| long scoreboard / issue active | 3.229 | 3.209 | 3.219 |
| eligible warps / scheduler / active cycle | 1.625 | 1.658 | 1.687 |

相同 cells 的 launch，DRAM bytes/cell 降約 56%，主要來自 DP 寫入量下降；L2 hit rate 同時上升，符合較小工作集較易留在 cache 的推測。long scoreboard 幾乎沒有變化，因此不能說這次消除了等待記憶體的主瓶頸。即使資料流量大幅下降，alignment 僅快約 3–4%，表示運算、前驅依賴、scan/同步或 traceback 等其他成本仍占相當比重；本次未量化其各自占比。固定 bytes 組 selected launch 的 tasks 翻倍，僅以 bytes/cell 比較，不能將其原始 GB 與固定 cells launch 直接比較。

## 原始資料與重現

- [五次配對逐次數據](gpu_dp16_paired_runs.csv)、[逐批 partition](gpu_dp16_batches.csv)、[摘要](gpu_dp16_summary.csv)、[正確性](gpu_dp16_correctness.csv)、[range/fallback 檢查](gpu_dp16_range_checks.csv)。
- [NCU 摘要](gpu_dp16_ncu_summary.csv)、原始匯出：[int32 固定 cells/bytes](gpu_dp16_ncu_cells_32_raw.csv)、[int16 固定 cells](gpu_dp16_ncu_cells_16_raw.csv)、[int16 固定 bytes](gpu_dp16_ncu_bytes_16_raw.csv)。
- 重現：`python3 tools/bench_gpu_dp16.py`；分析與圖表：`python3 tools/analyze_gpu_dp16.py`。固定 cells 設 `PARAPOA_H_BUDGET_CELLS=2700000000`；固定 bytes 設 `PARAPOA_H_BUDGET_BYTES=10800000000`，兩個 override 不可同時設定。
