# GPU-resident alignment kernel 為何較慢

## 研究問題與方法

基於 `brandon/gpu-resident` 的 `f0143de`，比較七項優化 Hybrid (`poa_gpu`) 與 GPU-resident (`poa_gpu_resident`) 的 alignment kernel。兩版保留 k=8、one-block-per-alignment、128 threads、同一 scoring／traceback tie-breaking 與 Parallel Prefix Scan；這次只增加可選的 batch／graph-size 診斷輸出，沒有改變核心演算法。

輸入固定為 2,000 windows、每 window 30 reads、500 bp；SHA-256 為 `083040e3fd32be3cd21ad34cdde0f7aa4c9f08ca24475e5181161b59e4003bfc`。RTX 3090 GPU 0、8 CPU threads、`taskset -c 0-7`、`OMP_WAIT_POLICY=PASSIVE`、`OMP_DYNAMIC=FALSE`、`OMP_PLACES=cores`、`OMP_PROC_BIND=close`、Release／sm86、七項 Hybrid flags 全開、`PROFILE_STAGES=OFF`。兩版各 warm-up 一次，正式交錯配對五次。每次 FASTA SHA-256 都是 `7a4452f12bfef6990f1c5cfc4cb90ba77cb618d4e666040e1a5b24b48d1b9eb3`，graph statistics 一致。

Nsight Systems 2023.2.3（NSYS）與 Nsight Compute 2023.2.2（NCU）是**另外執行的診斷**，不與正式五對時間混算。NCU 計數器因 NVIDIA driver 設定 `RmProfilingAdminOnly=1`，由 `sudo -n` 取樣；NCU kernel replay 有 32 passes，Source Counters 另有 5 passes，這些執行時間不能當正式 speedup。兩版各選 snapshot 第 3 輪的第一個 alignment launch；NCU 的 Hybrid grid 7,500 blocks、resident 5,560 blocks，故以 DP cells 正規化流量。NSYS 額外保留所有 launches。現有五項 `ctest` 全通過；另外在 k=1、2、4、8 執行 `--check`，每個 k 的兩版 FASTA SHA-256 與 graph statistics 均一致。

## 時間與工作量

| 指標 | Hybrid | GPU-resident |
|---|---:|---:|
| 五次 `kernel` 中位數 | 0.275 s | 0.335 s |
| 五對 kernel 差距中位數 | — | +0.059 s（1.215× 時間） |
| 五次 total 中位數 | 2.328 s | 0.499 s |
| alignment launches／batches | 9 | 11 |
| DP cells（四輪合計） | 25,436,188,654* | 25,436,188,654 |
| NSYS 全部 alignment GPU 時間 | 276.44 ms | 332.01 ms |
| NSYS GPU 時間／cell | 10.87 ps | 13.05 ps |

*Hybrid 的每輪與每 launch cells 由相同輸入、resident 匯出的每 window graph node 數及 Hybrid 的 task 排列推得；Hybrid 自身列印總量為 `2.54e+10` cells，與推算一致（列印值經四捨五入）。兩版 FASTA、graph statistics 與 fusion 語意一致，仍不能把推得的每 window graph 大小當成 Hybrid 直接量測。Resident 每 batch cells 是程式直接記錄。

NSYS 中兩版都執行同樣數量的 DP cells。GPU 時間差 **55.57 ms**，與正式五對的 59 ms 差距接近，說明主要退化在 GPU kernel 執行。多出的兩次 launch 無法單獨解釋；NSYS 記錄的兩版所有 `cudaLaunchKernel` API 時間各約 1.10 ms、0.21 ms（含首次呼叫差異），遠小於 GPU 時間差。Hybrid 按 task 的 DP pool 容量配批，resident 按完整 window snapshot group 配批；因此單個 launch 的 grid 不同，不能直接比較其絕對時間。

## 同一 snapshot 輪的 NCU 計數器

| 指標（選定 launch） | Hybrid CSR snapshot | Resident linked graph |
|---|---:|---:|
| blocks／DP cells | 7,500／3.763×10⁹ | 5,560／2.790×10⁹ |
| memory throughput | 359.7 GB/s | 373.5 GB/s |
| DRAM throughput（peak 百分比） | 39.4% | 41.0% |
| L1/TEX hit rate | 85.58% | 84.34% |
| global load L1 hit rate | 92.22% | 89.54% |
| L2 hit rate | 94.90% | 88.25% |
| DRAM read／DP cell | 0.59 byte | 1.52 bytes |
| DRAM read + write／DP cell | 4.88 bytes | 5.85 bytes |
| global load sectors／request | 3.13 | 2.31 |
| L2 read sectors／request | 2.12 | 1.94 |
| achieved occupancy | 74.08% | 87.50% |
| eligible warps／scheduler／cycle | 1.53 | 1.31 |
| scheduler 未發指令的週期 | 37.32% | 41.35% |
| long scoreboard 等待／issued instruction | 3.49 cycles | 7.57 cycles |
| barrier 等待／issued instruction | 2.42 cycles | 2.11 cycles |

Resident 有**更高 occupancy**，但可發指令的 warps 更少，long scoreboard 等待約 2.17×。DRAM throughput 只有 peak 的約 41%，故沒有證據說是 VRAM 頻寬已滿；較符合**記憶體載入延遲及資料依賴**。Resident 的 global load sectors／request 反而更低，L2 read sectors／request 也較低；這些指標不能證明存取合併較差，也會受到讀取型態影響。比較明確的差異是 L2 hit 下降，以及每 cell 的 DRAM read 增加 2.57×、總 DRAM 流量增加約 20%。這些值來自單一選定 launch，不是全程平均；NCU replay 會擾動時間，所以只使用計數器比例與流量。「scheduler 未發指令」由 `100% − issue active` 算出，不能全部歸因於沒有 eligible warp。

## 程式路徑與定位範圍

Hybrid 將 graph 依 topological row 打包成連續的 `base[]`、`sink[]`、`pred_off[]`、`preds[]`；一個 predecessor 由連續的 4-byte ID 取得，無入邊時明確加入虛擬 row 0。Resident 每 row 先讀 `order[]` 與 `Node`，再由 `in_head` 沿 `Edge.next_in` 走 linked list，取 `Edge.from` 後讀 `rank[]`，最後讀對應 DP row。`next_in` 的地址依賴前一條 edge 的載入結果；graph pool 的物理排列也不保證入邊連續。兩版 DP recurrence 與 CUB scan 相同。

Resident 的 Source Counters 另一次取樣中，**83.5%** 的 long-scoreboard 樣本落在 SASS `0x7f1a76857a40–0x7f1a76857c20`，這個區間包含 `Edge.from`／`Edge.next_in`、`rank` 及 predecessor DP row 載入。因此可以把主要等待定位在 predecessor/DP 迴圈；此取樣**無法把 linked-list pointer chasing 與 DP row 讀取各自的貢獻分開**。NCU 的另一個可能因素是不同的 GPU 暫存配置／batch grid；上述資料沒有證明只換 CSR 就一定恢復 Hybrid kernel 時間。

## GPU-side CSR snapshot 值得做嗎？

**值得作為下一個單一變更的受控實驗，但目前只有效益上限，尚未證明淨收益。** 若 CSR 讓 resident kernel 恢復到 Hybrid 的全程 GPU 時間，最多可省約 **55.6 ms**（正式計時約 59 ms）。GPU-side snapshot 建立、額外 VRAM、同步及 packing 的總成本必須低於這個值才有淨收益；若 kernel 只回收一半差距，成本門檻約 28 ms。現有計數器支持測試此假設，但不能預告實際回收比例。

最小設計是每個 snapshot step 在 GPU 將目前 resident graph 的 `base`、`sink`、`pred_off`、`preds` 依 topological row 打包一次，再讓該 step 的所有 alignment batches 共用；fusion 仍更新原 resident node／edge pool。保留入邊插入順序、虛擬 row 0、同一 snapshot `k` 與 traceback tie-breaking。用 sizing／prefix offsets／fill kernels 處理各 window 的不重疊輸出，kernel launch 作跨 block 同步。下一輪先量 **CSR 建立時間 + alignment 時間**、VRAM 與 correctness，再與本次同場次 baseline 配對；此次**沒有實作 CSR**。

## 原始資料與重現

- [五對 raw CSV](gpu_alignment_paired_runs.csv)、[中位數](gpu_alignment_paired_summary.csv)
- [NSYS 每 launch：含 grid、DP cells、GPU 時間與 launch API 時間](gpu_alignment_nsys_launches.csv)；[Hybrid 原始 trace CSV](nsys_gpu_alignment_hybrid_cuda_gpu_trace.csv)、[resident 原始 trace CSV](nsys_gpu_alignment_resident_cuda_gpu_trace.csv)
- [NCU 選定 launch 摘要](gpu_alignment_ncu_summary.csv)；[Hybrid 原始 counter CSV](ncu_gpu_alignment_hybrid_raw.csv)、[resident 原始 counter CSV](ncu_gpu_alignment_resident_raw.csv)
- [Source Counters 區間統計](gpu_alignment_source_stalls.csv)；[Hybrid SASS 原始 CSV](ncu_gpu_alignment_hybrid_source.csv)、[resident SASS 原始 CSV](ncu_gpu_alignment_resident_source.csv)
- [Resident batch／DP cells](gpu_alignment_resident_batches.csv)、[每輪每 window graph sizes](gpu_alignment_graph_sizes.csv)；NSYS／NCU 原始 `.nsys-rep`／`.ncu-rep` 及 SQLite 保留在本機忽略的 `data/profiles/gpu_alignment_*`。
- `python3 tools/analyze_gpu_alignment.py` 重跑五對與摘要；已有正式 raw CSV 時可用 `--skip-benchmark` 重生摘要。Graph size 診斷由 `PARAPOA_GRAPH_SIZES_CSV=results/gpu_alignment_graph_sizes.csv` 啟用。NSYS 匯出 SQLite 時需放在 `/tmp`：本機共享檔案系統的鎖定機制不支援直接在工作區匯入。
