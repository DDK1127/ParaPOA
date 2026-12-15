# GPU Optimization Summary（期末 PPT 摘要）

**共同工作負載：** RTX 3090、2,000 windows、每 window 30 reads、500 bp、`k=8`、8 CPU threads。各效能數字來自該項實驗的五次同場次交錯配對；Nsight 指標則是另一次 selected launch 診斷。不同實驗的 speedup **不可相乘**。

## 1. GPU-resident Architecture

- **動機：** Hybrid 每輪將 graph snapshot 送入 GPU，回傳完整 traceback，再由 CPU fusion、排序與產生 consensus；資料往返與 CPU graph 更新耗時。
- **方法：** 各 window 使用獨立的 GPU node／edge memory pool；mutable graph 與 traceback 留在 GPU。Initialization、packing、alignment、依 read 順序 fusion、topological sort、consensus、graph statistics 依序由 kernel 執行，**kernel launch 邊界**提供跨 block 同步。CPU 負責輸入準備、batch 排程與最終輸出。
- **數據：** Hybrid → resident：total **2.269 → 0.501 s**，配對加速 **4.44×**；Nsight Systems 另次追蹤的 H2D **116.3 → 31.6 MB**、D2H **645.9 → 1.09 MB**。
- **結論／限制：** 大幅降低 graph／traceback 往返；但 alignment kernel **0.276 → 0.337 s**，留下新的 GPU 瓶頸。傳輸量來自獨立追蹤，不能與正式計時混算。[原報告](bench_3090_gpu_resident.md)

## 2. GPU Alignment Bottleneck Analysis

- **動機：** Graph 留在 GPU 後，alignment 反而比 Hybrid 慢。
- **方法：** Nsight Systems 確認 kernel GPU 時間增加；Nsight Compute 比較 Hybrid 的連續 CSR 與 resident 的 linked-list predecessor traversal。後者需沿 `Edge.next_in` 讀取，再查 `rank` 和 DP row，地址依賴上一筆載入。
- **數據：** 另次五對測量的 kernel 中位數 **0.275 → 0.335 s**；selected launch 的 L2 hit **94.90% → 88.25%**、DRAM read **0.59 → 1.52 B/DP cell**、long scoreboard **3.49 → 7.57 cycles/issued instruction**。Resident occupancy 更高（**74.1% → 87.5%**），eligible warps 卻更少（**1.53 → 1.31**）。
- **結論／限制：** 證據指向 predecessor／DP 迴圈的載入延遲與相依性，不能僅歸因於 occupancy 不足；source counter 無法將 linked-list 與 DP row 讀取的成本完全分開。單一 NCU launch 不代表全程平均。[原報告](gpu_alignment_bottleneck_zh.md)

## 3. GPU-side CSR Snapshot

- **動機：** 避免 alignment 每次沿 linked list 追 predecessor，同時保留可供 fusion 修改的 graph。
- **方法：** 每個 snapshot round 在 GPU 依序執行 **Sizing → Prefix Scan → Parallel Fill**，建立 `base`、`sink`、`pred_off`、`preds`；該輪所有 alignment batches 共用 CSR，fusion 繼續更新原 node／edge pool。保留 predecessor 順序與 virtual row 0。
- **數據：** 同 partition 的 linked → CSR：alignment **332.1 → 294.0 ms**；CSR 建立 **2.6 ms**；含建構成本的 total **498.3 → 463.7 ms**，配對加速 **1.079×**。Selected launch L2 hit **88.29% → 94.89%**、long scoreboard **7.54 → 3.23**；peak VRAM 增約 **538 MiB**。
- **結論／限制：** 在此工作負載，alignment 節省超過 CSR 建構成本；仍需額外 VRAM，尚未測其他 window 數與 `k` 的效能。[原報告](gpu_csr_snapshot_zh.md)

## 4. Block Size Tuning

- **動機：** CSR 後探查 one-block-per-alignment 的 threads 數；較高 occupancy 或 cache hit 不一定代表較快。
- **方法：** 僅調整 alignment kernel 與 CUB BlockScan 的 block size，固定 CSR、DP cells 與 11 個 batch。

  | Threads | 32 | 64 | **128** | 256 | 512 |
  |---:|---:|---:|---:|---:|---:|
  | Alignment 中位數（ms） | 534.9 | 384.5 | **約 293–296** | 338.2 | 521.2 |
  | 相對同場次 128 的配對時間比 | 1.827× | 1.315× | **1.000×** | 1.150× | 1.762× |

- **結論／限制：** **128 threads 最快。** 32／64 的可駐留 warps 少、scan tiles 多，L2 hit 較低且 long scoreboard 較高；256 雖有更高 occupancy，warp instructions/cell 與 barrier 成本增加；512 的 register 限制降低 block residency，指令量也更高。這不能直接否定未測過的「一個 block 容納多個 read warps」架構。[原報告](gpu_block_tuning_zh.md)

## 5. 16-bit DP Storage

- **動機：** DP matrix 佔用大量 VRAM 與 DRAM 寫入量，限制 batch 容量。
- **方法：** 僅把 DP matrix 存為 `int16_t`；scoring、scan 與中間計算維持 int32。每輪用 `(nodes + read_length) × max(|match|, |mismatch|, |gap|)` 檢查安全範圍；超過 32767 時改用 int32，超出安全 int32 範圍則報錯，避免 silent overflow。
- **數據：** 固定 cells、相同 11 batches：peak VRAM **13,809.8 → 8,659.8 MiB**，alignment 配對加速 **1.028×**、total **1.025×**。固定 **10.8 GB DP budget**：batches **11 → 7**，alignment **1.042×**、total **1.041×**。同工作量 selected launch 的 DRAM **4.90 → 2.16 B/DP cell**，L2 hit **94.90% → 98.19%**。
- **結論／限制：** 記憶體流量明顯下降，速度只小幅改善；long scoreboard **3.229 → 3.209**，主要等待未被消除。固定 bytes 與固定 cells 是兩組不同控制條件；不能把兩組效益相加。[原報告](gpu_dp16_zh.md)

## 最終 GPU workflow

```mermaid
flowchart LR
    CPU[CPU：輸入準備與 batch 排程] --> POOL[GPU：各 window 的 mutable node／edge pool]
    POOL --> CSR[每輪 CSR：sizing → prefix scan → parallel fill]
    CSR --> ALIGN[Alignment：128 threads／task；安全時 int16 DP]
    ALIGN --> FUSE[GPU traceback → 依 read 順序 fusion]
    FUSE --> TOPO[Topological sort]
    TOPO -- 下一輪；kernel 邊界同步 --> CSR
    TOPO -- 最後一輪 --> FINAL[Consensus ＋ graph statistics]
    FINAL --> OUT[CPU：讀取最終 FASTA]
    POOL -. 每輪僅回傳 node 數／錯誤碼 .-> CPU
```

## 優化成果總表

| 研究階段 | 同場次基線 → 變更版 | 關鍵成果 | 代價／解讀 |
|---|---|---|---|
| GPU-resident | Hybrid → linked resident | total 配對 **4.44×** | Alignment 變慢；比較基線是 Hybrid |
| Bottleneck 診斷 | Hybrid CSR → resident linked | L2 **94.90% → 88.25%**；long scoreboard **3.49 → 7.57** | 診斷，不是優化 speedup |
| GPU-side CSR | linked → CSR resident | total 配對 **1.079×** | CSR 約 2.6 ms、peak VRAM +538 MiB |
| Block size | 32／64／256／512 → 128 | **128 最快**；其餘 alignment 慢 1.15–1.83× | 只調 alignment block size |
| int16，固定 cells | int32 → int16 | total 配對 **1.025×**；peak VRAM −5,150 MiB | Batch 同為 11 |
| int16，固定 bytes | int32 → int16 | total 配對 **1.041×**；batch 11→7 | 兩版 DP pool 同為 10.8 GB |

**目前剩餘瓶頸：** 最終配置的 alignment 約 **0.281 s／total 0.448 s**，仍佔總時間約六成；CSR 後、int16 後 long scoreboard 仍約 **3.2 cycles/issued instruction**。前驅 DP row 讀取、row 相依與 scan／同步都是待區分的成本，現有量測尚未量出各自占比。上述結論限於本次 2,000-window、500-bp 工作負載。

**PPT 可用圖：** [架構比較](bench_3090_gpu_resident.svg) · [CSR 效益](gpu_csr_paired_plot.svg) · [Block size 比較](gpu_block_tuning_plot.svg) · [int16 比較](gpu_dp16_paired_plot.svg)。
