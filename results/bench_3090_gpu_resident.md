# GPU-resident POA：RTX 3090 架構實驗

## 問題與實作

以 `fc89226` 的七項優化 Hybrid 為基線。Hybrid 每輪把 graph snapshot 與 reads 傳至 GPU，對齊後把完整 traceback 傳回 CPU，再由 CPU fusion、topological sort、consensus 與 graph statistics。這次在獨立的 `brandon/gpu-resident` 分支新增 `poa_gpu_resident`；原有 `poa_gpu` 保持原樣。保留 one-block-per-alignment、128 threads、Parallel Prefix Scan、原 scoring／traceback tie-breaking、snapshot `k` 與 read fusion 順序；未加入 proposal 其他優化。

每個 window 分配互不重疊的 node／edge pool。node ID 在全程固定，edge 使用保留插入順序的 linked list，故 Kahn FIFO topological sort 與入邊 tie-breaking 可維持原語意。node 與 edge 容量取 backbone 長度加上所有 read 長度；每個 read base 最多新增一個 node 與一條 edge，因此這是安全上界。對齊、依 read 順序 fusion、topological sort 使用連續 kernel launch 作為跨 block 同步邊界。Initialization、task packing、fusion、sorting、consensus、graph statistics 均在 GPU；CPU 僅準備輸入、決定 batch、launch kernel、讀取每輪少量 node 數與錯誤碼、輸出最終 FASTA。traceback 與 graph 不回傳 CPU。DP 與 traceback 暫存池按可用 VRAM 限額分 batch，超過單 window 容量會報錯；offset 使用 64-bit。

## 方法與正確性

兩版使用同一個 Release／sm86 build，七項 Hybrid flags 全開，`PROFILE_STAGES=OFF`。輸入為 2,000 windows、每 window 30 reads、500 bp，SHA-256 為 `083040e3fd32be3cd21ad34cdde0f7aa4c9f08ca24475e5181161b59e4003bfc`。固定 GPU 0（RTX 3090）、`taskset -c 0-7`、`OMP_NUM_THREADS=8`、`OMP_DYNAMIC=FALSE`、`OMP_PLACES=cores`、`OMP_PROC_BIND=close`、`OMP_WAIT_POLICY=PASSIVE`。

5/5 項 CTest 通過。兩版均以 `--check` 跑相同輸入的 k=1、2、4、8；同 k 的 FASTA SHA-256 與 graph duplicate 數完全一致：

| k | FASTA SHA-256（Hybrid = resident） |
|---:|---|
| 1 | `4f66da22507fe12ba8f4795fdac2c1083d3a7cd98ddb8480d118a2bd0ceb6d00` |
| 2 | `7a1b231307d58d3ef520ed97b09c66268c64270d5f4e2184e7c253790da21d5a` |
| 4 | `7f3b6b260a67fef8bd36573a2dbd10bf4369595304b76ec363b7d9904e105234` |
| 8 | `7a4452f12bfef6990f1c5cfc4cb90ba77cb618d4e666040e1a5b24b48d1b9eb3` |

正式比較 k=8；各版各 warm-up 一次，之後交錯順序做五對，不使用歷史時間計算 speedup。兩版同為 60,000 tasks、4 steps；Hybrid 9 batches，resident 11 batches。所有正式輸出 SHA-256 一致，graph statistics 均為每 window 平均 1286.8 nodes、101313 duplicate nodes（3.94%）。

## 結果

| 指標 | Hybrid 中位數 | GPU-resident 中位數 |
|---|---:|---:|
| total（不含 input load／FASTA 寫檔） | 2.269 s | 0.501 s |
| process wall（含啟動、input load、FASTA 寫檔） | 3.234 s | 0.920 s |
| throughput | 26,443 reads/s | 119,848 reads/s |
| GPU alignment kernel | 0.276 s | 0.337 s |
| packing | 0.209 s | 0.013 s（GPU） |
| H2D 時間 | 0.022 s | 0.0049 s |
| D2H 時間 | 0.217 s | 0.0006 s |
| unpacking | 0.144 s | 0（traceback 直接由 GPU fusion 使用） |
| graph initialization + fusion | 1.046 s | 0.053 s（GPU） |
| topological sort | 0.181 s | 0.021 s（GPU） |
| consensus **含 graph statistics** | 0.066 s | 0.0079 s（GPU） |
| peak VRAM | 14,815.8 MiB* | 13,661.8 MiB |

五對 total speedup 依序為 **4.02×、4.44×、4.34×、5.82×、4.56×**；逐對比值的中位數為 **4.44×**。各階段表中的獨立中位數不保證相加等於 total。resident 的 `initgpu` 0.0016 s、`outpack` 0.0002 s、CPU scheduling 0.0005 s、state export 0.00008 s 亦計入 total。

Nsight Systems 另一次追蹤的 CUDA memcpy volume（MB 為十進位）如下；這次追蹤**只用於傳輸量，不用於 speedup**：

| 方向 | Hybrid | GPU-resident | 減少 |
|---|---:|---:|---:|
| H2D | 116.330 MB | 31.599 MB | 3.68× |
| D2H | 645.926 MB | 1.090 MB | 593× |

*Hybrid peak VRAM 來自同設定、但 `PROFILE_STAGES=ON` 的獨立診斷執行；resident peak 是正式 OFF 執行中程式量到的中位數。兩者可供記憶體需求參考，不能視為完全同條件的 paired VRAM 比值。兩版都把大量 VRAM 預留給 DP pool，peak 不等於 graph 本身大小。

![逐對 total 與各階段比較](bench_3090_gpu_resident.svg)

## 解讀與限制

GPU-resident 消除了大部分 traceback D2H 與 CPU graph 更新成本，因此 total 明顯縮短。alignment kernel 自身卻從 0.276 s 增至 0.337 s：resident 版本改成直接讀取 linked-list graph，存取模式與 Hybrid 的扁平 snapshot 不同；這是下一步可量測的候選成本，單靠階段時間尚不能判定確切原因。五對 Hybrid 的 fusion 波動較大（其中一對 total 2.880 s）；因此報告保留逐次值，不把最佳一對當作代表結果。本次只檢查 2,000-window、500-bp 工作負載，尚不推論其他 window 尺度。

## 可重現資料

- 正確性：[raw CSV](bench_3090_gpu_resident_correctness.csv)
- 五對正式測量：[raw CSV](bench_3090_gpu_resident_runs.csv)、[summary CSV](bench_3090_gpu_resident_summary.csv)
- Nsight Systems 傳輸量：[Hybrid CSV](bench_3090_gpu_resident_transfer_hybrid.csv_cuda_gpu_mem_size_sum.csv)、[resident CSV](bench_3090_gpu_resident_transfer_resident.csv_cuda_gpu_mem_size_sum.csv)
- 圖表：[SVG](bench_3090_gpu_resident.svg)
- 重跑：`python3 tools/bench_gpu_resident.py`；CUDA 追蹤原檔保存在 `data/profiles/gpu_resident_{hybrid,resident}_transfer.nsys-rep`（`data/` 依既有規則不納入 Git）。
