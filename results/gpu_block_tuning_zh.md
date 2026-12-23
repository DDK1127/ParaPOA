# GPU-side CSR alignment：Block Size Tuning

## 實驗問題與控制

從 `brandon/gpu-resident` commit `f1ccae3` 出發，保持 GPU-side CSR Snapshot 開啟，只將 resident alignment kernel 與其 CUB BlockScan 改為 `template<int BlockThreads>`，由獨立的 CMake cache 參數 `PARAPOA_ALIGN_THREADS` 指定 32、64、128、256、512。每個 alignment 仍使用一個 block；CSR 建立、Initialization、Packing、Fusion、Topological Sort、Consensus 等其他 kernels 仍用原先的 128 threads，DP recurrence、scoring、traceback tie-breaking 與 snapshot k 語意沒有改動。

固定 RTX 3090 GPU 0、2,000 windows、每 window 30 reads、500 bp、k=8、8 CPU threads、`taskset -c 0-7`、`OMP_WAIT_POLICY=PASSIVE`、`OMP_DYNAMIC=FALSE`、`OMP_PLACES=cores`、`OMP_PROC_BIND=close`，Release／sm86、`PARAPOA_PARALLEL_SCAN=ON`、`PARAPOA_GPU_CSR_SNAPSHOT=ON`、`PROFILE_STAGES=OFF`。所有 build 的其餘七項 Hybrid 優化 flags 相同。用 `PARAPOA_H_BUDGET_CELLS=2700000000` 固定 DP pool；各配置與 128 baseline 的 11 個 batch 在 window 邊界、task 數與 DP cells **逐筆一致**，總量為 25,436,188,654 DP cells。

每個候選配置先與 128 各 warm-up 一次，再交錯配對五次，順序逐對交換。正式計時不使用 Nsight；所有 speedup／slowdown 來自本次同場次 paired runs，不以歷史 `f1ccae3` 時間計算。五種配置皆通過 2,000-window k=8 `--check`，FASTA SHA-256 為 `7a4452f12bfef6990f1c5cfc4cb90ba77cb618d4e666040e1a5b24b48d1b9eb3`，graph statistics 一致；各 build 的完整 `ctest` 都是 **5/5 通過**。

![五種 block size 的 alignment 與 total runtime；柱為中位數，鬚為 min–max](gpu_block_tuning_plot.svg)

| Threads／alignment | Alignment 中位數 | 同組 128 中位數 | Paired alignment 時間比 | Total 中位數 | 同組 128 中位數 | Paired total 時間比 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 534.9 ms | 292.8 ms | **1.827×** | 699.0 ms | 460.9 ms | **1.507×** |
| 64 | 384.5 ms | 292.6 ms | **1.315×** | 556.3 ms | 464.2 ms | **1.205×** |
| **128** | **約 293–296 ms** | — | **1.000×** | **約 461–470 ms** | — | **1.000×** |
| 256 | 338.2 ms | 293.4 ms | **1.150×** | 507.3 ms | 463.8 ms | **1.100×** |
| 512 | 521.2 ms | 296.0 ms | **1.762×** | 685.2 ms | 470.1 ms | **1.479×** |

表中「時間比」為每對 `candidate / 128` 後取中位數，因此不必等於表中兩欄中位數之比；大於 1 表示較慢。五組的 CSR 建立中位數都約 2.6 ms，已計入 total。此工作負載的最佳配置是 **128 threads**，且與其餘四種配置的每一對 alignment 比較結果同方向。

## Nsight Compute：相同工作量的 launch

Nsight Compute 2023.2.2 另選各版 snapshot 第 3 輪的第一個 alignment launch：**5,376 alignments、2,698,375,175 DP cells**，只改 block size。每版主要計數器為 3-pass replay，指令數另一次取樣；driver 要求以 `sudo -n` 讀取 GPU counters。Replay 執行時間不與正式五對混算。NCU 原始讀取量在 256／512 版以 `Mbyte` 輸出，分析程式已依每欄單位換算成 bytes/cell。

| 指標 | 32 | 64 | **128** | 256 | 512 |
|---|---:|---:|---:|---:|---:|
| Registers／thread | 48 | 48 | **48** | 40 | 47 |
| Theoretical occupancy | 33.3% | 66.7% | **83.3%** | 100.0% | 66.7% |
| Achieved occupancy | 31.5% | 60.9% | **73.1%** | 84.5% | 55.5% |
| Eligible warps／scheduler／cycle | 0.334 | 0.714 | **1.625** | 2.174 | 1.591 |
| L2 hit rate | 76.3% | 77.4% | **94.9%** | 98.8% | 99.5% |
| DRAM read／DP cell | 3.536 B | 3.276 B | **0.592 B** | 0.133 B | 0.058 B |
| DRAM read + write／DP cell | 8.783 B | 8.317 B | **4.901 B** | 4.212 B | 4.067 B |
| Long scoreboard／issued instruction | 8.078 | 9.131 | **3.225** | 2.125 | 2.039 |
| Barrier／issued instruction | 0.394 | 0.996 | **2.425** | 3.496 | 2.332 |
| Warp instructions／DP cell | 3.401 | 3.689 | **4.007** | 4.787 | 6.181 |

**32／64 threads：** 一個 32-thread block 只有一個 warp；RTX 3090 每 SM 最多 16 blocks、48 warps，故即使 registers 足夠，32-thread 理論 occupancy 也僅 16/48 = 33.3%。64 threads 為 32/48 = 66.7%。實測 eligible warps 較少，L2 hit 下降、DRAM read/cell 大增且 long scoreboard 較高。約 500 bp 的 read 在 32-thread 版本每個 DP row 要分約 16 個 CUB scan tiles；64 版約 8 個；tile carry 與 row 間相依不能跨越。這些數據支持「平行度與 latency hiding 不足，且讀取區域性變差」是主要限制；單一 NCU launch 無法再把每種 DRAM 讀取精確歸給 graph 或 DP table。

**256 threads：** occupancy 與 eligible warps 都比 128 高，L2 與 DRAM read 也更好，卻仍慢約 15%。同工作量下 warp instructions/cell 從 4.007 增到 4.787（約 +19.5%），barrier 指標從 2.425 增到 3.496。較大的 block-wide scan／同步成本與指令工作量，是與時間退化一致的解釋；本次未做逐行指令歸因，不能說所有增量都來自 CUB。

**512 threads：** registers/thread 47，NCU 的 register 限制只容許每 SM 同駐兩個 512-thread blocks，因此理論 occupancy 回到 66.7%、實測 55.5%。Warp instructions/cell 增至 6.181（比 128 多約 54%），issue active 下降到 51.9%。雖然 L2 hit 最佳、DRAM read/cell 最少，額外指令與較低的 block residency 仍使時間大幅增加；這也說明只看 cache hit 或 occupancy 任一指標無法選最佳 block size。

## 對 one-warp-per-read 的含義

現有 **32 threads = 一個 warp、一個 block、一個 alignment**，在 2,000-window k=8 工作負載比 128 慢 1.827×。因此直接把目前的 one-block-per-alignment kernel 縮到一個 warp，並不適合。Proposal 若將多個 read warps 放入同一個 block、讓更多 warps 同時駐留並重用 graph，排程與同步形式已不同；本次沒有測量該架構，不能由此否定或宣稱其效益。進一步研究需先處理 32-thread 版的 residency、16 個 scan tiles 與較高 DRAM read/cell。

## 原始資料與重現

- [五配置 correctness CSV](gpu_block_tuning_correctness.csv)、[各 build 的 ctest 結果](gpu_block_tuning_ctest.csv)、[40 次正式 raw runs](gpu_block_tuning_paired_runs.csv)、[配對摘要](gpu_block_tuning_paired_summary.csv)、[440 筆 batch 邊界與 DP cells](gpu_block_tuning_batches.csv)、[圖表](gpu_block_tuning_plot.svg)。
- [NCU 指標摘要](gpu_block_tuning_ncu_summary.csv)；原始 main／instruction counters：[32](gpu_block_tuning_ncu_32_raw.csv)／[32 指令](gpu_block_tuning_ncu_32_extra_raw.csv)、[64](gpu_block_tuning_ncu_64_raw.csv)／[64 指令](gpu_block_tuning_ncu_64_extra_raw.csv)、[128](gpu_block_tuning_ncu_128_raw.csv)／[128 指令](gpu_block_tuning_ncu_128_extra_raw.csv)、[256](gpu_block_tuning_ncu_256_raw.csv)／[256 指令](gpu_block_tuning_ncu_256_extra_raw.csv)、[512](gpu_block_tuning_ncu_512_raw.csv)／[512 指令](gpu_block_tuning_ncu_512_extra_raw.csv)。完整 `.ncu-rep` 在本機忽略的 `data/profiles/gpu_block_tuning_*`。
- `python3 tools/bench_gpu_block_tuning.py` 重跑 correctness 與五對；`python3 tools/analyze_gpu_block_tuning.py` 從 raw CSV 重生 NCU 摘要與 SVG。五個 build 使用相同 CMake options，只改 `-DPARAPOA_ALIGN_THREADS=<32|64|128|256|512>`，並保持 `-DPARAPOA_GPU_CSR_SNAPSHOT=ON`。
