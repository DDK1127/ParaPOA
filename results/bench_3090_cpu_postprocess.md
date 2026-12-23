# RTX 3090：三項 CPU 資料處理平行化

## 問題與實作

先前 2,000-window 實驗顯示，GPU kernel 約 0.27 s，但 packing、consensus 與 unpacking 各占可觀的 CPU 時間。本次只改這三段；保留 Parallel Scan、CPU Window Parallelism、Dynamic Scheduling、Parallel Initialization，以及 GPU kernel 與 Fusion 演算法。

| 獨立 CMake flag | 方法 | 保持的順序與語意 |
|:--|:--|:--|
| `PARAPOA_PARALLEL_PACKING` | 先掃描 distinct graph 與 task 的大小，計算 node、predecessor、read、DP 與輸出 prefix offsets；預配置陣列後，平行填入各 graph／task 的互不重疊區段。 | graph ID 仍依首次出現順序；task、node 拓撲與 predecessor 順序不變。 |
| `PARAPOA_PARALLEL_CONSENSUS` | 跨 window 平行產生 consensus；每個 worker 用 thread-local `GraphStats`，結束後 reduction。 | 每個 window 的 consensus 與統計值不變。 |
| `PARAPOA_PARALLEL_UNPACKING` | 跨 alignment task 平行還原 traceback，每個 task 只寫自己的 alignment；worker 例外回傳主執行緒。 | task 與 alignment 內部配對順序不變。 |

## 固定條件與驗證

2,000 windows、500 bp、每 window 30 reads、`k=8`、GPU 0（RTX 3090）、8 CPU threads、`taskset -c 0-7`、`OMP_WAIT_POLICY=PASSIVE`、`OMP_DYNAMIC=FALSE`、`OMP_PLACES=cores`、`OMP_PROC_BIND=close`。五個 build 均為 Release、sm86、同一組 C++／CUDA 編譯器與 OpenMP host 選項；既有四項優化均開啟。正式測量 `PARAPOA_PROFILE_STAGES=OFF`。

每項單獨與本次 baseline 比較，最後比較三項全開。每組兩版各暖機一次，接著交錯五對，逐對反轉先後順序。`total` 是程式印出的處理時間，不含輸入載入與 FASTA 寫出。**下表 speedup 為五個「同對 baseline total ÷ 新版 total」的中位數**，未使用任何歷史 benchmark 時間。

40 次正式執行的輸入 SHA-256 全為 `083040e3fd32be3cd21ad34cdde0f7aa4c9f08ca24475e5181161b59e4003bfc`；輸出 FASTA SHA-256 全為 `7a4452f12bfef6990f1c5cfc4cb90ba77cb618d4e666040e1a5b24b48d1b9eb3`，與先前 final A/B 的輸出相同。每次均有 60,000 tasks、4 steps、9 GPU batches。五個正式 build 各通過 `unit`、`golden_cpu`、`golden_gpu`、`e2e`，合計 20/20；各版本另核對 graph statistics 均為 1286.8 nodes/window、101313 duplicate nodes（3.94%）。

## 正式配對結果

| 相對 baseline 開啟 | baseline／新版 total 各自中位數 (s) | 配對 total speedup | 新版 total 較快 | 目標階段配對節省中位數 |
|:--|--:|--:|--:|--:|
| Packing | 1.891／1.620 | **1.197×** | 5/5 | packing **0.209 s**（5/5） |
| Consensus + Stats | 1.782／1.553 | **1.147×** | 5/5 | consensus **0.250 s**（5/5） |
| Unpacking | 1.944／1.843 | **1.055×** | 4/5 | unpacking **0.136 s**（5/5） |
| 全開 | 1.873／1.342 | **1.441×** | 5/5 | packing **0.184 s**、consensus **0.265 s**、unpacking **0.122 s**（各 5/5） |

![五對 speedup 與各階段節省](bench_3090_cpu_postprocess.png)

三項都確實縮短各自的目標階段。Unpacking 的階段時間五對皆下降，但 total 只有四對改善，表示約 0.1 s 的整體收益仍會被其他 CPU 階段波動掩蓋；其逐對 total speedup 範圍為 0.936–1.287×。全開組五對皆改善，範圍為 1.304–1.681×。全開組的 fusion 配對節省中位數僅 0.004 s、toposort 為 −0.003 s、kernel 為 −0.004 s；本次加速主要來自三個目標 CPU 階段，並非 GPU kernel。不同組 baseline 中位數會變動，且各階段中位差不可直接相加推算 total 差或 speedup。

## 細計時診斷（不計算 speedup）

另編譯 `PROFILE_STAGES=ON`，每版暖機後量三次；只用來檢查時間花在哪裡，**不與正式 OFF 數字混算**。

| 版本 | packing 中位數 (s) | graph packing 子項 (s) | read packing 子項 (s) | consensus wall (s) | unpacking (s) |
|:--|--:|--:|--:|--:|--:|
| Baseline | 0.333 | 0.293 | 0.024 | 0.394 | 0.184 |
| Packing | 0.130 | 0.123 | 0.002 | 0.362 | 0.210 |
| Consensus + Stats | 0.437 | 0.391 | 0.028 | 0.051 | 0.222 |
| Unpacking | 0.370 | 0.333 | 0.022 | 0.306 | 0.062 |
| 全開 | 0.145 | 0.139 | 0.002 | 0.051 | 0.056 |

Baseline 的 packing 以 graph packing 為主；兩次掃描、offset 與預配置後，該子項由 0.293 s 降至 0.123 s。Consensus 全開時 wall time 0.051 s，但各 worker 的 consensus generation 與 graph statistics 計時總和中位數約為 0.317 與 0.086 s；這是重疊執行的 worker 時間，**不能再加到 wall time**。診斷各版未交錯配對，表中非目標階段差異不能直接歸因於某個 flag。

在這個唯一測試的規模與環境中，全開版本的正式 median fusion 約 0.388 s、kernel 約 0.274 s；三個新 CPU 階段已顯著縮短。此次不推論其他 window 數量的效益，也不修改 Fusion 或 GPU kernel。

## 原始資料與重現

[正式 OFF raw CSV](bench_3090_cpu_postprocess_runs.csv)保留逐對順序、各階段時間、輸入／輸出 SHA、環境與 process wall；[ON 診斷 raw CSV](bench_3090_cpu_postprocess_diagnostic_runs.csv)保留細項時間。[圖表 PDF](bench_3090_cpu_postprocess.pdf)可列印。現有 `parapoa` 環境下執行：

```sh
python3 tools/bench_cpu_postprocess.py --phase build
python3 tools/bench_cpu_postprocess.py --phase test
python3 tools/bench_cpu_postprocess.py --phase bench --repeats 5
python3 tools/bench_cpu_postprocess.py --phase build-profile
python3 tools/bench_cpu_postprocess.py --phase profile --repeats 3
/usr/bin/python3 tools/plot_cpu_postprocess.py
```
