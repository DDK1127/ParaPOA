# RTX 3090：`PROFILE_STAGES` 是否造成 2,000-window CPU 變慢？

## 先釐清兩份舊資料

前次[原版／最終版直接 A/B](bench_3090_final_ab_runs.csv)的最終版中位數為 `total 2.340 s`、`fuse 0.421 s`、`toposort 0.132 s`、`kernel 0.273 s`（六次）。後次[window scaling 細計時](bench_3090_window_scaling_profile_runs.csv)在 2,000 windows 的中位數為 `3.350 / 1.222 / 0.282 / 0.277 s`（五次）。差額依序約 `+1.010 / +0.801 / +0.150 / +0.004 s`。`fuse` **已包含** `initgraph`；後次 `initgraph` 中位數 0.306 s、`readfuse` 0.902 s，兩個子項中位數相加約 1.208 s，與 `fuse` 中位數 1.222 s 不必相等。不能再把 init 加到 fuse 上。

兩份腳本都讀同一份 500-bp、每 window 30 reads、seed 21 的 2,000-window 輸入，SHA-256 `083040e3fd32be3cd21ad34cdde0f7aa4c9f08ca24475e5181161b59e4003bfc`；兩者均用 GPU 0、`k=8`、`OMP_NUM_THREADS=8`、`OMP_DYNAMIC=FALSE`、`OMP_PLACES=cores`、`OMP_PROC_BIND=close`。CMake cache 中 Release、sm86、C++／CUDA 編譯器及四項優化開關相同，唯一相關旗標差異是 `PARAPOA_PROFILE_STAGES=OFF/ON`。**兩份腳本都未固定 CPU affinity，也未設定或記錄繼承的 `OMP_WAIT_POLICY`**；舊執行當時的實際 CPU 放置、頻率與共用主機負載無紀錄。

舊 A/B 與本次實驗也跨越 profiling 程式碼加入的 commit；目前 OFF／ON 兩個 build 使用相同的現行原始碼，舊 A/B 的執行檔則不能視為逐位元組相同。差異主要是受編譯旗標控制的細計時，另有一處 read packing 敘述順序移動；因此歷史差額也不能當成嚴格控制 source 版本的 A/B。

量測流程也不同：直接 A/B 暖機後交錯量六對 OFF 與原版；window scaling 腳本依序處理 100、500、2,000 windows，每個規模只跑**一次 OFF 參考**、暖機一次 ON，然後量五次 ON，並未在五次間交錯量 OFF。更關鍵的是，後者在 2,000 windows 的那**一次 OFF 參考已是 2.961 s**，比前次 A/B 的 OFF 中位數 2.340 s 慢 **0.621 s**。因此 +1.010 s 差距有相當部分在開細計時之前就存在；餘下 `3.350−2.961=0.389 s` 也不是配對差，不能稱為 profiling overhead。

## 同場次 ON／OFF 配對

固定上述輸入、GPU 與編譯設定，每個條件先各暖機一次，然後交錯 ON／OFF 各五對，奇偶輪反轉順序。三個條件分別是：

1. `script_like`：不另加 `taskset`，`OMP_WAIT_POLICY` 未設定，最接近舊腳本的設定。
2. `socket0_script`：兩版都 `taskset -c 0-7`，等待策略仍未設定。
3. `socket0_passive`：兩版都 `taskset -c 0-7`，明設 `OMP_WAIT_POLICY=PASSIVE`。

每對兩版使用完全相同的 affinity、OpenMP 環境與 GPU。三十次正式輸出的 FASTA SHA-256 全相同；皆為 60,000 tasks、9 GPU batches、4 steps。下表是同對 **ON－OFF** 的時間中位數，括號為五對中 ON 較慢的次數。秒數四捨五入至毫秒；小值不代表零開銷。

| 條件 | OFF／ON total 中位數 (s) | 配對 total | 配對 fuse（含 init） | 配對 initgraph | 配對 toposort | 配對 kernel |
|:--|:--|--:|--:|--:|--:|--:|
| Script-like | 1.777／1.788 | **+0.006 (3/5)** | −0.004 (2/5) | ±0.000 (2/5) | −0.002 (0/5) | −0.001 (1/5) |
| Socket 0, wait unset | 1.789／1.869 | **+0.085 (5/5)** | +0.037 (4/5) | ±0.000 (2/5) | +0.001 (3/5) | +0.003 (4/5) |
| Socket 0, PASSIVE | 2.274／2.253 | **−0.021 (2/5)** | +0.045 (4/5) | +0.036 (4/5) | +0.001 (3/5) | ±0.000 (2/5) |

| 條件 | 配對 pack | 配對 consensus | 配對 process wall | Total 五對差值範圍 |
|:--|--:|--:|--:|:--|
| Script-like | +0.010 s (5/5) | −0.002 s (1/5) | −0.007 s (1/5) | −0.007～+0.026 s |
| Socket 0, wait unset | +0.075 s (4/5) | +0.015 s (4/5) | +0.139 s (5/5) | +0.024～+0.596 s |
| Socket 0, PASSIVE | −0.006 s (2/5) | −0.034 s (2/5) | −0.063 s (2/5) | −0.448～+0.533 s |

![逐對差值及舊報告間差額](bench_3090_profile_overhead.png)

**可確認的 profiling 成本**：最接近舊腳本設定的配對中，packing ON 較慢 6–25 ms（5/5），配對中位數 +10 ms。原始碼在 60,000 個 packing tasks 中加入多次 `Clock::now()`／`Since()`，與此量級相符；它還在每 window 的 consensus 與每 batch 的 VRAM 取樣加計時。此條件的 total 中位配對差僅 +6 ms，fusion、toposort、kernel 均沒有系統性增加。固定 node 0 後差值變得較不穩定，尤其 total 的單對差可達 +0.596 或 −0.448 s；不能把某一個慢值當成固定的 profiling 成本。

**對舊 +1.010 s 差距的解釋界線**：同場次配對沒有重現 `fuse +0.801 s` 或 `toposort +0.150 s`；source code 也未在這兩段的每項工作中新增計時。舊 profiling 流程中的 OFF 參考已慢 0.621 s，加上當時未固定／記錄 CPU 放置與主機條件，足以判定「直接把兩次報告差額歸因於 `PROFILE_STAGES=ON`」不成立。**無法從保存的資料唯一追溯舊場次的實際原因**；CPU 頻率、NUMA 放置、其他主機工作等是待驗證因素，不能由 GPU kernel 幾乎不變就選定其中一個。現有[CPU affinity／NUMA 實驗](bench_3090_cpu_regression.md)證明 CPU 放置會改變時間，但不是那兩次舊執行的回溯紀錄。此次未修改 POA 演算法或加入優化。

## 重現與資料

沿用既有 `parapoa` 環境與兩個 build。後者只多 `-DPARAPOA_PROFILE_STAGES=ON`，其餘 CMake 設定相同。執行：

```sh
python3 tools/bench_profile_overhead.py --repeats 5 \
  --conditions script_like,socket0_passive
python3 tools/bench_profile_overhead.py --repeats 5 \
  --conditions socket0_script \
  --out results/bench_3090_profile_overhead_socket0_script_runs.csv
/usr/bin/python3 tools/plot_profile_overhead.py
```

原始資料是[script-like 與 socket0 PASSIVE](bench_3090_profile_overhead_runs.csv)、[socket0 wait unset](bench_3090_profile_overhead_socket0_script_runs.csv)，圖的 [PDF](bench_3090_profile_overhead.pdf) 也可列印。CSV 保留每次的階段時間、批次數、配對順序、輸入／輸出 SHA-256、affinity 與 OpenMP 設定。
