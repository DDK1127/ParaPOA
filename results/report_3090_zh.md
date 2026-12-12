# ParaPOA 在 RTX 3090 上的視窗規模與 DP 瓶頸實驗紀錄

> 本文記錄截至本次 `brandon/dev` 紀錄點的實驗。原始數字、逐次執行結果與英文技術紀錄列在文末；表中的不同量測階段不能混成同一組計時。

## 1. 研究動機與問題

[原 proposal](../proposal/main.tex) 的核心是 snapshot-parallel POA：每個 window 的讀序列以 `k` 條為一組，同組讀序列對同一版 graph 同時做 DP alignment，再依序融合。`k=1` 是逐條處理；增大 `k` 可減少每個 window 的相依步數，但同組讀序列看不到彼此新增的 graph 節點，可能改變 consensus。Proposal 同時列出跨 window 排程、同次 alignment 內的平行 DP、跨 read 平行化及其他加速方向。

本次把期末報告的主題收斂成一條可驗證的問題鏈：**window 數量改變時，`k` 的加速為何不同？在大量 window 已提供足夠 GPU 工作後，真正卡住單次 alignment 的是什麼？** 原有 A6000 數據已提示這個差異：`few-windows`（50 個 window、每個 200 reads）從 `k=1` 到 `k=8` 的 GPU DP 計時約快 7.3 倍；`many-windows`（2,000 個 window、每個 30 reads）只有約 1.1 倍。這表示「`k` 倍平行度就有 `k` 倍加速」不是無條件成立。Proposal 提及的 row 內 prefix scan 恰好是一個可以單獨控制、用來檢驗瓶頸的實驗變因。

必須分清楚目前程式與 proposal 的設計圖：現有 GPU kernel 執行 alignment，packing、graph fusion、topological sort 等階段仍在 CPU；因此本報告討論的是**現有實作**的速度，不能把 proposal 中尚未實作的 GPU work queue、GPU fusion、banded DP、16-bit score 等當作已完成的成果。CPU 基準也只是本專案的單執行緒版本，不能當成多執行緒 CPU 或其他 POA 套件的比較。

## 2. 實驗環境、資料與計時定義

- 原始程式起點：`d05032de3e5dd19aeb442b1e05ff1233755f2c33`；實驗與改動位於 `brandon/dev`。
- 主機：兩顆 Intel Xeon E5-2620 v4、Ubuntu 24.04.2；GPU 0 為 GeForce RTX 3090（24 GiB），driver 535.183.01。
- 工具：`parapoa` Conda 環境、CUDA Toolkit 12.2.2、Release build、CUDA 架構 86；Nsight Systems 2023.2.3、Nsight Compute 2023.2.2。專案在原 A6000 環境使用 CUDA 12.4；3090 使用相容的本機工具鏈重新編譯。
- 資料：`tools/simulate.py` 產生的 500 bp 模擬資料，通常每個 window 30 reads、seed 21、預設錯誤率；測量 100、200、300、500、2,000 個 window。2,000-window 資料與既有 `many-windows` 重現實驗相同。每組輸入 SHA-256 記於 CSV。
- 一般 benchmark 的 `total` 是程式回報的計時，排除讀檔與寫檔。`kernel` 是 CPU 端從發出 CUDA kernel 到 `cudaDeviceSynchronize()` 返回、跨 GPU batch 加總的階段時間，**不是 profiler 直接量到的 GPU kernel 執行時間**。各階段取個別中位數，故不必精確加總成 `total`。
- Nsight Systems（`nsys`）追蹤實際 GPU kernel 的時間、啟動次數及相鄰 kernel 的間隔。Nsight Compute（`ncu`）針對選定的一次 kernel launch 取得 occupancy、warp 排程與 stall 等硬體計數器；它會 replay kernel，故被 profile 的程式總時間不能直接拿來和一般 benchmark 比。

## 3. 先確認原本結果能在 3090 重現

先用既有 `tools/bench.py` 在 2,000-window 資料上重跑 CPU 與 GPU，避免後續分析建立在錯誤的環境或輸出上。GPU `k=1` 的 FASTA 與 CPU `k=1` **逐位元組相同**；各組 identity 與 duplicate-node 百分比亦和原 A6000 表格一致。下表為 3090 主機的量測；CPU `align` 與 GPU `kernel` 涵蓋不同程式路徑，跨 CPU/GPU 只宜用 `total` 比較完整運行時間。

| 實作 | `k` | `total`（秒） | CPU align／GPU kernel（秒） | 對模擬真值的 identity |
|:--|--:|--:|--:|--:|
| CPU | 1 | 47.425 | 44.162 | 99.817% |
| RTX 3090 | 1 | 10.978 | 1.875 | 99.817% |
| RTX 3090 | 2 | 8.019 | 1.590 | 99.815% |
| RTX 3090 | 4 | 6.041 | 1.568 | 99.815% |
| RTX 3090 | 8 | 5.155 | 1.491 | 99.811% |

這張重現表與下節 window sweep 是不同次執行；例如同為 2,000-window、`k=8`，兩次的 `total` 分別是 5.155 與 4.562 秒，不應拿來計算同組加速。原始數字見 [重現 CSV](bench_3090_many.csv)；原 A6000 數字見 [既有結果表](README.md)。

## 4. `k × window` 基準測試：先找出需要解釋的現象

每個 window 數量先 warm-up 一次，再對 `k=1,2,4,8` 各測三次，輪換 `k` 的執行順序；表內是**未開 profiler** 的三次中位數。加速比皆為相同 window 數下 `k=1` 時間除以 `k=8` 時間。

| Windows | `total`：`k=1→8`（秒） | `total` 加速 | 程式 `kernel`：`k=1→8`（秒） | `kernel` 加速 |
|--:|:--|--:|:--|--:|
| 100 | 0.901 → 0.250 | 3.60× | 0.517 → 0.080 | 6.46× |
| 200 | 1.281 → 0.478 | 2.68× | 0.509 → 0.157 | 3.24× |
| 300 | 1.826 → 0.786 | 2.32× | 0.520 → 0.234 | 2.22× |
| 500 | 2.590 → 1.212 | 2.14× | 0.566 → 0.370 | 1.53× |
| 2,000 | 10.420 → 4.562 | 2.28× | 1.865 → 1.521 | 1.23× |

![未開 profiler 的總時間與 kernel 階段加速比](bench_3090_speedup.png)

圖的數字全部取自一般 benchmark，並非 Nsight 的另一次追蹤。200/300-window 的完整時間、所有 `k` 值，以及原始逐次量測，見 [100/500/2,000 摘要](bench_3090_window_sweep.csv)、[200/300 摘要](bench_3090_transition.csv)與[英文詳細紀錄](bench_3090_window_sweep.md)。[PDF 圖](bench_3090_speedup.pdf)可直接放入報告。

**初步解釋。** 在 100 個 window 時，`k` 增加讓同一輪 GPU launch 的 read 任務從 100 個 block 增到 800 個；在 500 個 window 時則從 500 增到 4,000 個，跨 window 原本就已有較多平行工作。`k=8` 將每個 window 的演算法輪數從 30 降到 4，但所有 reads 仍要 alignment 一次：2,000-window 的兩種設定都處理 60,000 條 reads。Nsight 追蹤中的 DP cell 數量從 `k=1` 的約 268 億降到 `k=8` 的約 254 億，只少約 5%，並非工作量變成八分之一。因此「`k` 加倍，時間理當減半」缺少工作量與硬體飽和條件。

**避免誤讀兩個看似反常的點。** 原三次量測在 500 windows 得到 `k=1` 0.566 秒、`k=2` 0.568 秒，差 0.002 秒不足以說明 `k=2` 真的較慢。另做十次交錯量測後，兩者中位數為 0.6105 與 0.5835 秒，約 1.05×，支持「幾乎持平」而非有意義的變慢。原三次量測的 `total` 在 2,000 windows 比 500 windows 多一點加速（2.28× 對 2.14×），但 300/500/2,000 windows 的十次檢查得到 `kernel` 加速 2.25×／1.53×／1.26×，而 `total` 的 500 與 2,000 windows 排序反轉（2.37×／2.32×）。因此可信的趨勢是 **GPU kernel 階段的 `k` 效益隨 window 增加而下降**；不能主張某個精確的臨界 window 數，也不能對 500 與 2,000 的總加速差作強結論。

2,000-window、`k=8` **有量到**，包括一般基準測試與 Nsight Systems。先前欠缺的是 Nsight Compute 的「單次選定 kernel」剖析，後續已補做。由於 DP table 的 GPU 記憶體預算，`k=8` 的四個演算法輪次被拆成九個 GPU batches；`k=4` 則是十一個。這也表示演算法輪數不能直接視為 launch 次數。

## 5. Nsight：occupancy 提供線索，但沒有解釋完畢

Nsight Systems 各設定另追蹤一次。它量到的是 GPU 上所有 alignment kernel 的執行時間加總，與上節程式自行回報的 `kernel` 階段相近，但時間值屬於**不同次實驗**，不得交叉相除。

| Windows | 一般 benchmark `kernel` 加速 | Nsight Systems GPU kernel 加速 | Nsight GPU kernel：`k=1→8`（秒） |
|--:|--:|--:|:--|
| 100 | 6.46× | 5.81× | 0.527 → 0.091 |
| 500 | 1.53× | 1.60× | 0.616 → 0.385 |
| 2,000 | 1.23× | 1.27× | 1.886 → 1.479 |

兩種計時的**趨勢**一致，支持效益縮小發生在 GPU 運算本身，而不只是 CPU 端 launch API 的表面誤差。Nsight Compute 接著針對各設定選取一次 `AlignKernel` launch：100-window `k=1→8` 的 achieved occupancy 為 9.95%→76.61%；500-window 為 47.20%→79.41%；2,000-window 為 71.92%→80.26%。這支持「window 越多，原先已有越多 block 可填滿 GPU」的初步說法，但 occupancy 只表示有多少 warp **駐留**，不表示它們能持續發出指令；也不能由單次 launch duration 算整個程式的加速。

深入取得 scheduler 與 warp-state 計數器後，發現高 occupancy 下仍大量等待：

| 選定 kernel | Achieved occupancy | Scheduler 無 eligible warp 的週期 | Barrier / 指令間隔 | 活躍 threads / warp | DRAM 吞吐率 |
|:--|--:|--:|--:|--:|--:|
| 500 windows，`k=8` | 79.04% | 79.22% | 31.46 / 45.80 = 68.7% | 9.99 / 32 | 7.82% |
| 2,000 windows，`k=1` | 71.85% | 80.83% | 30.54 / 44.78 = 68.2% | 10.25 / 32 | 7.07% |
| 2,000 windows，`k=8` | 80.26% | 79.17% | 31.60 / 46.28 = 68.3% | 10.33 / 32 | 8.59% |

`eligible warp` 是當下可被 scheduler 選來發指令的 warp；因此 **「有很多 warp 在 GPU 上」與「很多 warp 正在有效運算」是兩回事**。Barrier 比例是 warp 在已發指令之間的等待週期占比，**不是 68% 的程式牆鐘時間可以直接省去**。低 DRAM 吞吐率亦不支持「外部 DRAM 頻寬已滿」作為這幾個 kernel 的主要解釋。

再看 500-window、`k=8` 的 source-level profiling，2,523,426 個 barrier-stall 樣本中，有 2,502,278 個（99.2%）落在每個 DP row 的**第二次 `__syncthreads()` 之後**。在此之前，128 個 threads 平行算前驅 row 的分數，接著只有 thread 0 逐欄計算 left-move running maximum，整個 block 在第二道 barrier 等它。舊版原始碼的對應行是 94；加入條件式 scan 後行號已移動，應依 [source 樣本與 SASS 位址](ncu_3090_w500_k8_barrier_source.csv)定位。這把「使用率不足」細化為可實驗檢驗的假說：**單一 thread 的 DP row 掃描及等待它的同步，是大量 windows 下仍存在的主要可改善 GPU 瓶頸。**

## 6. 控制變因：把 serial left-move 改成 parallel prefix scan

原本每欄的轉移可寫為 `H[j] = max(raw[j], H[j-1] + g)`，其中 `raw[j]` 是前驅 row 給的最大分數，`g` 是 gap 分數。等價改寫為 `H[j] = j*g + max_{0≤i≤j}(raw[i] - i*g)`；括號內是 inclusive prefix maximum。實驗版使用 CUDA CUB `BlockScan`，每次由 128 threads 處理一個 tile，再用 carry 接上前一個 tile。CMake 選項 `PARAPOA_PARALLEL_SCAN=ON` 啟用此版；預設 `OFF` 保留原 kernel，讓 A/B 只改 left-move 階段。兩版使用相同資料、graph fusion、traceback 與記憶體分批方式。

兩版各通過 4/4 個 CTest 案例。A/B 針對 500/2,000 windows 與 `k=1/8` 各測五組交錯配對，共 20 組配對、40 次執行，所有配對的 baseline 與 scan FASTA 逐位元組相同。表中的時間是各版本五次中位數；加速比則是**五組同次配對比值的中位數**，所以不要求精確等於兩個時間中位數相除。

| Windows | `k` | 程式 `kernel` baseline → scan（秒） | 配對加速 | `total` baseline → scan（秒） | 配對加速 | GPU batches |
|--:|--:|:--|--:|:--|--:|--:|
| 500 | 1 | 0.616 → 0.112 | 5.50× | 2.588 → 2.065 | 1.25× | 30 |
| 500 | 8 | 0.370 → 0.067 | 5.52× | 1.156 → 0.819 | 1.38× | 4 |
| 2,000 | 1 | 1.859 → 0.325 | 5.70× | 10.050 → 8.679 | 1.18× | 30 |
| 2,000 | 8 | 1.486 → 0.275 | 5.42× | 4.461 → 3.191 | 1.39× | 9 |

Nsight Systems 對 `k=8` 另做的一次 A/B 追蹤也看到實際 GPU kernel 時間下降：500 windows 為 0.387→0.069 秒（5.59×），2,000 windows 為 1.505→0.276 秒（5.45×）；兩版本的 launch 數和每次 launch 的 block 數相同。特別是 2,000-window 的九個 batches 沒變，故差異不是少執行了工作批次。

Nsight Compute 對相應的 `k=8` launch 所見變化如下；它仍是**單一選定 launch 的計數器**，而非整個運行的平均：

| Windows | 版本 | Occupancy | 無 eligible warp 週期 | Barrier / 指令間隔 | 活躍 threads / warp | DRAM 吞吐率 |
|--:|:--|--:|--:|:--|--:|--:|
| 500 | baseline | 79.04% | 79.22% | 31.46 / 45.80 = 68.7% | 9.99 | 7.82% |
| 500 | scan | 71.01% | 38.21% | 2.41 / 13.96 = 17.3% | 30.40 | 37.03% |
| 2,000 | baseline | 80.26% | 79.17% | 31.60 / 46.28 = 68.3% | 10.33 | 8.59% |
| 2,000 | scan | 74.06% | 37.31% | 2.42 / 14.27 = 17.0% | 30.59 | 39.52% |

Scan 版每 thread 的 register 從 46 升到 48，occupancy 稍降，但可發指令的 warp 變多、barrier 等待大幅下降，且實際 GPU kernel 快約 5.5 倍。這組對照比單看 occupancy 更直接地支持上述瓶頸假說。DRAM 吞吐率升高表示資料處理速度提高；**不能只靠這個百分比就宣稱 DRAM 成了新瓶頸**。

## 7. 為何 kernel 快 5 倍，整體只有約 1.2–1.4 倍？

CPU 端 packing、fusion、topological sort 並未因 scan 而改寫；當 GPU alignment 變快，這些階段自然占更大比例。以 2,000 windows、`k=8` 的 scan 版為例，fusion 中位數 1.541 秒，程式 `kernel` 僅 0.275 秒；fusion 已是最大的單一階段。`k=1` 時則有更多輪 CPU packing 與 topological sort。這符合 Amdahl 定律的基本限制：加速程式的一部分，整體上限受其他部分制約。它也說明「GPU kernel 加速」、「程式 `kernel` 階段加速」與「端到端 `total` 加速」必須分開報告。

下一步若有時間，可針對多個獨立 window 的 CPU fusion／graph 更新做更細的計時與平行化評估；但本次期末報告已有完整且可重現的主軸：**由 `k × window` 異常趨勢提出問題，透過 Nsight 定位等待位置，再以單一 kernel 改動和配對 A/B 驗證瓶頸。**

## 8. 限制與重現方式

這些數字來自同一台共用伺服器的不同時段；跨時段絕對秒數會漂移，因此只在同一次掃描或配對組內計算加速。100/200/300/500/2,000-window 都是模擬輸入，尚未推論到真實 ONT 資料或其他 GPU。Nsight Systems 的代表性設定各追蹤一次、Nsight Compute 各取選定 launch；硬體計數器用來診斷機制，不能當作全程統計。20 組 A/B 的 FASTA 相同支持這些輸入上的結果一致性，但不是對所有 graph／score 情況的形式化等價證明。Scan 版是為驗證瓶頸的實驗選項，預設建置仍是原 kernel。

從 repo 根目錄進入既有 `parapoa` 環境後，可重建兩個版本並執行配對實驗：

```sh
conda activate parapoa
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPARAPOA_CUDA_ARCHS=86 -DPARAPOA_PARALLEL_SCAN=OFF
cmake --build build -j 8
ctest --test-dir build --output-on-failure

cmake -S . -B build_scan -DCMAKE_BUILD_TYPE=Release -DPARAPOA_CUDA_ARCHS=86 -DPARAPOA_PARALLEL_SCAN=ON
cmake --build build_scan -j 8
ctest --test-dir build_scan --output-on-failure

CUDA_VISIBLE_DEVICES=0 python3 tools/bench_scan_experiment.py --windows 500,2000 --ks 1,8 --repeats 5
```

此主機實際編譯時另以 `CMAKE_CUDA_COMPILER`、`CMAKE_CUDA_HOST_COMPILER`、`CMAKE_CXX_COMPILER` 指定 Conda CUDA 12.2 與 GCC 12；在別的主機需依安裝路徑調整。`ncu` 在這台主機取 GPU 性能計數器時需要 `sudo` 權限。原始 `.nsys-rep`／`.ncu-rep` 留在本機且被 `.gitignore` 排除；**推送到 GitHub 的是可查核的 CSV 摘要、逐次 benchmark、圖、程式與本報告**。

### 證據索引

| 問題 | 資料與方法 |
|:--|:--|
| 3090 重現原表 | [重現 CSV](bench_3090_many.csv)、[原 A6000 表](README.md) |
| `k × window` 一般基準測試 | [摘要與 Nsight 詳細紀錄](bench_3090_window_sweep.md)、[逐次執行](bench_3090_window_sweep_runs.csv)、[過渡 window 逐次執行](bench_3090_transition_runs.csv) |
| 500-window `k=2` 與關鍵點複測 | [500-window 十次摘要](bench_3090_w500_k1_k2_verify.csv)、[300/500/2,000 十次摘要](bench_3090_keypoints_verify.csv) |
| GPU kernel 追蹤與等待位置 | [Nsight Systems 摘要](nsys_3090_window_transition.csv)、[Nsight Compute warp stalls](ncu_3090_warp_stalls.csv)、[source 樣本](ncu_3090_w500_k8_barrier_source.csv) |
| Parallel scan A/B | [英文實驗方法](bench_3090_scan_experiment.md)、[配對摘要](bench_3090_scan_ab.csv)、[40 次逐次執行](bench_3090_scan_ab_runs.csv)、[Nsight Systems A/B](nsys_3090_scan_ab.csv)、[Nsight Compute A/B](ncu_3090_scan_ab.csv) |
