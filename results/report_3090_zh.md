# ParaPOA 在 RTX 3090 的平行化與瓶頸分析

## 問題與方法

[Proposal](../proposal/main.tex) 的 snapshot-parallel POA 讓同一個 window 的 `k` 條 reads 同時對齊到一份 graph 快照，再依序融合。原 A6000 實驗顯示：`k=1→8` 在 50 windows、每窗 200 reads 的 GPU alignment 快 7.3×，在 2,000 windows、每窗 30 reads 卻只有 1.1×。本研究用 RTX 3090 回答兩個問題：**為什麼 windows 增加後，`k` 的 GPU 效益變小？定位瓶頸後，整個程式能改善多少？**

使用 Release／sm86、CUDA 12.2.2、雙 Xeon E5-2620 v4；輸入為模擬的 500 bp windows、每窗 30 reads、seed 21。`total` 是程式計時，排除讀檔與寫檔；`kernel` 是 CPU 從 GPU kernel launch 前計到同步返回，包含等待時間。Nsight Systems (`nsys`) 追蹤 GPU 執行時間；Nsight Compute (`ncu`) 量一次選定 launch 的硬體指標。三者口徑不同，各場次的時間與加速比也不混算。詳細設定與原始數字見[基準測試](bench_3090_window_sweep.md)。

## 一、`k × windows`：加速未呈線性

未開 profiler，每組量三次取中位數。下表比較**相同 window 數**的 `k=1→8`；圖中另含 `k=2/4`。

| Windows | 程式 `kernel` 加速 | `total` 加速 |
|--:|--:|--:|
| 100 | 6.46× | 3.60× |
| 500 | 1.53× | 2.14× |
| 2,000 | 1.23× | 2.28× |

![一般基準測試：k 增加時的加速比](bench_3090_speedup.png)

`k` 減少的是同一 window 內的**相依輪數**，不會把所有 read alignment 工作除以 `k`。2,000 windows 的 `k=1/8` 都處理 60,000 reads，DP cells 分別約 268／254 億，只少約 5%；大量獨立 windows 也已提供 GPU 平行工作。因此不能預期 `k` 翻倍就使整體時間減半。500 windows 的 `k=2` kernel 在原三次量測與 `k=1` 幾乎相同；另做十次交錯量測仍只有約 1.05×，不足以主張明顯差異。`total` 的 500 與 2,000 windows 加速排序在複測時反轉，不能據此推定精確的飽和門檻。GPU `k=1` 的 FASTA 與 CPU 一致；2,000 windows 的 `k=1→8` identity 為 99.817%→99.811%。

## 二、GPU kernel：不是只有 occupancy 不足

在 2,000 windows、`k=8` 的 `ncu` 選定 launch，平均 occupancy 為 80.26%，但 scheduler 約 79.17% 的週期沒有可發指令的 warp；barrier stall 約占兩次已發指令間隔的 68.3%。**Warp 已駐留不代表正在運算。** Source profiling 在 500 windows、`k=8` 顯示，99.2% 的 barrier-stall 樣本落在 DP row 第二次同步之後：128 個 threads 算完前驅分數，thread 0 再逐欄算 left-move running maximum，其餘 threads 等待。這提供了比「GPU 使用率不足」更具體、可修改的瓶頸；上述百分比的分母不同，不能相乘或直接當作可省時間。

依遞推式 `H[j] = max(raw[j], H[j-1]+g)`，改寫為 `H[j] = j*g + max_{i≤j}(raw[i]-i*g)`，以 CUB `BlockScan` 平行計算 prefix maximum。2,000 windows、`k=8` 的五組交錯 A/B 中，程式 `kernel` 中位數 **1.486→0.275 秒**，配對加速 **5.42×**；`total` **4.461→3.191 秒**，配對加速 **1.39×**，FASTA 全部一致。另一次 `ncu` 選定 launch 的無 eligible warp 週期降至 37.31%，barrier stall 比例降至 17.0%；雖然 occupancy 降至 74.06%，kernel 仍大幅加速。這支持串行 row scan 是原 kernel 的主要可改善瓶頸。[Scan 實驗與 Nsight 數據](bench_3090_scan_experiment.md)

## 三、瓶頸轉到 CPU：跨 window 平行化

Scan 後，2,000 windows、`k=8` 的 CPU fusion 約 1.54 秒，已大於 GPU `kernel` 的 0.275 秒。各 window 的 graph 獨立，因此平行處理不同 window 的 fusion 與排序，保留同一 window 內的 read 順序。五組交錯 A/B：8 個 CPU threads 使 `total` **3.157→1.802 秒**（配對 **1.75×**），fusion **1.526→0.557 秒**，topological sort **0.460→0.089 秒**；GPU kernel 約 0.27 秒，輸出 FASTA 一致。[CPU window 實驗](bench_3090_cpu_windows.md)

Fusion 未隨 8 threads 線性縮短。量測發現 static 排程的工作分配效率約 81.6%，且初始 graph 建立仍有約 0.22 秒串行工作。改用 dynamic 排程（chunk 1），分配效率約 99.8%；同場次 `total` 配對加速 **1.071×**。再平行建立各 window 的初始 graph，初始化 **0.228→0.056 秒**，另一場次的 `total` 配對加速 **1.088×**。這兩項改善分別有獨立 A/B，不能把比值相乘當作整體結果。[排程實驗](bench_3090_cpu_scaling.md)／[初始化實驗](bench_3090_cpu_init.md)

## 四、原版對最終版：同場次直接比較

固定 2,000 windows、`k=8`、GPU 0、8 CPU threads。原版關閉四項優化；最終版開啟 GPU scan、CPU window 平行化、dynamic 排程與平行初始化。兩版各暖機一次，做六輪交錯且反轉順序的 A/B；每輪 FASTA 的 SHA-256 相同。下表時間為各版六次中位數，**2.46× 是六組同輪 `total` 比值的中位數**，不是兩欄中位數相除。

| 指標 | 原版 | 最終版 |
|:--|--:|--:|
| `total` | 5.847 s | 2.340 s |
| GPU `kernel` | 1.474 s | 0.273 s |
| CPU fusion | 2.348 s | 0.421 s |
| CPU topological sort | 0.605 s | 0.132 s |
| CPU packing | 0.499 s | 0.575 s |
| CPU consensus | 0.388 s | 0.471 s |

![六組原版與最終版配對執行，以及同場次階段時間](bench_3090_final_ab.png)

圖左每個點是一輪配對執行；圖右各階段分別取中位數，階段時間可能互相包含，不能加總。Packing 與 consensus 沒有改善，後續若繼續研究，應先針對這些階段及 CPU worker 開銷做獨立量測。8 threads 的 fusion worker CPU 時間總和（2.185 CPU-s）高於 1 thread（1.434 CPU-s），原因尚未定位，不能單憑此數據歸因於排程、記憶體或配置器。

## 結論與重現

研究從 `k` 加速隨 windows 增加而下降出發，透過 `ncu` 定位到 kernel 內的串行 row scan；scan 解決後，量測指出 CPU fusion／排序成為主要限制，因而依序測試跨 window 平行化、dynamic 排程與平行初始化。最終版對原版在此輸入上的**同場次端到端配對加速為 2.46×**，六組 FASTA 一致。結論限於此模擬資料、RTX 3090 與共用主機；`ncu` 指標代表選定 launch，不代表全部 kernel。Proposal 的 GPU work queue、GPU fusion 與 banded DP 未實作。

直接 A/B 的[逐次 CSV](bench_3090_final_ab_runs.csv)、[向量圖](bench_3090_final_ab.pdf)與腳本：[量測](../tools/bench_final_ab.py)、[繪圖](../tools/plot_final_ab.py)。在已編譯兩版的 repository 根目錄執行：

```sh
CUDA_VISIBLE_DEVICES=0 python3 tools/bench_final_ab.py --repeats 6
/usr/bin/python3 tools/plot_final_ab.py
```

量測腳本使用 `build/bin/poa_gpu`（四項開關均 `OFF`）與 `build_scan_windows_dynamic_init/bin/poa_gpu`（四項開關均 `ON`），並檢查每輪輸出雜湊。先前各 A/B 的設定、逐次量測與完整指令見上方連結。

後續固定四項優化、`k=8` 分析 100–10,000 windows 的 CPU 子階段與規模效能，見[window scalability 實驗](bench_3090_window_scaling_profile.md)。
