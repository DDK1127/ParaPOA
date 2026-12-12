# ParaPOA：RTX 3090 視窗規模與 DP 瓶頸實驗

## 研究問題

[Proposal](../proposal/main.tex) 使用 snapshot-parallel POA：同一個 window 的 `k` 條 reads 對同一版 graph 平行 alignment，再依序融合。原 A6000 結果中，`k=1→8` 的 GPU DP 加速在 50 windows／每窗 200 reads 為 7.3×，在 2,000 windows／每窗 30 reads 只有 1.1×。本次要釐清：**window 變多後，`k` 的效益為何下降？除了平行度飽和，kernel 內還有什麼瓶頸？**

本次只分析現有實作：GPU 負責 alignment；packing、fusion、topological sort 在 CPU。Proposal 中的 GPU work queue、GPU fusion、banded DP 等尚未實作。

## 環境與量測方法

- RTX 3090 24 GiB、CUDA 12.2.2、Release／sm86；主機為雙 Intel Xeon E5-2620 v4。程式起點 `d05032d`，變更在 `brandon/dev`。
- 模擬資料：500 bp、每窗 30 reads、seed 21；測試 100、200、300、500、2,000 windows。2,000-window 資料沿用既有 `many-windows`。
- `total` 排除讀檔與寫檔。程式的 `kernel` 計時從 launch 前到 `cudaDeviceSynchronize()` 返回，跨 batches 加總；Nsight Systems（`nsys`）另量 GPU 實際執行時間。Nsight Compute（`ncu`）量選定 launch 的硬體計數器，profile 時會 replay kernel。**三種數字不可交叉計算加速比。**

## 實驗 1：重現與 `k × windows` 掃描

在 2,000 windows 重跑原基準測試：CPU `k=1` 的 `total` 為 47.425 秒；3090 GPU `k=1` 為 10.978 秒、`k=8` 為 5.155 秒。GPU `k=1` 的 FASTA 與 CPU 逐位元組相同；各組 identity 與 duplicate-node 百分比和原 A6000 表格一致。3090 的 `k=1→8` identity 為 99.817%→99.811%。詳見[重現資料](bench_3090_many.csv)。CPU `align` 與 GPU `kernel` 計時範圍不同，跨裝置只比較 `total`。

另以每組三次、未開 profiler 的中位數掃描 `k=1,2,4,8`。下表加速比只使用**同一組 window 數**的 `k=1` 與 `k=8`；它與上段重現實驗屬不同量測場次。

| Windows | `total`：`k=1→8`（秒） | 加速 | 程式 `kernel`：`k=1→8`（秒） | 加速 |
|--:|:--|--:|:--|--:|
| 100 | 0.901 → 0.250 | 3.60× | 0.517 → 0.080 | 6.46× |
| 200 | 1.281 → 0.478 | 2.68× | 0.509 → 0.157 | 3.24× |
| 300 | 1.826 → 0.786 | 2.32× | 0.520 → 0.234 | 2.22× |
| 500 | 2.590 → 1.212 | 2.14× | 0.566 → 0.370 | 1.53× |
| 2,000 | 10.420 → 4.562 | 2.28× | 1.865 → 1.521 | 1.23× |

![一般基準測試的總時間與 kernel 加速比](bench_3090_speedup.png)

`k` 增加會減少每窗的**相依輪數**，不會將 read alignment 總量除以 `k`。以 2,000 windows 為例，`k=1/8` 都 alignment 60,000 條 reads；DP cells 約 268 億／254 億，只差約 5%。Window 已多時，原本就有足夠跨 window 工作；因此 `k` 增加不保證線性加速。

兩個異常點已複測。500 windows 的三次中位數顯示 `k=2` 的 `kernel` 為 0.568 秒，略慢於 `k=1` 的 0.566 秒；十次交錯量測變成 0.5835 對 0.6105 秒，約快 1.05×，結論是**幾乎持平**。另以十次量測檢查 300／500／2,000 windows，`kernel` 的 `k=1→8` 加速仍依序為 2.25×／1.53×／1.26×；500 與 2,000 的 `total` 加速排序則與三次量測相反，不能據此宣稱精確飽和門檻。2,000 windows、`k=8` 已納入全部基準與後續 Nsight；四輪 alignment 因 DP table 記憶體預算拆成九個 GPU batches。

## 實驗 2：Nsight 找出 kernel 等待原因

Nsight Systems 的另一次追蹤量到 GPU kernel `k=1→8` 加速：100／500／2,000 windows 分別為 **5.81×／1.60×／1.27×**，與一般測試趨勢一致。程式會多次啟動 `AlignKernel`；Nsight Compute 只挑其中**一次啟動（selected launch）**量硬體指標，例如 500 windows、`k=8` 挑第 2 次（4,000 blocks），2,000 windows、`k=8` 挑第 5 次（7,500 blocks）。該次 kernel 的 occupancy 是「平均駐留 warp 數／硬體可容納的 warp 數」：100 windows、`k=1` 只有 100 blocks，量到 9.95%；大量 blocks 時量到約 79–80%。此 kernel 的理論上限為 83.33%（register 用量限制每 SM 同駐 10 個 128-thread blocks，即 40／48 個 warp）；起訖與尾批使實測略低。Block 數不足會降低 occupancy，barrier 等待則不會讓已駐留的 warp 消失。Occupancy 不等於運算單元使用率。

在 500 與 2,000 windows 的 `k=8` 選定 launch，occupancy 約 79–80%，但每個 scheduler 約 79% 的週期**沒有準備好發指令的 warp**：warp 雖駐留，卻可能在等同步、記憶體或其他相依。Warp-state 計數器顯示 barrier 約占兩次已發指令間隔的 68%；500-window `k=8` 的 source profiling 進一步發現，2,502,278／2,523,426 個 barrier-stall 樣本（99.2%）落在 DP row **第二次同步之後**。原因是 128 個 threads 算完前驅分數後，只有 thread 0 逐欄計算 left-move running maximum，其他 threads 在 barrier 等它。故主要可改善瓶頸是 **serial row scan 與等待它的 block barrier**。79% 與 68% 使用不同分母，不能相乘，也不是程式可省下的牆鐘時間。

## 實驗 3：parallel scan 對照驗證

原轉移 `H[j] = max(raw[j], H[j-1] + g)` 可等價寫為 `H[j] = j*g + max_{i≤j}(raw[i] - i*g)`。實驗版以 128-thread CUB `BlockScan` 計算 prefix maximum；`PARAPOA_PARALLEL_SCAN=ON` 啟用，預設 `OFF` 保留原 kernel。兩版各通過 4/4 CTest；500／2,000 windows、`k=1/8` 各做五組交錯 A/B，**20 組配對的 FASTA 全部逐位元組相同**。時間是各版五次中位數，加速比是五組配對比值的中位數。

| Windows | `k` | 程式 `kernel` baseline → scan | 配對加速 | `total` baseline → scan | 配對加速 |
|--:|--:|:--|--:|:--|--:|
| 500 | 1 | 0.616 → 0.112 秒 | 5.50× | 2.588 → 2.065 秒 | 1.25× |
| 500 | 8 | 0.370 → 0.067 秒 | 5.52× | 1.156 → 0.819 秒 | 1.38× |
| 2,000 | 1 | 1.859 → 0.325 秒 | 5.70× | 10.050 → 8.679 秒 | 1.18× |
| 2,000 | 8 | 1.486 → 0.275 秒 | 5.42× | 4.461 → 3.191 秒 | 1.39× |

Nsight Systems 在 `k=8` 另量到 GPU 實際執行時間：500 windows 為 0.387→0.069 秒（5.59×），2,000 windows 為 1.505→0.276 秒（5.45×）；兩版的 launch 數與 batch 切分相同。Nsight Compute 的 `k=8` 對照如下，皆為選定的一次 launch：

| Windows | 版本 | Occupancy | 無 eligible warp 的週期 | Barrier 等待占指令間隔 | 活躍 threads／warp |
|--:|:--|--:|--:|--:|--:|
| 500 | 原版 | 79.04% | 79.22% | 68.7% | 9.99 |
| 500 | scan | 71.01% | 38.21% | 17.3% | 30.40 |
| 2,000 | 原版 | 80.26% | 79.17% | 68.3% | 10.33 |
| 2,000 | scan | 74.06% | 37.31% | 17.0% | 30.59 |

Scan 版 occupancy 略降，kernel 卻快約 5.5×，且 barrier 等待大幅下降。**A/B 結果支持 serial scan 是原 kernel 的主要可改善瓶頸。** `total` 只快 1.18–1.39×，因 CPU 階段沒有改動；2,000 windows、`k=8` 的 scan 版 fusion 中位數為 1.541 秒，已遠大於 `kernel` 的 0.275 秒。

## 實驗 4：平行化不同 window 的 CPU 工作

前一實驗把 2,000 windows、`k=8` 的 GPU `kernel` 從 1.486 降到 0.275 秒，但 `total` 只從 4.461 降到 3.191 秒；此時 CPU fusion 仍需 1.541 秒，已是較大的階段。檢查程式後發現，每個 window 有獨立 graph，fusion 與排序卻逐窗串行；同一 window 的 reads 必須依序融合，不同 window 則可同時處理。因此假設：平行化 CPU 的跨 window 工作能縮短 fusion／排序與 `total`，而 GPU `kernel` 應維持相近。這個實驗是依 scan 後的量測與程式結構設計；proposal 提到的跨 window GPU work queue 是另一個尚未實作的構想。

在 scan 版中加入可切換的 OpenMP window 平行化，維持同一 window 內的 read 順序。五輪配對比較 serial 與 1／2／4／8 CPU threads；500 windows、`k=8` 及 2,000 windows、`k=1/8` 共 60 次 parallel 輸出，全部與 serial FASTA 相同。兩版本各通過 4/4 CTest。

| Windows | `k` | Serial `total` | 2 threads | 4 threads | 8 threads |
|--:|--:|--:|:--|:--|:--|
| 500 | 8 | 0.808 秒 | 0.679 秒（1.20×） | 0.593 秒（1.36×） | 0.512 秒（1.57×） |
| 2,000 | 8 | 3.157 秒 | 2.438 秒（1.31×） | 2.055 秒（1.56×） | 1.802 秒（1.75×） |
| 2,000 | 1 | 8.336 秒 | 6.278 秒（1.34×） | 5.390 秒（1.56×） | 4.629 秒（1.80×） |

1 thread 與 serial 幾乎相同。2,000 windows、`k=8` 時，8 threads 使 fusion 由 1.526 降至 0.557 秒、topological sort 由 0.460 降至 0.089 秒；GPU `kernel` 約維持 0.27 秒，符合上述假設。總加速低於 8×，因 packing、GPU 運算等工作仍須執行，fusion 本身也未達 8×。方法與逐次數據見 [CPU window 實驗](bench_3090_cpu_windows.md)。

## 實驗 5：找出 CPU fusion 未線性加速的原因

前一實驗中，8 threads 的 fusion 只快 2.79×，因此拆開計時：`fuse` 含約 0.22 秒串行 graph 初始化；2,000 windows、`k=8` 使用 static 排程時，每輪各 thread 的工作分配效率約 81.6%。改用 dynamic 排程（chunk 1）後，效率約 99.8%。五輪配對、未插診斷計時的 8-thread A/B 中，`fuse` 由 0.578 降至 0.496 秒，`total` 由 1.885 降至 1.741 秒（配對加速 1.071×）；25 次輸出 FASTA 全部一致。這支持**工作分配不均是可改善的原因之一**。8 threads 的工作時間總和仍高於 1 thread，成因尚未確定；詳見[擴充性實驗](bench_3090_cpu_scaling.md)。

## 實驗 6：確認 worker CPU 時間並平行化 graph 初始化

延續實驗 5：以 thread CPU clock 補量後，8 threads 的 fusion worker CPU 時間總和為 2.185 CPU-s，1 thread 為 1.434 CPU-s；所以時間總和增加不能只用執行緒被暫停解釋，具體原因仍未定位。接著針對已確認的串行段落，以 OpenMP 平行建立各 window 的初始 graph。六輪前後交替的 A/B 中，初始化由 0.228 降至 0.056 秒（配對 4.05×），`total` 由 1.827 降至 1.665 秒（配對 1.088×）；24 次 FASTA 全部一致。詳見[初始化實驗](bench_3090_cpu_init.md)。

## 結論

本研究先定位並移除 GPU row scan 的主要等待，再證實 CPU fusion／排序是下一個端到端限制，依序驗證跨 window 平行化、dynamic 排程及平行初始化。各自同場次的改善分別為：scan 約 5.5× GPU kernel；CPU window 平行化最多 1.80× `total`；dynamic 排程 1.071× `total`；平行初始化 1.088× `total`。不同 A/B 場次的加速比不應直接相乘當作單次量測結果。

限制：數據來自共用伺服器的不同場次，跨場次絕對秒數會漂移；Nsight 各設定只追蹤代表性執行或 selected launch；輸入是模擬資料；FASTA 一致性不等於對所有輸入的形式化證明。各場次只在自身條件內比較。

詳細方法、逐次數字與重現指令：[window sweep](bench_3090_window_sweep.md)（含[摘要 CSV](bench_3090_window_sweep.csv)、[複測 CSV](bench_3090_keypoints_verify.csv)、[Nsight stall CSV](ncu_3090_warp_stalls.csv)）；[scan A/B](bench_3090_scan_experiment.md)（含[配對 CSV](bench_3090_scan_ab.csv)、[Nsight 對照 CSV](ncu_3090_scan_ab.csv)）。原始 `.nsys-rep`／`.ncu-rep` 留在本機被忽略的 `data/profiles/`。
