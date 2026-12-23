# RTX 3090：worker CPU 時間與初始 graph 平行化

## 前因與問題

[前次排程實驗](bench_3090_cpu_scaling.md)指出，2,000 windows、`k=8` 使用 8 threads 時，dynamic 已使工作時間分布接近均勻，但各 worker 的牆鐘時間總和仍高於 1 thread。另外，`fuse` 階段包含約 0.22 秒串行的初始 graph 建立。這次先用 thread CPU 時間確認差異是否只來自執行緒被暫停，再把各 window 獨立的初始 graph 建立平行化。

## 方法

固定 RTX 3090 GPU 0、2,000 windows／每窗 30 reads、`k=8`、GPU parallel scan、8-thread dynamic window 排程；主機為雙 Xeon E5-2620 v4。診斷版以 Linux `CLOCK_THREAD_CPUTIME_ID` 量每個 worker 處理 window 的 CPU 時間，並保留原有的牆鐘計時。初始化 A/B 使用**沒有診斷計時**的兩個 build，唯一開關是 `PARAPOA_PARALLEL_INIT`；新版本以 OpenMP `schedule(dynamic,1)` 逐窗建立 graph。

四個版本各先 warm-up，再量六輪，奇偶輪反轉執行順序，共 24 次正式執行。所有輸出的 FASTA SHA-256 完全一致；平行初始化版通過 4/4 CTest。各欄為六次中位數，加速比為同輪配對比值的中位數。[逐次 CSV](bench_3090_cpu_init_runs.csv)保留執行順序、階段時間與雜湊。

## CPU 時間診斷

| Dynamic 排程 | Fusion worker 牆鐘總和 | Fusion worker CPU 總和 | CPU／牆鐘 |
|:--|--:|--:|--:|
| 1 thread | 1.442 thread-s | 1.434 CPU-s | 99.5% |
| 8 threads | 2.241 thread-s | 2.185 CPU-s | 97.6% |

8 threads 的 CPU 時間總和也比 1 thread 高約 52%，所以**執行緒被暫停不足以解釋**先前觀察到的牆鐘時間總和增加。CPU 時間不等於指令數；CPU 頻率、記憶體等待、配置器等仍可能影響結果。本機 `perf` 缺少對應 kernel 的工具，這次沒有硬體計數器，無法指定唯一原因。診斷版額外呼叫時鐘，表中數字只用於歸因，不當作正式版加速比。

## 平行初始化 A/B

| 8 threads，dynamic | 初始 graph 建立 | `fuse`（含初始化） | `total` | GPU `kernel` |
|:--|--:|--:|--:|--:|
| 串行初始化 | 0.228 s | 0.526 s | 1.827 s | 0.274 s |
| 平行初始化 | 0.056 s | 0.354 s | 1.665 s | 0.272 s |

初始化的配對加速為 **4.05×**，`total` 為 **1.088×**；六輪的平行版 `total` 均較短。初始 graph 建立時間是 `fuse` 的一部分，不能在總時間中重複加總。初始化節省約 0.17 秒，總時間改善約 0.15 秒；其餘階段有波動，兩者不必完全相等。GPU kernel 幾乎未變。

## 結論與重現

在 dynamic 排程已降低負載不均後，平行化另一段確認存在的串行 CPU 工作，進一步降低端到端時間。多執行緒 worker 的 CPU 時間增加仍是未定位限制；本次結果只涵蓋此一模擬資料和主機。

編譯時兩版皆開啟 `PARAPOA_PARALLEL_SCAN=ON`、`PARAPOA_PARALLEL_WINDOWS=ON`、`PARAPOA_WINDOWS_DYNAMIC=ON`；平行版另開 `PARAPOA_PARALLEL_INIT=ON`，診斷版另開 `PARAPOA_WINDOW_DIAGNOSTICS=ON`。分別使用 `build_scan_windows_dynamic{,_init,_diag}`，然後執行：

```sh
CUDA_VISIBLE_DEVICES=0 python3 tools/bench_cpu_init.py --repeats 6
```
