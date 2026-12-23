# RTX 3090：CPU fusion 為何未隨 threads 線性加速？

## 前因與假設

[前次實驗](bench_3090_cpu_windows.md)在 2,000 windows、`k=8` 使用 8 CPU threads 後，fusion 仍需 0.557 秒，只比 serial 快 2.79×，且是最大的已量測階段。檢查計時範圍發現，`fuse` 也包含**逐窗串行的初始 graph 建立**；每輪 fusion 使用 OpenMP `schedule(static)`，window 的 graph 工作量可能不均。本次拆開這兩部分，並檢驗 `schedule(dynamic,1)` 能否降低等待。

## 方法

固定 RTX 3090 GPU 0、2,000 windows／每窗 30 reads、`k=8`、parallel scan，以及雙 Xeon E5-2620 v4 主機。對照 1 thread static、8 threads static／dynamic；診斷版另外量每個 thread 處理 window 的時間。`worker_sum` 是各 thread 處理 window 的牆鐘時間總和，`step_max` 是四輪中每輪最慢 thread 的時間加總；工作分配效率定義為 `worker_sum / (threads × step_max)`，只衡量時間分布是否均勻。診斷計時使用各 thread 獨立的 cache line；static／dynamic 也各有**未插入診斷計時**的正式版。

各版本先 warm-up，接著交錯輪換順序量五輪，每輪五個版本，共 25 次；同輪 FASTA SHA-256 全部一致。時間與效率為五次中位數，版本間加速比為五輪配對比值的中位數。逐次數據見 [CSV](bench_3090_cpu_scaling_runs.csv)。

## 診斷結果

| 版本 | `fuse` 總時間 | 串行 graph 初始化 | 每輪 fusion 合計牆鐘 | `worker_sum` | `step_max` | 分配效率 |
|:--|--:|--:|--:|--:|--:|--:|
| static，1 thread | 1.632 s | 0.227 s | 1.413 s | 1.412 thread-s | 1.412 s | 100% |
| static，8 threads | 0.576 s | 0.229 s | 0.350 s | 2.269 thread-s | 0.348 s | 81.6% |
| dynamic，8 threads | 0.493 s | 0.219 s | 0.274 s | 2.178 thread-s | 0.273 s | 99.8% |

`fuse` 計時包含初始 graph 建立和各輪融合；各欄各自取中位數，故不一定精確加總。8 threads 的 static 版每輪 fusion 牆鐘約 0.350 秒，幾乎等於四輪最慢 thread 的時間總和 0.348 秒；dynamic 把後者降到 0.273 秒。這支持 **static 的工作分配不均**是本次可改善的等待來源。串行初始化約 0.22 秒，在 dynamic 的 `fuse` 時間中已占約 44%。

若只看四輪 fusion 的牆鐘時間，1→8 threads 的配對加速中位數由 static 的 3.99× 提高到 dynamic 的 5.16×；納入串行初始化後，整個 `fuse` 階段的對應加速為 2.82×／3.34×。

同時，8 threads 的 `worker_sum`（dynamic 2.178 thread-s）仍高於 1 thread 的 1.412 thread-s。這是各 thread 的牆鐘時間加總，可能包含被作業系統暫停的時間；CPU 頻率、記憶體／cache、配置器等也可能影響它，目前沒有足夠資料指定單一原因。本機 `perf` 缺少對應 kernel 的工具，未取得 CPU 硬體計數器。

[後續實驗](bench_3090_cpu_init.md)補量 thread CPU 時間，確認增加並非只由執行緒暫停造成；具體硬體原因仍未定位。

## 未插入診斷計時的 A/B

| 排程，8 threads | `total` | `fuse` | topological sort | GPU `kernel` |
|:--|--:|--:|--:|--:|
| static | 1.885 s | 0.578 s | 0.099 s | 0.271 s |
| dynamic，chunk 1 | 1.741 s | 0.496 s | 0.093 s | 0.270 s |

五輪配對加速中位數：`total` **1.071×**、`fuse` **1.143×**。五輪的 dynamic `total` 都短於 static；GPU kernel 幾乎不變。診斷版 static／dynamic 的 `total` 分別為 1.892／1.750 秒，與正式版的方向和量級接近，顯示診斷插入沒有顛倒本次結論。

## 結論與限制

這次找到了 CPU fusion 擴充性的一個具體限制：固定分配 window 會讓部分 threads 等最慢者；dynamic 排程使每輪時間分布更均勻，並在相同 8 threads 下改善端到端時間約 7%。剩餘時間包含串行 graph 初始化與多執行緒下增加的 `worker_sum`。結果只涵蓋此一模擬資料及 8-thread 排程對照；主機負載與 CPU placement 也會影響秒數，不能直接推論所有輸入或斷言記憶體是剩餘瓶頸。

重現時使用相同編譯器、CUDA 架構與環境設定；static 正式版為 `PARAPOA_PARALLEL_SCAN=ON, PARAPOA_PARALLEL_WINDOWS=ON`，dynamic 正式版另加 `PARAPOA_WINDOWS_DYNAMIC=ON`。診斷版再加 `PARAPOA_WINDOW_DIAGNOSTICS=ON`。四個 build 分別放在 `build_scan_windows{,_diag,_dynamic,_dynamic_diag}`，接著執行：

```sh
CUDA_VISIBLE_DEVICES=0 python3 tools/bench_cpu_window_scaling.py --repeats 5
```
