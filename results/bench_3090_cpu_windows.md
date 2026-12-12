# RTX 3090：scan 之後的 CPU window 平行化

## 前因與假設

在前一個 [parallel scan A/B 實驗](bench_3090_scan_experiment.md)中，2,000 windows、`k=8` 的 GPU `kernel` 從 1.486 降至 0.275 秒（5.42×），但 `total` 只從 4.461 降至 3.191 秒（1.39×）；scan 版 CPU fusion 仍需 1.541 秒，排序需 0.475 秒。GPU 瓶頸改善後，CPU 階段限制了端到端收益。

檢查實作發現，每個 window 使用獨立的 graph，但主程式逐窗執行 fusion 與排序。同一 window 的 reads 對 graph 有先後相依，跨 window 的 graph 則可獨立處理。因此假設：以 window 為單位平行化 CPU fusion／排序，這兩階段及 `total` 應縮短；GPU `kernel` 時間應相近，輸出 FASTA 應一致。本實驗依上述量測與程式相依性設計；proposal 的跨 window GPU work queue 是不同的 GPU 排程構想。

## 方法與控制變因

兩個版本都啟用 `PARAPOA_PARALLEL_SCAN=ON`，使用相同 GPU kernel、輸入及 batch 邊界。對照版 `PARAPOA_PARALLEL_WINDOWS=OFF`；實驗版設為 `ON`，以 OpenMP `schedule(static)` 分配 window。每個 window 的 reads 仍按原順序融合，所有 window 融合完成後才進入排序階段。Backbone 初始化、packing、GPU alignment、consensus 等仍維持原方式。實驗版以 `OMP_NUM_THREADS=1,2,4,8` 控制 CPU threads，固定 `OMP_DYNAMIC=FALSE`、`OMP_PLACES=cores`、`OMP_PROC_BIND=close`。

環境與先前相同：RTX 3090 GPU 0、CUDA 12.2、Release／sm86、`parapoa` Conda 環境、雙 Intel Xeon E5-2620 v4；輸入是 500 bp、每 window 30 reads、seed 21 的模擬資料。測量 500 windows、`k=8` 與 2,000 windows、`k=1/8`。兩版本各通過 4/4 CTest，包括使用 `--check` 的 GPU golden test。

每組設定先 warm-up 兩版本，再做五輪。每輪執行一次 serial 與每個 thread 數一次，交替把 serial 放在輪首／輪尾，輪換 thread 數的順序。共 75 次正式執行；所有 **60 次 parallel 輸出**都與同輪 serial 的 FASTA 逐位元組相同。各版本時間為五次中位數；加速比為五輪配對比值的中位數。`total` 排除讀檔和寫檔，階段時間也各自取中位數，故不一定精確加總。

## 結果

| Windows | `k` | Serial `total` | 1 thread | 2 threads | 4 threads | 8 threads |
|--:|--:|--:|:--|:--|:--|:--|
| 500 | 8 | 0.808 秒 | 0.803 秒（1.01×） | 0.679 秒（1.20×） | 0.593 秒（1.36×） | 0.512 秒（1.57×） |
| 2,000 | 8 | 3.157 秒 | 3.163 秒（1.00×） | 2.438 秒（1.31×） | 2.055 秒（1.56×） | 1.802 秒（1.75×） |
| 2,000 | 1 | 8.336 秒 | 8.361 秒（0.99×） | 6.278 秒（1.34×） | 5.390 秒（1.56×） | 4.629 秒（1.80×） |

表內加速是配對中位數，與表中兩個時間中位數直接相除可能略有差異。[摘要 CSV](bench_3090_cpu_windows.csv)包含全部 thread 數的階段時間與配對加速；[75 次逐次紀錄](bench_3090_cpu_windows_runs.csv)包含各次執行順序、輸入與輸出 SHA-256。

| Windows | `k` | CPU 階段 | Serial → 8 threads | 配對加速 |
|--:|--:|:--|:--|--:|
| 500 | 8 | fusion | 0.369 → 0.146 秒 | 2.54× |
| 500 | 8 | topological sort | 0.104 → 0.027 秒 | 3.89× |
| 2,000 | 8 | fusion | 1.526 → 0.557 秒 | 2.79× |
| 2,000 | 8 | topological sort | 0.460 → 0.089 秒 | 5.20× |
| 2,000 | 1 | fusion | 2.083 → 0.712 秒 | 2.93× |
| 2,000 | 1 | topological sort | 3.051 → 0.714 秒 | 4.33× |

1 thread 與 serial 幾乎相同，表示實驗版的分組與 OpenMP 進入成本在這些資料上沒有明顯影響。GPU `kernel` 亦幾乎不變：2,000 windows、`k=8` 為 0.273→0.270 秒；`k=1` 為 0.323→0.319 秒。主要收益確實來自 CPU fusion 和排序。

## 解釋與限制

2,000 windows、`k=8` 的 serial 版中，fusion 加排序約 `1.526 + 0.460 = 1.986` 秒，約占 `total` 3.157 秒的 63%。即使這兩階段完全免費，依這組階段中位數粗估，總加速上限也只有約 `3.157 / (3.157 - 1.986) = 2.70×`。實測 8 threads 為 1.75×，因 fusion 並未變成零，且 packing（0.264→0.285 秒）、GPU kernel（0.273→0.270 秒）等未被加速。這個上限只是 Amdahl 式估算，階段中位數並非同一次執行的精確加總。

結果仍受共用主機負載、CPU placement、模擬資料及不同 window 的 graph 工作量影響。`schedule(static)` 是本次唯一的排程策略，尚未測 `dynamic`；因此不能把低於 8× 的階段加速全歸因於某一個原因。實驗版也沒有平行化 backbone 初始化、packing、consensus，或讓 CPU 和 GPU 工作重疊。8 threads 後，2,000-window `k=8` 的 fusion（0.557 秒）仍是最大單一已量測階段。

重現指令（從 repo 根目錄、已啟用 `parapoa` 環境）：

```sh
cmake -S . -B build_scan -DCMAKE_BUILD_TYPE=Release -DPARAPOA_CUDA_ARCHS=86 -DPARAPOA_PARALLEL_SCAN=ON -DPARAPOA_PARALLEL_WINDOWS=OFF
cmake --build build_scan -j 8
cmake -S . -B build_scan_windows -DCMAKE_BUILD_TYPE=Release -DPARAPOA_CUDA_ARCHS=86 -DPARAPOA_PARALLEL_SCAN=ON -DPARAPOA_PARALLEL_WINDOWS=ON
cmake --build build_scan_windows -j 8
ctest --test-dir build_scan_windows --output-on-failure
CUDA_VISIBLE_DEVICES=0 python3 tools/bench_cpu_windows.py --configs 500:8,2000:8,2000:1 --threads 1,2,4,8 --repeats 5
```

此主機建置時另外指定 Conda 的 CUDA／C++ 編譯器路徑；詳見 [前次 scan 實驗](bench_3090_scan_experiment.md)。
