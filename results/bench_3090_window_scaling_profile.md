# RTX 3090：最佳化版本的 CPU 瓶頸與 window scalability

## 目的與量測口徑

延續[前次報告](report_3090_zh.md)：GPU parallel scan 後，端到端時間仍受 CPU 工作限制。本實驗**保留** parallel scan、CPU window parallelism、dynamic scheduling、parallel initialization，僅新增 `PARAPOA_PROFILE_STAGES=ON` 的計時與 GPU 記憶體取樣；沒有修改 POA 演算法或新增平行化策略。

固定 RTX 3090（`CUDA_VISIBLE_DEVICES=0`）、CUDA 12.2.2／sm86、雙 Xeon E5-2620 v4、`k=8`、8 CPU threads、500 bp、每 window 30 reads、seed 21，測 100／500／2,000／5,000／10,000 windows。每組先用未加細計時的四項優化版本產生參考 FASTA，再以 profiling 版本暖機一次、正式執行五次。**25 次正式輸出與各自的參考 FASTA SHA-256 全部相同**；`poa_eval` 的 identity 為 99.798%–99.811% 且沒有缺失的 window，profiling build 通過 4/4 CTest。[逐次 CSV](bench_3090_window_scaling_profile_runs.csv)保留每次輸入／輸出雜湊、時間、batch 數與 VRAM；[中位數 CSV](bench_3090_window_scaling_profile.csv)按規模彙整。

`total` 是程式內計時，排除讀檔與寫 FASTA；`reads/s = reads / total`。`process wall` 是 Python 從啟動到程式結束的牆鐘時間，另含 CUDA 啟停、讀寫與清理，不能與 `total` 混用。各時間欄位分別取五次中位數，因此父階段與子階段的中位數不一定精確相加。GPU `kernel` 計時包含 launch 與同步等待；`H2D` 計時還包含 device buffer 配置／擴容，不能視為純 PCIe 傳輸時間。細計時本身有少量開銷，本報告只比較**同一 profiling build** 的不同規模，不與前次報告的絕對秒數混算。

## 規模與整體效能

| Windows | Reads | `total` (s) | Reads/s | Process wall (s) | GPU batches | Peak VRAM (GiB) |
|--:|--:|--:|--:|--:|--:|--:|
| 100 | 3,000 | 0.286 | 10,490 | 0.605 | 4 | 2.05 |
| 500 | 15,000 | 0.920 | 16,304 | 1.526 | 4 | 9.16 |
| 2,000 | 60,000 | 3.350 | 17,910 | 4.407 | 9 | 14.47 |
| 5,000 | 150,000 | 8.199 | 18,295 | 10.408 | 19 | 14.47 |
| 10,000 | 300,000 | 13.859 | 21,647 | 18.463 | 36 | 14.47 |

![總時間、吞吐量、VRAM 與 batch 數](bench_3090_window_scaling_profile_overview.png)

100→500 windows 時吞吐量上升，與小工作量的固定成本被攤薄相符。2,000→10,000 windows 增加 5×，`total` 增加 4.14×，reads/s 從 17,910 升至 21,647；**此場次未見吞吐量隨 window 數增加而崩跌**。但共用主機的 CPU 時間會波動，不能把這個小幅吞吐量上升直接歸因於更好的平行效率。VRAM 從 2,000 windows 起停在約 14.47 GiB，batch 數從 9 增至 36；這符合程式限制 DP table 使用約 60% 可用 VRAM、超額工作拆批的設計。峰值以 `cudaMemGetInfo` 在各 batch 完成配置後取樣，是**整張 GPU 的已用記憶體**，含 CUDA context 與其他程序，且不保證捕捉兩次取樣之間的短暫峰值。

## CPU 子階段與 GPU 時間

下表單位均為秒。Packing 的 `graphpack` 包含 graph 查找與節點／前驅資料打包；`readpack` 是 read bytes 打包；`taskdesc` 是 GPU task descriptor 與 offset 建立；`batchsize` 是依 DP 記憶體預算選取 task。`packother`（見 CSV）包含清空／初始化容器及計時開銷。`readfuse` 是 CPU read fusion **階段的牆鐘時間，含 OpenMP 排程開銷**，與 `initgraph` 分開；`consgen` 與 `graphstats` 分別是產生 consensus 與統計 graph。

| Windows | Batch sizing | Graph pack | Read pack | Task desc. | Graph init | Read fusion | Cons. gen. | Graph stats |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 100 | 0.000 | 0.022 | 0.001 | 0.000 | 0.045 | 0.097 | 0.018 | 0.005 |
| 500 | 0.000 | 0.124 | 0.007 | 0.001 | 0.103 | 0.263 | 0.089 | 0.025 |
| 2,000 | 0.003 | 0.460 | 0.033 | 0.006 | 0.306 | 0.902 | 0.410 | 0.096 |
| 5,000 | 0.004 | 1.119 | 0.060 | 0.014 | 0.660 | 2.585 | 0.890 | 0.221 |
| 10,000 | 0.023 | 2.268 | 0.120 | 0.027 | 0.927 | 3.879 | 1.603 | 0.428 |

| Windows | Toposort | GPU kernel | H2D + device setup | D2H | Unpack |
|--:|--:|--:|--:|--:|--:|
| 100 | 0.006 | 0.018 | 0.017 | 0.019 | 0.012 |
| 500 | 0.057 | 0.068 | 0.040 | 0.091 | 0.057 |
| 2,000 | 0.282 | 0.277 | 0.026 | 0.221 | 0.247 |
| 5,000 | 0.568 | 0.681 | 0.438 | 0.328 | 0.581 |
| 10,000 | 0.955 | 1.388 | 0.470 | 0.471 | 1.190 |

![各階段每 window 的中位數時間](bench_3090_window_scaling_profile_stages.png)

10,000 windows 時，最大的**單一子階段**是 read fusion 3.879 秒，約占 `total` 的 28%；graph packing 2.268 秒、約 16%；consensus generation 1.603 秒、約 12%。GPU kernel 為 1.388 秒、約 10%。若看父階段，fusion 中位數 4.806 秒（約 35%）、packing 2.501 秒（約 18%）、consensus 2.032 秒（約 15%）。Graph packing 約占 packing 的 91%；read fusion 約占 fusion 子階段之和的 81%；consensus generation 約占 consensus 兩子階段之和的 79%。五個 host 階段（packing、fusion、toposort、consensus、unpack）在逐次量測中合計占 `total` 的配對中位數約 83%。**目前的端到端限制主要分散在 CPU 工作，其中 read fusion 最大；不能再把 GPU kernel 視為唯一瓶頸。**

2,000→10,000 windows 時，GPU kernel 0.277→1.388 秒（5.01×），接近 window 數的 5×；graph packing 0.460→2.268 秒（4.93×），read fusion 0.902→3.879 秒（4.30×）。五次量測的 10,000-window `total` 為 13.597–14.469 秒，read fusion 為 3.474–4.409 秒；CPU 階段仍有波動，**無法只憑時間曲線區分主機負載、快取、記憶體或配置器的影響**。沒有量到 cache miss、記憶體頻寬或配置器事件，不能宣稱 CPU 已是 memory-bound。`H2D` 在 2,000→5,000 windows 的變化也含 buffer 配置成本，不能解讀為傳輸頻寬下降。

## 重現

沿用既有 `parapoa` 環境及資料產生器。原四項優化 build 為 `build_scan_windows_dynamic_init`；profiling build 再加 `-DPARAPOA_PROFILE_STAGES=ON`，其餘編譯旗標相同（Release、sm86）。細計時預設關閉，不影響一般 build。若需重建 profiling 版，在已啟用 `parapoa` 環境後執行：

```sh
cmake -S . -B build_scan_windows_dynamic_init_profile -DCMAKE_BUILD_TYPE=Release \
  -DPARAPOA_CUDA_ARCHS=86 -DPARAPOA_PARALLEL_SCAN=ON \
  -DPARAPOA_PARALLEL_WINDOWS=ON -DPARAPOA_WINDOWS_DYNAMIC=ON \
  -DPARAPOA_PARALLEL_INIT=ON -DPARAPOA_PROFILE_STAGES=ON
cmake --build build_scan_windows_dynamic_init_profile --parallel 8
```

參考版使用相同旗標，但 build 目錄為 `build_scan_windows_dynamic_init`，`PARAPOA_PROFILE_STAGES=OFF`。兩版建好後執行：

```sh
CUDA_VISIBLE_DEVICES=0 python3 tools/bench_window_scaling_profile.py --repeats 5
/usr/bin/python3 tools/plot_window_scaling_profile.py
```

原始數據與圖：[raw CSV](bench_3090_window_scaling_profile_runs.csv)、[中位數 CSV](bench_3090_window_scaling_profile.csv)、[概覽 PDF](bench_3090_window_scaling_profile_overview.pdf)、[階段 PDF](bench_3090_window_scaling_profile_stages.pdf)；腳本：[benchmark](../tools/bench_window_scaling_profile.py)、[plot](../tools/plot_window_scaling_profile.py)。
