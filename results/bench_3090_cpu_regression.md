# RTX 3090：CPU packing 與 consensus 退步的歸因實驗

## 問題與控制

前次 2,000-window、`k=8` 原版對四項優化版的六組交錯配對中，packing 與 consensus **六組皆變慢**；各組中位數為 packing `0.499→0.575 s`、consensus `0.388→0.471 s`。因每輪快慢程度不同，**配對差值的中位數**分別是 `+0.148 s`、`+0.136 s`，不能用兩個組別中位數相減代替。本實驗確認退步落在哪個子階段，並用 affinity、等待策略、thread 數與逐項開關縮小成因。

固定同一份輸入（2,000 windows、每 window 30 reads、500 bp、seed 21；60,000 reads）、RTX 3090 GPU 0、`k=8`、Release／sm86。GPU 0 連到 NUMA node 0；雙 Xeon E5-2620 v4 各有 8 個實體核心。`taskset` 的單 socket CPU 集合依 thread 數為 `0`、`0-1`、`0-3`、`0-7`；跨 socket 為 `0`、`0,8`、`0-1,8-9`、`0-3,8-11`，故 **1 thread 的兩種配置實際相同**。OpenMP 使用 `OMP_DYNAMIC=FALSE`、`OMP_PLACES=cores`、`OMP_PROC_BIND=close`，再分別設 `OMP_WAIT_POLICY=ACTIVE/PASSIVE`。

矩陣每條件先暖機，原版與最終版交錯量三對；逐項開關在單 socket、8 threads 下每個 build 先暖機，兩種等待策略各量五輪，輪內順序打亂；socket 和等待策略另各做五組交錯配對。細計時原版與最終版**都**開 `PARAPOA_PROFILE_STAGES=ON`，每策略五組交錯配對。正式執行的 FASTA SHA-256 全相同；逐次值見文末 raw CSV。`total` 是程式內時間，不含讀寫檔；以下所有差值均為同輪「後者－前者」的中位數，括號是正差的配對數。

## 先看 affinity 與 threads

四項優化版的 `total` 中位數（秒；矩陣每格三次）：

| Threads | Node 0 ACTIVE | Node 0 PASSIVE | Cross ACTIVE | Cross PASSIVE |
|--:|--:|--:|--:|--:|
| 1 | 4.789 | 4.512 | 4.229 | 4.336 |
| 2 | 2.803 | 2.651 | 3.979 | 4.032 |
| 4 | 2.507 | 2.217 | 2.512 | 2.505 |
| 8 | 2.276 | 2.202 | 2.400 | 2.601 |

1→8 threads 的總時間明顯下降，但 packing／consensus 沒有同樣的單調改善；[stage 圖](bench_3090_cpu_regression_matrix.png)顯示 8 threads 的串行階段仍有代價。1 thread 兩種 CPU 集合相同但秒數不同，也顯示此共用主機有時間漂移，矩陣中位數不宜當成精確的 socket 因果量。單 socket、8 threads 的原版→最終版配對差：ACTIVE packing `+0.118 s (3/3)`、consensus `+0.141 s (3/3)`；PASSIVE packing `+0.083 s (3/3)`、consensus `+0.158 s (2/3)`。所以退步在只用 node 0 時仍存在，不能全歸因於跨 socket。

另做的**最終版 socket 交錯配對**直接比較 node 0 與跨 socket（8 threads，各五對），排除不同測試時段的部分漂移：

| 策略 | Packing 增量 | Consensus 增量 | Total 增量 |
|:--|--:|--:|--:|
| ACTIVE，跨 socket－node 0 | +0.062 s (5/5) | +0.047 s (5/5) | +0.214 s (5/5) |
| PASSIVE，跨 socket－node 0 | +0.171 s (4/5) | +0.084 s (4/5) | +0.397 s (4/5) |

`/proc/<pid>/numa_maps` 的獨立診斷 run，在匿名 resident pages 的取樣峰值，最終版跨 socket 有 **27.3%／29.7%** 落在 node 1（ACTIVE／PASSIVE）；單 socket 最終版與原版幾乎全在 node 0。這支持 NUMA 放置與跨 socket 增量有關，但沒有標識 graph 的特定 pages，也沒有量遠端存取次數，故不是遠端存取的直接量測。跨 socket 的**原版**未連結 OpenMP，`taskset` 只給允許集合、主執行緒可能在其中遷移；因此原版對最終版的跨 socket 差值不拿來推 NUMA，以上只用最終版的交錯配對。

ACTIVE→PASSIVE 的**最終版等待策略交錯配對**（8 threads、各五對）沒有穩定的串行階段收益：node 0 的 packing 差值中位數 `0.000 s (2/5)`、consensus `+0.016 s (3/5)`；跨 socket packing `−0.001 s (2/5)`、consensus `−0.053 s (2/5)`。`OMP_WAIT_POLICY` 不是這批數據可確認的單一原因。

## 哪項優化引入代價？

以下逐項比較固定 node 0、8 threads；每格是 packing／consensus 增量，括號為五輪中變慢的次數。動態排程與平行初始化依賴 window parallelism，所以同時測「有／無初始化」背景，以免把交互作用錯當主效應。

| 開關（前→後） | ACTIVE pack | PASSIVE pack | ACTIVE consensus | PASSIVE consensus |
|:--|--:|--:|--:|--:|
| 原版→+Scan | +30 ms (5/5) | +13 ms (4/5) | −5 ms (0/5) | −2 ms (1/5) |
| Scan→+Windows | −10 ms (2/5) | +61 ms (5/5) | **+47 ms (5/5)** | **+10 ms (5/5)** |
| +Windows→+Dynamic | −8 ms (2/5) | +55 ms (4/5) | −21 ms (2/5) | −3 ms (2/5) |
| +Windows+Dynamic→+Init | +44 ms (4/5) | −29 ms (2/5) | −5 ms (1/5) | +122 ms (4/5) |
| +Windows→+Init（static） | −9 ms (1/5) | +52 ms (3/5) | −25 ms (0/5) | +28 ms (4/5) |
| +Windows+Init→+Dynamic | +39 ms (5/5) | −67 ms (2/5) | +7 ms (3/5) | +115 ms (4/5) |
| Windows+Dynamic+Init→+Scan | +26 ms (4/5) | +184 ms (4/5) | −12 ms (1/5) | +168 ms (4/5) |

**最明確的定位是 window parallelism 對後續串行 consensus 的代價**：在 Scan 背景下加入 Windows，兩種等待策略均 5/5 變慢；但增量從 +10 到 +47 ms，無法解釋最終版的全部退步。Packing 的各開關差值會隨等待策略與其他開關變號，尤其含 Dynamic／Init 的組合；目前不能誠實地指定單一開關造成全部 packing 退步。Scan 對 packing 的小幅增量雖多輪同向，Scan 並未直接改 packing 的 CPU 程式，不能由此推定 GPU scan 本身增加 CPU 指令量。輪內的 OpenMP 版本亦有偶發大慢值；原始資料和[開關圖](bench_3090_cpu_regression_ab.png)保留此變異。

同等細計時 build 的原版→最終版結果指出實際變慢的**工作位置**（各策略五對；正差數見括號）：

| 子階段 | ACTIVE 增量 | PASSIVE 增量 |
|:--|--:|--:|
| Graph packing | **+106 ms (5/5)** | **+60 ms (5/5)** |
| Read packing | +5 ms (5/5) | +1 ms (3/5) |
| Task descriptors | +2 ms (5/5) | <1 ms (3/5) |
| Consensus generation | **+85 ms (4/5)** | **+48 ms (5/5)** |
| Graph statistics | +27 ms (4/5) | +9 ms (5/5) |

Graph packing 與 consensus generation 是兩個最主要的退步位置；見[子階段圖](bench_3090_cpu_regression_substages.png)。這些是「哪段時間增加」的證據，尚不是 cache miss、頻寬或 allocator 的直接證據。平行寫入 graph 後由主執行緒串行讀取，可能使主核心的快取局部性變差；跨 socket 時還有 node 1 的頁面。兩者是**待驗證機制**，不能宣稱已證實 CPU memory-bound。

## 硬體計數器與限制

系統 `perf` 指令無法啟動：kernel 是 `5.15.0-130-generic`，已安裝的 `perf` wrapper 回報缺少對應的 `linux-tools-5.15.0-130-generic`。即使 `perf_event_paranoid=-1`，本次仍**沒有** cycles、instructions、IPC、cache misses 或 perf CPU migrations。`/proc/<pid>/task/*/sched` 的診斷取樣總遷移數約 6–16，包含執行緒建立／綁定且非階段別，不能代替 perf migrations。CPU governor 為 `schedutil`；診斷 run 的核心頻率取樣中位數約 **2.16–2.38 GHz**，跨 socket ACTIVE 最終版頻率較高仍較慢，因此頻率低落不能單獨解釋 socket 差值，但頻率並未固定，也不能排除其對單次波動的影響。`numactl` 不在此環境，使用 `taskset` 與 `/proc/numa_maps` 觀察，沒有強制 memory bind。

目前可支持的結論：**(1)** 先前兩個串行階段的退步可重現，(2) packing 主要是 graph packing、consensus 主要是 consensus generation，(3) window parallelism 對後續 consensus 有穩定的小幅代價，(4) 跨 socket 放大退步且觀察到 node 1 記憶體配置，(5) packing 的單一優化與底層硬體原因尚未唯一定位。即使如此，四項優化版在同等細計時的五對總時間仍比原版短：ACTIVE 配對中位數 `−2.704 s`，PASSIVE `−3.022 s`。

## 重現與資料

沿用既有 `parapoa` 環境，所有 build 使用相同 C++／CUDA 編譯器、Release、sm86；未修改核心演算法。下表 `1/0` 是 `PARAPOA_PARALLEL_SCAN`／`PARAPOA_PARALLEL_WINDOWS`／`PARAPOA_WINDOWS_DYNAMIC`／`PARAPOA_PARALLEL_INIT`／`PARAPOA_PROFILE_STAGES` 的 `ON/OFF`，可用 `cmake -S . -B <build> -DCMAKE_BUILD_TYPE=Release -DPARAPOA_CUDA_ARCHS=86 -D...` 設定，再以 `cmake --build <build> --target poa_gpu --parallel 8` 編譯。

| Build 目錄 | Scan / Windows / Dynamic / Init / Profile |
|:--|:--|
| `build` | 0 / 0 / 0 / 0 / 0 |
| `build_scan` | 1 / 0 / 0 / 0 / 0 |
| `build_scan_windows` | 1 / 1 / 0 / 0 / 0 |
| `build_scan_windows_dynamic` | 1 / 1 / 1 / 0 / 0 |
| `build_scan_windows_init` | 1 / 1 / 0 / 1 / 0 |
| `build_windows_dynamic_init` | 0 / 1 / 1 / 1 / 0 |
| `build_scan_windows_dynamic_init` | 1 / 1 / 1 / 1 / 0 |
| `build_profile` | 0 / 0 / 0 / 0 / 1 |
| `build_scan_windows_dynamic_init_profile` | 1 / 1 / 1 / 1 / 1 |

建好後依序執行：

```sh
python3 tools/bench_cpu_regression.py --phase matrix --repeats 3
python3 tools/bench_cpu_regression.py --phase ab --repeats 5
python3 tools/bench_cpu_regression.py --phase placement --repeats 5
python3 tools/bench_cpu_regression.py --phase policy --repeats 5
python3 tools/bench_cpu_regression.py --phase diagnostic
python3 tools/bench_cpu_substages.py --repeats 5
/usr/bin/python3 tools/summarize_cpu_regression.py
```

逐次 CSV：[matrix](bench_3090_cpu_regression_matrix_runs.csv)、[逐項 A/B](bench_3090_cpu_regression_ab_runs.csv)、[socket 配對](bench_3090_cpu_regression_placement_runs.csv)、[等待策略配對](bench_3090_cpu_regression_policy_runs.csv)、[NUMA／頻率診斷](bench_3090_cpu_regression_diagnostic_runs.csv)、[細計時](bench_3090_cpu_regression_substages_runs.csv)；[配對摘要](bench_3090_cpu_regression_paired.csv)。圖提供 [matrix PDF](bench_3090_cpu_regression_matrix.pdf)、[A/B PDF](bench_3090_cpu_regression_ab.pdf)、[子階段 PDF](bench_3090_cpu_regression_substages.pdf)。
