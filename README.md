# ParaPOA

Parallel Programming (NYCU, Fall 2026) final project：在 GPU 上平行化 Partial Order Alignment (POA)，並研究 snapshot-parallel POA（同一個 window 內 k 條 read 同時對齊同一版本的圖）的速度與準確度取捨。

**第一次接觸這個題目？先讀 [`docs/background.md`](docs/background.md)**：從定序、alignment 講到 POA 和我們的研究問題。

Proposal 在 [`proposal/`](proposal)。

## 需求

| | macOS | Linux | Windows |
|:--|:--|:--|:--|
| C++17 compiler | Xcode Command Line Tools | g++ ≥ 9 | Visual Studio 2022（勾選「使用 C++ 的桌面開發」） |
| CMake ≥ 3.18 | `brew install cmake` | `apt install cmake` | Visual Studio 內建，或 `winget install Kitware.CMake` |
| Python 3 | 內建 / brew | 內建 | `winget install Python.Python.3.12` |
| GPU 程式 | ✗（沒有 NVIDIA GPU） | CUDA Toolkit ≥ 11.5 + NVIDIA GPU | CUDA Toolkit ≥ 11.5 + NVIDIA GPU |

沒有 CUDA 的機器會自動只編譯 CPU 部分，不會報錯。

## 編譯與測試

macOS / Linux：

```bash
make          # = cmake -S . -B build && cmake --build build
make test     # 單元測試 + 小型 end-to-end 測試
```

Windows（PowerShell，或 Visual Studio 的 Developer PowerShell）：

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

執行檔都在 `build/bin/`（Windows 是 `build\bin\poa_seq.exe`）。

每次 push 到 GitHub，CI 會自動在 Linux、macOS、Windows 上編譯並測試 CPU 部分（`.github/workflows/ci.yml`）。

## GPU 環境

GPU 程式可以在任何 NVIDIA GPU 上開發；**正式的效能數據只在 lab server 的 RTX A6000 上量**，報告裡的數字才能互相比較。

### 在自己的 NVIDIA GPU 上

1. 安裝 [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)（建議 12.x）。Windows 要先裝 Visual Studio 2022，再裝 CUDA，CUDA 才會整合進 Visual Studio。
2. 照上面的指令編譯，CMake 會自動找到 CUDA。
3. 執行 `build/bin/gpu_check`（Windows：`build\bin\gpu_check.exe`），看到 `test kernel: OK` 就代表可以用。

預設會編譯給這些 GPU：

| 架構 | 代表 GPU |
|:--|:--|
| sm_75 Turing | RTX 20 系列、GTX 16 系列 |
| sm_80 / sm_86 Ampere | A100、RTX 30 系列、**RTX A6000** |
| sm_89 Ada | RTX 40 系列（需要 CUDA ≥ 11.8） |
| 更新的 GPU（如 RTX 50 系列） | 由 driver 在執行時從 sm_89 的 PTX 編譯 |

如果 `gpu_check` 出現 `no kernel image is available`，照它印出的指令指定架構重新編譯，例如：

```bash
cmake -S . -B build -DPARAPOA_CUDA_ARCHS=89   # 或 native：只編這台機器的 GPU（CMake ≥ 3.24）
```

### 在 lab server（RTX A6000）上

系統預設的 `nvcc` 是舊的 11.5，編譯前要先指定 CUDA 12.4：

```bash
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc   # 可以加進 ~/.bashrc
rm -rf build && make test
CUDA_VISIBLE_DEVICES=0 ./build/bin/gpu_check   # 機器有其他人在用，固定用 GPU 0
```

### 寫 GPU 程式的規則

不同 GPU 的硬體差很多（A6000 有 84 個 SM、48 GB；筆電 GPU 可能只有 20 幾個 SM、6 GB），所以程式**不能寫死 A6000 的數字**：

- SM 數量、shared memory 大小用 `cudaGetDeviceProperties` 查。
- 一次送多少 window 到 GPU，要依 `cudaMemGetInfo` 查到的剩餘記憶體決定。
- `gpu_check.cu` 示範了怎麼查這些值。

## 使用方式

```bash
# 1. 產生模擬資料：100 個 window，每個 window 30 條 read
python3 tools/simulate.py -o data/small --windows 100 --reads 30

# 2. 跑 sequential POA（k=1 就是標準 POA）
./build/bin/poa_seq -o data/small.k1.fa data/small.windows.txt

# 3. 跟真實序列比較準確度
./build/bin/poa_eval data/small.k1.fa data/small.truth.fa

# snapshot-parallel：每 4 條 read 對齊同一個版本的圖，再依序 fuse
./build/bin/poa_seq -k 4 -o data/small.k4.fa data/small.windows.txt
./build/bin/poa_eval data/small.k4.fa data/small.truth.fa   # 對真實序列的準確度
./build/bin/poa_eval data/small.k4.fa data/small.k1.fa      # 跟標準 POA 差多少
```

`poa_seq` 會在 stderr 印出各階段時間（align / fuse / toposort / consensus）。

`simulate.py` 的主要參數：`--window-len`、`--reads`（搭配 `--reads-max` 產生每個 window read 數不同的資料）、`--sub` / `--ins` / `--del`（read 錯誤率）、`--backbone-error`、`--seed`。

## 檔案格式

輸入（windows file）：

```
# 註解
W <window_id> <num_reads>
<backbone>
<read 1>
...
<read num_reads>
```

輸出與 truth 都是 FASTA，名稱為 `w<window_id>`。

## 程式結構

| 檔案 | 內容 |
|:-----|:-----|
| `src/graph.{hpp,cpp}` | POA 圖：fuse、拓樸排序、heaviest-bundle consensus |
| `src/align.{hpp,cpp}` | sequence-to-graph 全域對齊（DP + traceback） |
| `src/io.{hpp,cpp}` | 讀 windows file / FASTA |
| `src/poa_seq.cpp` | sequential POA 主程式（含 `-k` snapshot 模式） |
| `src/poa_eval.cpp` | 以 edit distance 比較兩個 FASTA |
| `tools/simulate.py` | 產生模擬資料 |
| `src/gpu/gpu_check.cu` | 確認 CUDA 和 GPU 可以用 |
| `tests/test_poa.cpp` | proposal 中的小例子 |
| `tests/e2e.py` | end-to-end 測試（模擬 → POA → 準確度 ≥ 99.5%） |

對齊的計分預設與 Racon 相同：match 3、mismatch −5、gap −4（linear gap）。

## 進度

- [x] Sequential POA baseline、模擬資料、準確度評估
- [ ] OpenMP CPU baseline（跨 window）
- [ ] 基本 GPU kernel（一個 block 一個 window）
- [ ] (A) work queue、(B) DP 平行化、(C) snapshot-parallel on GPU
- [ ] 與 spoa / abPOA / cudapoa 比較
