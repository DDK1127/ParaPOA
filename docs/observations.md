# 實驗現象與分析

實驗中觀察到的現象和原因。背景知識見 [background.md](background.md)，完整數據見 [results/](../results/README.md)。

除非另外註明，數據都來自模擬資料（`tools/simulate.py`，500 bp window，read 錯誤率約 10%），在 lab server 的 RTX A6000 上量測。

下列 A6000 數據使用優化前、由單一 thread 處理 row 左向依賴的 GPU 版本。現行程式已改為 warp prefix scan；RTX 3060／WSL 的前後比較見 [results](../results/README.md#warp-prefix-scan-on-rtx-3060wsl)，兩種 GPU 的數據應分開解讀。

GPU 也支援 packed 16-bit DP scores：在可保證分數範圍安全時，每次存取兩個 16-bit 分數；DP 運算仍使用 32-bit。長 read 或大 scoring 參數超出保守範圍時自動使用 32-bit。配置量與完整矩陣比較見 [16-bit 結果](../results/README.md#packed-16-bit-dp-scores)。

現行 GPU alignment work queue 使用四個 warp workers 共用一個 persistent block，各 worker 透過 atomic counter 取任務並重用自己的 DP 工作區。CPU fusion 與 snapshot 分組順序維持原樣。RTX 3060 的量測顯示部分大型任務集有總時間收益；另一些情境只改善 kernel 或記憶體，詳細數據見 [queue 結果](../results/README.md#gpu-alignment-work-queue)。

## 1. DP 是瓶頸

CPU 版本的時間分布（2,000 個 window × 30 條 read）：

| 階段 | 占比 |
|:--|--:|
| align（DP） | 94.4% |
| fuse | 1.5% |
| 拓樸排序、consensus | 其餘 |

所以平行化的重點是 DP。另外，圖會長到約 1,000～1,200 個節點，大約是 window 長度的兩倍，因為每條 read 的錯誤都會長出新節點。一次 alignment 的 DP 表約 1,200 × 500 格，用 int32 約 2.4 MB，這決定了 GPU 一次能放多少個 alignment。

## 2. GPU 的加速

| 資料集 | CPU 總時間 | GPU k=1 總時間 | DP 加速 | 總加速 |
|:--|--:|--:|--:|--:|
| many-windows（2,000 × 30） | 29.99 s | 7.17 s | 11.8× | 4.2× |
| few-windows（50 × 200） | 10.81 s | 7.66 s | 1.6× | 1.4× |
| varied-reads（1,000 × 5～120） | 49.44 s | 11.42 s | 11.6× | 4.3× |

GPU k=1 的輸出跟 CPU 逐 byte 相同。

兩個瓶頸：

- window 少時，GPU 幾乎沒有比較快。每個 alignment 只有一個 block，而 block 裡每個 row 的「左邊那格」依賴是由一個 thread 依序算的，單一 alignment 的速度跟一顆 CPU 核心差不多。window 少時沒有足夠的 alignment 能同時跑。解法：parallel prefix scan。
- window 多時，CPU 端（打包資料、fuse、拓樸排序）占 GPU 版總時間約一半。DP 變快之後，原本只占 5% 的工作變成主要成本（Amdahl's law）。解法：CPU 端用多執行緒同時處理多個 window。

## 3. k 什麼時候有用

DP 時間相對 GPU k=1 的加速：

| k | many-windows | few-windows | varied-reads |
|:-:|--:|--:|--:|
| 2 | 1.0× | 2.0× | 1.0× |
| 4 | 1.0× | 3.9× | 1.1× |
| 8 | 1.1× | 7.3× | 1.1× |
| 16 | - | 8.4× | - |

（k=16 只在 few-windows 上單獨量過一次。）

k 提高的是可平行工作的上限，實際能用到多少，要看 GPU 還有沒有閒置：

- window 多時，「每個 alignment 一個 block」光靠跨 window 就已經把 GPU 塞滿了，多開 k 倍的 block 只是排隊。
- window 少時 GPU 有空閒，k 倍的 block 能真的同時跑，加速接近線性，直到 k 大到把 GPU 塞滿（k=8 → 7.3×，k=16 → 8.4×）。
- varied-reads 的原始預期是：read 特別多的 window 會拖尾，k 可以縮短拖尾。結果只快 1.1×，因為只剩少數長 window 在跑的那幾步，占總時間的比例很小。

所以 (C) 的動機要講精確：它在「window 少、read 多」時最有效，例如只定序一小段區域但讀非常多次。這類應用的實際覆蓋度要找文獻確認。

### window 多時，總時間為什麼還是會隨 k 變快

many-windows 的 DP 時間幾乎不變，但總時間從 7.17 s（k=1）降到 4.58 s（k=8）。原因不在 GPU：每 fuse 完一組才做一次拓樸排序，排序次數變成 1/k；每一步要打包上傳的圖也變少。這是 CPU 端的效果，報告裡要跟 GPU 的平行化分開講。

## 4. 準確度

對真實序列的 identity：

| k | many-windows | few-windows | varied-reads |
|:-:|--:|--:|--:|
| 1 | 99.817% | 99.616% | 99.729% |
| 2 | 99.815% | 99.628% | 99.726% |
| 4 | 99.815% | 99.624% | 99.723% |
| 8 | 99.811% | 99.588% | 99.701% |

k=8 時最多降 0.03 個百分點；k=16（few-windows）降 0.08 個百分點。k ≤ 4 時的差異小到可以視為誤差。

### 結果不同，不等於變差

k=8 時，consensus 跟 k=1 不同的 window 有 24%～39%。但標準 POA 本身就沒有唯一的正確答案：把 read 的順序打亂，結果也會不同。

200 個 window × 30 條 read（`simulate.py --windows 200 --reads 30 --seed 5`，CPU）：

| 做法 | consensus 跟原本順序相同的 window | identity |
|:--|--:|--:|
| 標準 POA，原本順序 | 100% | 99.816% |
| 標準 POA，順序打亂（seed 1） | 65.0% | 99.822% |
| 標準 POA，順序打亂（seed 2） | 53.5% | 99.831% |
| snapshot k=4，原本順序 | 83.0% | 99.816% |

重現方式：

```bash
python3 tools/simulate.py -o data/order --windows 200 --reads 30 --seed 5
python3 tools/shuffle_reads.py data/order.windows.txt data/order.shuf1.windows.txt --seed 1
./build/bin/poa_seq -o data/order.k1.fa data/order.windows.txt
./build/bin/poa_seq -o data/order.shuf1.fa data/order.shuf1.windows.txt
./build/bin/poa_eval data/order.shuf1.fa data/order.k1.fa      # same as original order
./build/bin/poa_eval data/order.shuf1.fa data/order.truth.fa   # identity
```

只是換個順序，就有 35%～47% 的 window 結果不同，但準確度幾乎一樣：不同的結果大多只是在少數有爭議的位置選了不同的字母。snapshot k=4 造成的差異（17%）比換順序還小。

所以評估 snapshot 時，要看的是跟真實序列比準確度有沒有變差，而不是跟 k=1 的結果是否完全相同。「打亂順序造成的差異」可以當成 POA 本來就有的雜訊基準。

另外，snapshot 的分組和 fuse 順序是固定的，同樣的輸入和 k 每次都得到同樣的結果。

## 5. 重複節點從哪來

`CountDuplicateNodes` 把「字母相同、而且共享一個前驅和一個後繼」的節點算成重複。重複節點的比例大致隨 k 線性增加：

| k | many-windows | few-windows | varied-reads |
|:-:|--:|--:|--:|
| 1 | 0.02% | 1.06% | 0.24% |
| 2 | 0.73% | 1.73% | 0.97% |
| 4 | 1.91% | 3.01% | 2.23% |
| 8 | 3.94% | 5.25% | 4.49% |

但準確度掉得很慢。多數重複節點出現在本來就只有少數 read 支持的錯誤分支上，就算票被拆散，也不影響 consensus 選哪條路。

（k=1 也有少量重複，原因還沒確認，可能是相同的插入在不同 read 中被 DP 放在不同位置。）

### 哪些重複能靠 fuse 避免

| 重複的來源 | 目前的 fuse | 改良後的 fuse（未實作） |
|:--|:--:|:--:|
| 替換 | 已避免 | 已避免 |
| 插入，位置相同 | 會重複 | 可避免 |
| 插入，位置不同（例如重複字母區） | 會重複 | 會重複 |
| DP 路徑本身不同 | 無法處理 | 無法處理 |

- 替換：DP 結果會說明「這個字母對到哪個節點」，fuse 可以去那個節點的同一欄查。同組前一條 read 剛建的節點已經登記在同一欄，所以會被共用。
- 插入：沒有對到任何節點，沒有同一欄可以查，只能新增。

改良的想法：插入雖然沒有對到的節點，但有前一個節點。fuse 插入的字母時，查前一個節點的後繼裡，有沒有字母相同、而且是這一組開始後才建立的節點（這條 read 在 DP 時看不到的節點），有就共用。只限「這一組才建的」節點，是因為圖上原本就有的節點，DP 看得到卻沒選，一定有原因，不應該硬併。實作上只要記住每組開始時圖的節點數，編號比它大的就是這一組建的。這只改 CPU 上的 fuse，不影響 GPU。

救不回來的情況：

- 插入位置不同：例如 `GAAAT` 讀成 `GAAAAT`，多出的 A 放在哪個 A 後面分數都一樣，兩條 read 的 DP 可能各選不同位置，前一個節點不同，就查不到彼此。真實 ONT 資料最常在重複字母區出錯，所以這種情況在真實資料上會比模擬資料多。
- DP 路徑不同：合併節點只能修正票被拆散，改變不了 DP 當初選的路徑。這是 snapshot 的本質代價。

## 6. 限制與待做的實驗

- 上面的模擬資料錯誤是均勻分布的，而真實資料的錯誤偏向重複字母區。已用 Badread（E. coli 序列）和加重重複字母錯誤的模擬資料驗證：snapshot 的代價沒有因此明顯變大，k=2、4 最多多 0.7 個錯誤 / 10 kb，k=8 在 30 條 read 時最多多 2.6 個錯誤 / 10 kb。k 接近 read 數時準確度才會大幅下降。詳見 [results/badread](../results/badread/README.md)。這些仍是模擬的 read，還沒有用真實定序資料驗證。
- 「window 少、read 多」的實際應用情境和覆蓋度，要找文獻支持。
- 每個 window 有 200 條 read 時，identity（99.6%）反而比 30 條 read（99.8%）低。原因是 window 兩端多出來的字母：consensus 取總權重最高的路徑，會把兩端只有少數 read 支持的插入也算進去，read 越多越容易出現。不看兩端各 20 個字母時，兩者都在 99.9% 以上。修剪兩端低覆蓋的部分應可避免（未實作）。
