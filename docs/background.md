# 背景知識：POA 與 ParaPOA 在做什麼

給第一次接觸這個題目的組員。從定序講到 POA，再說明 ParaPOA 要解的問題。實驗中觀察到的現象和分析在 [observations.md](observations.md)。

推薦一起讀：[Understanding Partial Order Alignment](https://simpsonlab.github.io/2015/05/01/understanding-poa/)（Simpson Lab），用很少的數學講清楚 POA，第 3、4 節的內容跟它對應。

## 1. 定序與 read

DNA 可以看成只有 `A C G T` 四種字母的長字串（細菌約 500 萬字母，人類約 30 億）。定序機器沒辦法一次讀完，只能把 DNA 打斷成很多小段分別讀，每一段的結果叫一條 read。

Long-read 定序（Oxford Nanopore、PacBio）的 read 很長（數千到數萬字母），但錯誤率比短讀長高很多。錯誤有三種：

```
真實:  A C G T A
r1:    A C G T A     正確
r2:    A C T T A     替換（substitution）：G 被讀成 T
r3:    A C G A       缺失（deletion）：少了 T
                     另外還有插入（insertion）：多讀出不存在的字母
```

## 2. Consensus：多數決

同一段 DNA 讀很多次，每個位置投票，票數最多的字母就是答案，這個結果叫 consensus。這一步在 pipeline 中叫 polishing（例如 Racon、Medaka）。

但不能直接逐格投票：r3 少了一個字，後面的字全部錯位。所以要先對齊（alignment），插入空格讓相同的字母排在同一欄：

```
r1:  A C G T A
r3:  A C G - A
```

## 3. 兩條序列的對齊：DP

給分：對上 +1、對錯 −1、空格 −1，找總分最高的對齊方式。`H[i][j]` 是序列 1 的前 i 個字母和序列 2 的前 j 個字母對齊的最高分：

```
H[i][j] = max( H[i-1][j-1] + (相同 ? +1 : -1),   左上：兩個字母對在一起
               H[i-1][j]   - 1,                  上：序列 1 的字母對空格
               H[i][j-1]   - 1 )                  左：序列 2 的字母對空格
```

例：`ACGT` 對 `AGT`

```
        -   A   G   T
    -   0  -1  -2  -3
    A  -1   1   0  -1
    C  -2   0   0  -1
    G  -3  -1   1   0
    T  -4  -2   0   2    ← 最高分 2：ACGT / A-GT
```

每格只依賴上、左、左上三格；表格大小是「長度 × 長度」（500 × 500 = 25 萬格）。

## 4. POA：把很多條 read 壓成一張圖

### 為什麼用圖

`CCGCTTTTCCGC` 和 `CCGCAAAACCGC` 用字串對齊時，空格可以插在很多地方，好幾種排法都說得通。但它們想表達的是同一件事：前後的 CCGC 一樣，中間分岔成兩條路。用圖只有一種畫法：

```
                ┌→ T → T → T → T ─┐
C → C → G → C ──┤                 ├→ C → C → G → C
                └→ A → A → A → A ─┘
```

Partial Order Alignment 把處理過的 reads 存成一張 DAG：每個節點是一個字母，每條 read 是圖上的一條路徑，一個字母可以有好幾個前驅和後繼。

### 建圖：Align 和 Fuse

read 一條一條加入。每加入一條 read 做兩件事：

| 步驟 | 做什麼 | 會不會改圖 | 花費 |
|:--|:--|:--|:--|
| Align | 用 DP 算出 read 的每個字母對到圖上哪個節點 | 不會，只讀圖 | 很貴，約占總時間 95% |
| Fuse | 照對齊結果修改圖 | 會 | 很便宜，沿著路徑走一遍 |

Fuse 對 read 的每個字母：

| 情況 | 做法 |
|:--|:--|
| 跟對到的節點字母一樣 | 共用這個節點 |
| 跟對到的節點字母不一樣 | 先查這個節點的「同一欄」（aligned nodes）有沒有相同字母的節點，有就共用；沒有就新增，並登記到同一欄 |
| 沒有對到任何節點（插入） | 新增節點 |

最後把 read 走過的每條邊權重 +1（沒有這條邊就新增）。

例：圖是 `ACGTA`，加入 `ACTTA`（第 3 格 T 對到 G，不一樣）再加入 `ACGA`（跳過 T）：

```
A → C → G → T → A
     ↘ T' ↗              T' 跟 G 在同一欄
         G ──────→ A
```

Consensus 是權重最重的路徑（這裡是 `ACGTA`）：照拓樸順序走，每個節點保留權重最大的進入邊，再從分數最高的節點往回走。

### 對齊到圖的 DP

跟第 3 節一樣，只是表格的 row 變成圖上的節點（照拓樸順序排），「上一個 row」變成「所有前驅節點的 row」：

```
H[v][j] = max( max over 前驅 p:  H[p][j-1] + 對上分數,
               max over 前驅 p:  H[p][j]   + gap,
               H[v][j-1] + gap )
```

前驅的 row 在表格裡不一定相鄰。程式上只是多一個跑過所有前驅的迴圈（`src/align.cpp`）。

因為圖沒有天生的順序，DP 前要先做拓樸排序；每 fuse 一條 read 圖就會改變，要重新排序。

## 5. 一個 window 是一張不斷長大的圖

一個 window 只有一張圖，每加一條 read 就改一次。把每個版本編號：

```
G0 = backbone
  │  r1 對齊到 G0，fuse
G1
  │  r2 對齊到 G1，fuse
G2
  │  ...
G30 → 取 consensus
```

標準 POA 規定第 i 條 read 要對齊到 G(i−1)，而 G(i−1) 要等前一條 read 的 DP 和 fuse 都做完才存在。所以同一個 window 裡的 read 只能一條一條來。

要分清楚兩種依賴：

- 同一張 DP 表裡格子之間的依賴：真的存在，要等前驅的 row 和左邊那格算完。
- read 之間的依賴：read 2 的 DP 不需要 read 1 的 DP 表裡任何數值，read 1 的表算完就丟了。read 2 需要的只是圖（用來決定 DP 表有哪些 row）。read 之間的依賴其實只是「read 2 想看到 read 1 新增的節點」。

為什麼標準 POA 堅持用最新的圖？為了準確度。read 2 看得到 read 1 新增的節點，如果它在同一個位置有同樣的變化，就能共用節點、累積票數。不是因為用舊的圖就不能跑：圖只會新增、從不刪除節點和邊，對舊圖算出的路徑在新圖上都還在，照樣可以 fuse。

不同 window 是不同的圖，彼此完全獨立，本來就能平行。

## 6. ParaPOA 要解的問題

可以分成三層：

| 層 | 問題 | 性質 |
|:--|:--|:--|
| 1 | POA 很慢，是 long-read polishing 的瓶頸（DP 占約 95%） | 為什麼要做 |
| 2 | 怎麼把 POA 的三個平行層級對應到 GPU 的 block 和 thread | 工程問題 |
| 3 | 同一個 window 的 read 必須依序加入，這個限制能不能放寬？放寬後能換到多少加速、損失多少準確度？ | 研究問題（我們的貢獻） |

POA 的三個平行層級：

| 層級 | 現有做法 | 難點 | ParaPOA |
|:--|:--|:--|:--|
| (A) 跨 window | Racon（CPU）、cudapoa（GPU） | window 大小不一 → load imbalance | 所有 window 一起推進；大型 alignment 任務集使用 persistent warp work queue，CPU 依序 fuse |
| (B) 一張 DP 表內部 | spoa、abPOA（SIMD）、GPU anti-diagonal | row 依賴所有前驅；左邊那格是序列依賴 | 每個 alignment 使用一個 warp；用 shuffle prefix scan 解開 row 內左向依賴 |
| (C) 跨 read | 沒有人做 | read 必須依序加入 | snapshot-parallel POA |

## 7. Snapshot-parallel POA

讓 k 條 read 同時對齊到同一個版本的圖（snapshot），再依序 fuse：

```
標準 POA：   r1[==DP==]F r2[==DP==]F r3[==DP==]F r4[==DP==]F

k = 2：      r1[==DP==]FF  r3[==DP==]FF
             r2[==DP==]    r4[==DP==]          ← DP 同時算，fuse 依序做
              都用 G0        都用 G2
```

一組 k 條 read 的流程：

1. DP：k 條 read 同時對齊到同一張圖。DP 只讀圖，可以平行（GPU 上是 k 個獨立 warp 任務）。
2. Fuse：r1 → r2 → … → rk 依序做。fuse 會改圖，不能同時做。
3. 拓樸排序：整組只做一次（標準 POA 是每條 read 一次）。
4. 下一組對齊到更新後的圖。

所以一個 window 裡有兩層平行：k 張 DP 表同時算（snapshot），每張表內部再由 block 裡的 threads 分工。

### 舊的是圖，不是 DP 表

k 越大，一組裡後面的 read 對齊到的圖越舊：第 j 條 read 漏看了同組前面 j−1 條 read 的變化，第 1 條 read 看到的就是最新的圖。每組結束後圖會更新到最新，所以最多只舊 k−1 條 read，不會一直累積。

### 代價

同一組的 read 看不到彼此的變化，會造成：

- 重複節點：兩條 read 在同一個地方有同樣的插入，各自新增一個節點，票被拆散。
- DP 路徑不同：如果看得到新節點，DP 可能會選另一條對齊路徑。

例：真實序列 `ACGCTA`，backbone 少了 C（`ACGTA`），r2、r3 都是 `ACGCTA`：

```
標準 POA：r2 新增 C*，r3 對上 C*             → C* 有 2 票
k = 2：  r2、r3 都看不到 C*，各自新增一個 C   → C* 1 票、C** 1 票
```

替換不會有這個問題：兩條 read 都把 G 讀成 T 時，第二條 read fuse 時會在 G 的同一欄找到第一條 read 剛建的 T 並共用。插入沒有「對到的節點」，沒有同一欄可以查，所以重複節點主要來自插入。詳細分析和可能的改良見 [observations.md](observations.md#5-重複節點從哪來)。

### 研究問題

k 越大，可平行的工作越多，但重複節點和不同的對齊路徑可能讓準確度下降。k 開多大最划算？

實驗結果見 [observations.md](observations.md) 和 [results/](../results/README.md)。

## 8. 相關工作

- spoa / Racon：CPU SIMD POA，Racon 用它做 polishing。
- abPOA：SIMD + adaptive banding（只算對齊路徑附近的格子）。
- cudapoa（NVIDIA GenomeWorks）：GPU POA，一個 block 處理一個 window，read 依序加入。
- linearPOA（2026 preprint）：divide-and-conquer 平行化單一 alignment，省記憶體；read 仍依序加入。
- POA graph-to-graph alignment（Lee 等人）：可以把兩張 POA 圖合併，理論上也能做跨 read 平行（分組建圖再合併）。但合併本身是很貴的 DP（圖 × 圖），snapshot 的 fuse 只是沿著路徑走一遍。
- Hogwild!、stale-synchronous parallelism：ML 中「用稍舊的資料換平行度」的同類思路。

原始論文：Lee, Grasso, Sharlow (2002) *Multiple sequence alignment using partial order graphs*；Lee (2003) *Generating consensus sequences from partial order multiple sequence alignment graphs*。完整的設計與參考文獻見 [proposal/](../proposal)。
