# M1 開發紀錄：自動估計週期 w

本檔如實記錄 M1 的實作過程，供期末報告使用。每一步依序記錄：日期、做了什麼、發現的問題、決策（誰決定、理由）、驗收結果。未完成或未驗證的項目明確標示。

---

## 步驟 0：閱讀規格與現有程式（2026-12-04）

### 做了什麼
- 閱讀 `spec.md` 的「共同設定」與「M1」兩節。
- 閱讀 `run_longExp.py`、`exp/exp_main.py`、`models/SparseTSF.py`、`data_provider/data_factory.py`、`data_provider/data_loader.py`、`utils/tools.py`、`scripts/SparseTSF/linear/etth1.sh`。

### 發現（與 CLAUDE.md／預期不同之處）
| 項目 | 實際狀況 |
| --- | --- |
| spec 位置 | 在專題根目錄 `spec.md`，不是 `docs/spec.md` |
| 版本控制 | （更正，見步驟 0.5）原先記錄「不是 git repo」有誤：當時只用 `ls` 未列隱藏檔。實際上 `SparseTSF/` 是官方 repo 的 clone，已有 `m1-auto-period` 分支，但只有指向官方的 `upstream` remote，沒有小組 remote |
| 資料集 | `dataset/` 不存在；腳本預期 `--root_path ./dataset/`、檔名如 `ETTh1.csv` |
| 測試集 drop_last | `data_provider/data_factory.py` 中 test 已是 `drop_last = False  # fix bug`，已符合規定 |
| 裁切規則 | `models/SparseTSF.py` 仍用 `seq_len // period_len`、`pred_len // period_len`，w 不整除 L 或 H 時 reshape 會出錯 |
| 種子 | `run_longExp.py` 使用 `range(2023, 2033)`，與 spec 規定的 0、1、2 不符 |
| 結果紀錄 | 只寫 `result.txt`，尚無 `results.csv` |
| CPU 相容 | `exp/exp_main.py` 載入最佳模型用 `map_location="cuda:0"`，無 GPU 時會失敗 |
| 驗證損失取得 | `exp.train()` 只回傳模型，不回傳最佳驗證損失；`exp.test()` 不回傳 MSE |

### 接入方案（已提出）
1. `auto_period.py`：純 numpy，`estimate_period(train, L, k=5, acf_thr=0.3, harm_ratio=0.9, long_thr=48)`，回傳 `w`、`confidence`、`candidates`、`no_period`、`final_candidates`。
2. 訓練集來源：`data_provider(args, 'train')` 的 `data_set.data_x`（train 的 border1 = 0，正好只含訓練段；已用訓練集 scaler 標準化）。
3. `run_longExp.py` 新增 `--auto_period`、`--ap_k`；開啟時先估計，再對多個候選以 H = 96、種子 0 各訓練一次，用 `exp.vali()` 在驗證集取 MSE 最低者，結果快取到 `auto_period_cache/{data}_L{seq_len}.json`（含訓練次數），不需改 `exp_main.py` 的訓練流程。

### 決策（使用者 2026-12-04 確認）
- 在 `run_longExp.py` 加 `--seed` 參數，以符合 spec 的種子 0、1、2。
- `results.csv` 由 M1 先自行寫入（不等成員 A 的工具），欄位依 spec。
- 修正 `exp_main.py` 的 `map_location="cuda:0"`，改為依實際裝置載入。

### 尚待決定
- 超長週期展開成因數後超過 5 個時如何取 5 個：提議依各因數 lag 在訓練集上的 ACF 取前 5，尚未獲確認。

---

## 步驟 0.5：版本控制與環境確認（2026-12-04）

### git 現況（以 `git remote -v`、`git branch -a`、`git status` 確認）
- `SparseTSF/` 是 `https://github.com/lss-1138/SparseTSF.git` 的 clone，remote 名稱為 `upstream`。
- 本機分支：`main`、`m1-auto-period`（目前所在，尚無新 commit）；最新 commit 為官方的 `956823c`。
- 沒有小組 repo 的 remote；本機沒有安裝 GitHub CLI（`gh`）。
- 未追蹤檔案：只有本紀錄檔。
- 待辦：取得小組 repo 網址後加為 `origin`，推送 `m1-auto-period`（推送前需使用者確認）。
- 後續（同日）：使用者安裝了 gh 2.106.1，但尚未登入（`gh auth status`：not logged in）；登入需由使用者本人執行 `gh auth login`。已提出小組 repo 建立方式與資料夾結構調整方案，等待確認，尚未執行。
- 現有 `.gitignore` 已排除 `dataset/`、`*.pth`、`result.txt`、`results/`、`test_results/`、`logs/`，但沒有排除 `checkpoints/`。

### 環境（以實際指令確認，已同步更新 CLAUDE.md）
- Python 3.12.1（`C:\Python312\python.exe`），本機沒有 conda，不用虛擬環境。CLAUDE.md 原寫的 Python 3.10 / conda `sparsetsf` 與實際不符。
- torch 2.6.0+cu126、numpy 1.26.3、pandas 1.5.3、scikit-learn 1.4.2、matplotlib 3.9.0。
- GPU：NVIDIA GeForce RTX 3070（8 GB），CUDA 可用。
- 資料集 `SparseTSF/dataset/` 尚未放入。

---

## 步驟 0.6：小組 repo 與資料夾結構（2026-12-04）

### 決策（使用者確認）
- 小組 repo 放在 GitHub 帳號 `OHoln`，設為**私人**。因為 GitHub 上公開 repo 的 fork 不能改成私人，所以不用 `gh repo fork`，改成先建立空的私人 repo，再推送本機歷史（官方 commit 歷史會保留，但 GitHub 上不會顯示「forked from」）。
- repo 名稱：`SparseTSF`（由 Claude 選定）。
- `main` 維持與官方一致；M1 的所有改動放在 `m1-auto-period` 分支。
- 結構原則：官方程式碼不搬也不改名，以免組員合併時衝突；只新增或整理 M1 相關檔案。

### 實際執行的變更
- `final/spec.md` → `SparseTSF/docs/spec.md`（全組共用的規格）。
- `SparseTSF/M1_開發紀錄.md` → `SparseTSF/docs/M1_devlog.md`（依使用者同意改為全英文檔名，避免 git 顯示中文跳脫碼）。
- `.gitignore` 新增 `checkpoints/`。
- `final/CLAUDE.md`（不進 git，屬個人指示）：spec 路徑改為 `SparseTSF/docs/spec.md`，註明路徑都相對於 repo 根目錄，並加入開發紀錄位置與 remote 設定。
- commit `9635f09`（在 `m1-auto-period` 上）：加入 `docs/spec.md`、`docs/M1_devlog.md` 與 `.gitignore` 的變更。
- 用 `gh repo create OHoln/SparseTSF --private` 建立 repo，並以 `gh repo view` 確認為 PRIVATE、目前是空的；加為 `origin`，保留 `upstream`。
- 使用者確認後推送 `main`（`956823c`，與官方相同）和 `m1-auto-period`（`9635f09`）到 `origin`，兩個分支都已設定追蹤遠端；以 `git ls-remote` 確認遠端有這兩個分支，預設分支為 `main`。組員尚未加為 collaborator（需使用者在 GitHub 網頁操作）。
- 規劃中但尚未建立的項目（git 不追蹤空資料夾，等實際有檔案時才建立）：`auto_period.py`、`tests/`、`scripts/M1/`、`results.csv`、`auto_period_cache/`。

---

## 步驟 1：裁切規則（L 不整除 w）

使用者已同意改法（2026-12-04），並要求先處理 git 與環境（步驟 0.5、0.6）再實作。狀態：**已實作，單元測試通過；尚未在真實資料上訓練。**

（過程紀錄：最初把原始檔備份到 Claude 的暫存區當比對基準；實作時改成在測試檔內放一份官方 commit `956823c` 的原始模型凍結副本，讓比對可重現，不依賴暫存檔。）

### 問題重現（修改前）
原始模型在 L = 720 時，w = 7 或 17 會直接報錯：
- w = 7：`RuntimeError: shape '[-1, 102, 7]' is invalid for input of size 10080`
- w = 17：`RuntimeError: shape '[-1, 42, 17]' is invalid for input of size 10080`

### 修改內容（`models/SparseTSF.py`，commit `dc2e3fc`）
- `__init__`：
  - `seg_num_x = L // w`（n）
  - `seg_num_y = ceil(H / w)`（m，原本是 `H // w`）
  - 新增 `x_len = n·w`、`y_len = m·w`
  - 加上 `assert 1 <= w <= L`
  - 卷積核 `1 + 2*(w//2)` 與 padding `w//2` 不變。
- `forward`：
  1. 先取 `x[:, -x_len:, :]`，只保留最近 n·w 點，平均值也只用這段計算。
  2. 卷積與 reshape 改用 `x_len`。
  3. 上採樣 reshape 成 `y_len` 後，取前 H 點。
- w 同時整除 L 與 H 時，`x_len = L`、`y_len = H`，切片不改變任何值，運算與原版完全相同。

### 驗證（`tests/test_crop_rule.py`，執行 `python tests/test_crop_rule.py`，CPU）
結果 4/4 通過：
| 測試 | 內容 | 結果 |
| --- | --- | --- |
| w = 24 與原版一致 | L = 720，H ∈ {96, 192, 336, 720}，linear 與 mlp；相同權重下 forward 輸出 `torch.equal`，且同步做 5 步 Adam（lr 0.02）後所有參數仍 `torch.equal` | 通過 |
| 不整除的 w | w ∈ {7, 17, 5, 23, 25, 48, 168}，H ∈ {96, 720}，linear 與 mlp：輸出形狀 (B, H, C)、linear 權重形狀 (m, n)、卷積核大小正確；合成週期資料上訓練 30 步，loss 有限且下降 | 通過 |
| 只用最後 n·w 點 | w = 7、17：只改動被裁掉的最前 6 點，輸出不變 | 通過 |
| 單通道 | enc_in = 1（對應 `--features S`），w = 17 | 通過 |

### 限制與未驗證
- 測試只在 CPU 上做；CUDA 上的卷積不保證逐位元確定，所以 GPU 上的「完全一致」沒有另外驗證。
- `dataset/` 尚未放入，還沒用 `run_longExp.py` 在 ETTh1 上實際訓練 w = 7、17。資料放入後要補跑並記錄。
- CLAUDE.md 要求通知成員 A 裁切規則已完成，避免重複實作：已寫在 commit 訊息，**實際通知 A 由使用者負責**。
- 小插曲：第一次提交（`dc2e3fc`）時，開發紀錄的這段更新因為文字比對失敗沒寫進去，所以另外補了一個 commit。
- 使用者確認後，已將 `dc2e3fc`、`9972cc0` 推送到 `origin/m1-auto-period`；以 `git ls-remote` 確認遠端分支指向 `9972cc0`。（這一行本身會隨下一步一起 commit。）

---

## 步驟 2：auto_period.py 與合成資料測試

狀態：**已實作，合成資料測試 10/10 通過；閾值已定案為 ACF 0.2、諧波 0.9、超長週期 48（見本節最後）。尚未用真實資料。**

### 規劃前確認的事實
- 官方腳本的 `period_len`：ETTh1、ETTh2、Electricity、Traffic 為 24；ETTm1、ETTm2、Weather、Solar 為 4。所以比較組「論文預設 w」在 ETTm1、Weather 上是 4，不是 96、144。
- repo 沒有 Exchange 的腳本；Exchange 要用 `--data custom`、`exchange_rate.csv`，留到「其他資料集」步驟再處理。

### spec 沒寫清楚、需要決定的地方（已向使用者提出）
1. 多個候選都通過驗證時（例如 24 與 168），「主週期」怎麼選：提議依 FFT 振幅排名，不依 ACF。理由：168 是 24 的倍數，ACF(168) 通常比 ACF(24) 高，依 ACF 會選到 168，與驗收標準「ETTh1 主週期為 24」衝突。
2. 超長週期展開成因數後超過 5 個時，怎麼取 5 個：步驟 0 曾提議依 ACF 取前 5，但進一步分析後發現，小 lag 的 ACF 主要反映序列的平滑程度，依 ACF 排序幾乎等於選最小的 5 個因數。改提出三個選項讓使用者決定。
3. 一階差分會放大高頻（增益 2·sin(πf/T)），可能讓短週期的雜訊峰排到前面。先照 spec 做，在合成資料上量測是否造成誤判，再決定是否需要處理；不在規劃階段先改演算法。

### 使用者決定（2026-12-04）
- 主週期依 FFT 振幅（合併後整組的最大振幅）排名。
- 超長週期的因數取 2–24 之間最大的 5 個（96 → 24、16、12、8、6；144 → 24、18、16、12、9）。

### 新增檔案
- `auto_period.py`：`estimate_period(train, L, k=5, acf_thr=0.3, harm_ratio=0.9, long_thr=48, max_divisor=24, max_final=5, refine=True)`，回傳 `PeriodResult`（`w`、`confidence`、`no_period`、`detected_period`、`final_candidates`、`candidates`、`params`）。只用 numpy；也可用命令列對 CSV 執行。
- `tests/synthetic.py`：合成資料產生器（週期＋諧波＋雜訊＋線性趨勢＋隨機漂移，各通道尺度與偏移不同；隨機漫步；AR(1)）。
- `tests/test_auto_period.py`：10 項測試，每個情境 20 個種子（長序列 5 個）。
- `scripts/M1/tune_auto_period.py`：閾值網格，輸出 `docs/M1_threshold_grid.csv`。

### 實作細節（spec 沒寫、由實作決定的部分）
- 差分後先對每個通道做 z-score 再乘 Hann 窗，避免量級大的通道主導平均振幅；常數通道會先剔除。
- p = round(N / f) 的 N 用差分後的長度（T − 1）。
- ACF：每個通道先 z-score，用 FFT（補零到 2T 以上）計算有偏估計，再跨通道平均。局部最大定義為 ACF(p) ≥ ACF(p−1) 且 ACF(p) ≥ ACF(p+1)。
- 諧波合併：由小到大檢查，先看 2p 再看 3p，容許 ±1；可串接（例如 6 → 12 → 24）。
- **與 spec 的差異：`refine` 選項（預設開啟）。** 長週期的 FFT 格點很粗（p = 168、N = 8639 時，相鄰格點換算的週期差約 3），round(N/f) 會得到 166 或 169，而不是 168。開啟後，若半格寬 round(p²/2N) ≥ 1，就在該範圍內改取 ACF 最高的 lag。`refine=False` 則完全照 spec。

### 過程中的錯誤與更正（如實記錄）
1. **refine 的第一版有 bug**：當時用 `max(1, ceil(p²/2N))`，所以短週期也會在 ±1 內被移動。結果 12 被移到 11、8 被移到 7（因為 ACF 在 12、8 是谷底，鄰居較高）。改成 `round(p²/2N)`，0 時不移動，並新增 `test_refine_never_moves_short_periods`。
2. **諧波合併測試原本是空測試**：第一版 `test_harmonic_merge_12_into_24` 只在「12 有通過驗證」時才檢查。但在預設合成資料裡，12 的 ACF 是谷底、從來不會通過，所以合併的程式碼根本沒被執行，測試卻顯示 PASS。後來加入「一天兩個高峰」的情境（諧波振幅 0.4、1.0，讓 12 成為最強的 FFT 峰並通過 ACF），並要求合併路徑一定要被觸發。20 個種子都正確把 12 併入 24。
3. **原本規劃的「24+168 時 168 也要被偵測到」做不到**：第一次跑測試時這項失敗。檢查後發現，FFT 候選前 5 名是 24、12、8（24 的諧波）以及 2、3（高頻雜訊）。168 的峰排在第 9–10 名（5 個種子），因為一階差分對週期 p 的增益約為 2·sin(π/p)：p = 168 只有約 0.037，p = 24 約 0.26，而接近 p = 2 的雜訊會被放大到接近 2。這正是規劃時列出的風險 3。spec 的驗收標準只要求主週期判定正確（24），這一項通過；「168 也要找到」是規劃時自己加的較嚴格標準，**目前做不到**，已改成在網格腳本裡當作診斷數字，不列為測試斷言。

### 測試結果（`python tests/test_auto_period.py`，10/10 通過）
| 測試 | 結果 |
| --- | --- |
| 週期 24（20 個種子）→ w = 24 | 通過 |
| 24 + 168（20 個種子）→ 主週期 24 | 通過（168 未被偵測，見上） |
| 一天兩個高峰 → 12 併入 24 | 通過 |
| 隨機漫步、AR(1)（各 20 個種子）→ no_period、w = 2 | 通過 |
| 週期 96（T = 34560）→ 偵測 96，候選 24、16、12、8、6 | 通過 |
| 週期 144（T = 36887）→ 偵測 144，候選 24、18、16、12、9 | 通過 |
| refine 不移動短週期、輸出格式、單通道與常數通道 | 通過 |

### 閾值網格（`python scripts/M1/tune_auto_period.py`，合成資料，每格 20 個種子）
雜訊強度 0.5、1.0、2.0（基頻振幅約為 1）。準確率：
| acf_thr | 雜訊 0.5 | 雜訊 1.0 | 雜訊 2.0 | 無週期情境 |
| --- | --- | --- | --- | --- |
| 0.2 | 1.00 | 1.00 | 0.50–0.90 | 1.00 |
| 0.3（初始） | 1.00 | 1.00 | **0.00** | 1.00 |
| 0.4 | 1.00 | 1.00 | 0.00 | 1.00 |

- 雜訊 2.0 時，週期成分只占總變異約 15–20%，ACF(24) 大約 0.2，所以閾值 0.3 會全部判成無週期。降到 0.2 時，無週期情境仍然 100% 判對。
- harm_ratio 0.8、0.9、0.95 的結果完全相同：現有合成資料無法區分這個閾值。
- **confidence 的問題**：依 spec 步驟 5，無週期時 confidence 等於候選中最高的 ACF。但隨機漫步的原始序列 ACF 在所有 lag 都接近 1（平均 0.998），AR(1) 約 0.80，反而**高於**有週期的情境（約 0.50）。驗收標準第 3 項「Exchange 被標為 no_period，或 confidence 明顯低於其他」只能靠 no_period 那一半達成；confidence 本身不能當作「有多週期」的指標。
- **閾值尚未修改，維持 0.3 / 0.9 / 48，等待使用者決定。**

### 閾值定案（使用者決定，2026-12-04）
- **ACF 閾值 0.3 → 0.2**。依據只有上表的合成資料網格：0.2 時，雜訊 2.0 的週期情境準確率從 0% 提升到 50–90%；無週期情境（隨機漫步、AR(1)）仍是 100% 判對，沒有多出誤判。沒有使用任何真實資料或測試集結果。
- harm_ratio 維持 0.9、long_thr 維持 48（網格無法區分 harm_ratio，沒有依據可改）。
- 這組閾值之後不再更動（spec：第一週用合成資料調整後寫死）。`final/CLAUDE.md` 也已註記。
- 改完重跑：`tests/test_auto_period.py` 10/10、`tests/test_crop_rule.py` 4/4 通過。0.2 / 0.9 下各情境的準確率：p24 為 1.00 / 1.00 / 0.90（雜訊 0.5 / 1.0 / 2.0）、p24+168 為 1.00 / 1.00 / 0.85、two_peak24 為 1.00 / 1.00 / 0.50、隨機漫步 1.00、AR(1) 1.00。
- 雜訊 2.0 的情境仍不是 100%，所以沒有寫成測試斷言，只保留在網格 CSV 中。

### 仍待決定
- 24 + 168 時，168 無法進入前 k = 5 個候選（診斷值 0/20）：維持 k = 5 並在報告中說明，或把 k 提高。使用者尚未決定。
- confidence 在無週期情境偏高（隨機漫步約 0.998）：建議照 spec 保留定義，並在報告中說明限制。使用者尚未明確回覆。

## 步驟 3：真實資料集到位與訓練段估計（2026-12-05）

### 資料集
使用者手動從官方 README 指定的 Autoformer Google Drive 下載，放在 `dataset/`（已在 `.gitignore`，`git check-ignore` 確認不會被 commit）。以 pandas 讀取確認：

| 檔案 | 列數 | 變數數（不含 date） | 訓練段長度 | 缺值 | sha256（前 16 碼） |
| --- | --- | --- | --- | --- | --- |
| ETTh1.csv | 17420 | 7 | 8640 | 0 | f18de3ad269cef59 |
| ETTh2.csv | 17420 | 7 | 8640 | 0 | a3dc2c597b9218c7 |
| ETTm1.csv | 69680 | 7 | 34560 | 0 | 6ce1759b1a18e332 |
| electricity.csv | 26304 | 321 | 18412 | 0 | 7e45845d54c5219b |
| weather.csv | 52696 | 21 | 36887 | 0 | 34ee981d07313e51 |
| exchange_rate.csv | 7588 | 8 | 5311 | 0 | 48b4d9d3d508f510 |
| traffic.csv | 17544 | 862 | 12280 | 0 | cb06463d56fa17d8 |

訓練段長度依 `data_provider/data_loader.py` 的切分：ETTh 為 12·30·24，ETTm 為 12·30·24·4，其餘為 int(0.7·列數)。sha256 供全組比對是否使用同一版資料。

### 在訓練段上執行 `estimate_period`（L = 720、k = 5、閾值 0.2 / 0.9 / 48，未修改任何程式）
只用訓練段（前 N 列），不碰驗證集與測試集。尚未訓練任何模型。

| 資料集 | 偵測主週期 | confidence | no_period | 最終候選 | spec 驗收第 2、3 項 |
| --- | --- | --- | --- | --- | --- |
| ETTh1 | 24 | 0.771 | 否 | [24] | 通過 |
| ETTh2 | 24 | 0.818 | 否 | [24] | 通過 |
| Electricity | 24 | 0.879 | 否 | [24] | 通過 |
| ETTm1 | 96 | 0.767 | 否 | [24, 16, 12, 8, 6] | 通過 |
| Weather | **143** | 0.604 | 否 | **[13, 11]** | 主週期在 144 ± 1 內，技術上通過；但候選有問題（見下） |
| Exchange | — | 0.997 | **是** | [2] | 通過（no_period）；confidence 如步驟 2 預期偏高 |
| Traffic | 24 | 0.740 | 否 | [24] | （非驗收項目）|

### 發現：Weather 的 143 問題
- FFT 前 5 候選為 144、72、145、48、143。ACF 在 143、144、145 幾乎一樣（0.604、0.603、0.602），只有 143 剛好是局部最大值，所以 144 沒通過、143 通過。
- 143 = 11 × 13，在 [2, 24] 的因數只有 13、11，所以最終候選變成 [13, 11]，不含 24、12 等與日週期對齊的值。若是 144，候選會是 [24, 18, 16, 12, 9]（合成資料測試的結果）。
- 原因是 ACF 在 10 分鐘資料的日週期附近很平，局部最大值的位置受雜訊影響，差 1 步就讓因數完全改變。這是演算法設計問題，不是閾值問題。
- **尚未修改程式**，等待使用者決定是否處理、如何處理。注意：這個發現來自訓練段的估計結果（模組本來就會看到的資料），沒有用到驗證集或測試集。

### 發現：ETTm1
主週期 96 符合 spec，候選 [24, 16, 12, 8, 6]；論文 ETTm1 用的 w = 4 不在候選內（依使用者先前決定只取最大的 5 個因數）。最後由驗證集挑選，結果待實際訓練。

### 使用者決定（2026-12-05）
- Weather 的 143 問題**暫不修改**。理由（使用者）：避免方法在過程中產生太多變體；先把後續流程（訓練腳本接入、驗證集定案、各資料集測試）接完，再一併評估方法要怎麼改。
- 列為待辦：「±1 的相鄰候選視為同一峰、以整組判斷局部最大值」是目前提出的修法之一，尚未實作、尚未驗證。之後若要改，需先用合成資料（ACF 平坦的長週期情境）測試，且同一版方法套用到所有資料集。
- 在修改前，Weather 的所有結果都以目前版本（候選 [13, 11]）如實記錄。

## 待辦（跨步驟）
- [ ] Weather：143 vs 144 的相鄰候選問題（見步驟 3）。等後續測試接完再評估。
- [ ] 24 + 168 時 168 進不了前 k = 5（見步驟 2）。
- [ ] 無週期時 confidence 偏高（隨機漫步約 0.998、Exchange 0.997），報告需說明。
- [ ] 通知成員 A：裁切規則已完成（由使用者通知）。
- [ ] 通知組員：spec 種子改為 2023、2024、2025（由使用者通知）。
- [ ] 長週期候選只取最大的 5 個因數：ETTm1 的驗證集 MSE 在最小候選 6 仍在下降，H = 336 未達 2% 標準（見步驟 5）。

## 步驟 4：接入訓練流程與 ETTh1（2026-12-05）

### 使用者決定
- 照步驟 3 後提出的接入方案實作。
- **種子改為沿用 repo**：`run_longExp.py` 原本的 `fix_seed_list = range(2023, 2033)`，取前三個 2023、2024、2025。已同步修改 `docs/spec.md` 的「重複次數」與 M1 步驟 7（驗證集定案種子 0 → 2023）。spec 的共同設定註明「改動任何一項需先在群組告知」，需由使用者通知組員。

### 讀程式時發現的問題（修改前）
- `run_longExp.py` 的 `setting` 字串不含 `period_len`，不同 w 會寫進同一個 checkpoint 資料夾，驗證集選候選時會讀錯模型。
- `exp.test()` 沒有回傳值，MSE/MAE 只寫進 `result.txt`。
- 測試集 `drop_last` 在 `data_provider/data_factory.py` 已是 False（官方已修），不需改。
- `exp.train()` 每個 epoch 會印出測試集 loss；只是印出，不影響 early stopping 或 M1 的任何選擇。

### 修改內容
- 新增 `m1_select.py`：`estimate_cached`（只用 `data_provider(args, 'train').data_x` 估計，快取到 `auto_period_cache/{dataset}_L{seq_len}_k{k}.json`）、`select_period`（候選多於 1 個時各以種子 2023、H = 96 訓練一次，取驗證集 MSE 最低者，結果與訓練次數寫進快取）、`append_result`（欄位完全依 spec）。`auto_period.py` 未修改。
- `run_longExp.py`：新增 `--auto_period`、`--ap_k`、`--seed`、`--exp_name`（預設 M1）、`--no_results_csv`；`setting` 加 `_w{period_len}`；每次訓練加測試後寫一列 `results.csv`（variant：`default` 為手動 w、`auto` 為 M1）。
- `exp/exp_main.py`：`map_location="cuda:0"` 改成 `self.device`；`test()` 回傳 `(mse, mae)`；記錄每個 epoch 的訓練秒數（`self.epoch_times`）。
- 新增 `scripts/M1/etth1.sh`：參數同官方 `scripts/SparseTSF/linear/etth1.sh`（linear、lr 0.02、30 epochs、patience 5、batch 256），加 `--num_workers 0`（Windows）與 `--seed`。log 寫在 `logs/M1/`（已被 `.gitignore` 排除）。

### 結果（ETTh1，L = 720，GPU RTX 3070，`results.csv` 共 24 列）
- 裁切規則第一次在真實資料上訓練：正常，無錯誤。`tests/test_crop_rule.py` 改完後重跑 4/4 通過。
- M1 在 ETTh1 估出 w = 24，最終候選只有 [24]，因此**驗證集定案的額外訓練次數為 0**。多候選的選擇路徑（`select_period` 的訓練迴圈）**在真實資料上尚未執行過**，要到 ETTm1 才會用到。

| H | w | MSE（3 種子平均 ± 標準差） | MAE | 每 epoch 秒數 |
| --- | --- | --- | --- | --- |
| 96 | 24 | 0.3683 ± 0.0103 | 0.3975 | 約 0.37 |
| 192 | 24 | 0.4033 ± 0.0009 | 0.4117 | 約 0.41 |
| 336 | 24 | 0.4333 ± 0.0016 | 0.4278 | 約 0.42 |
| 720 | 24 | 0.4265 ± 0.0002 | 0.4514 | 約 0.50 |

- default 與 auto 兩組 w 相同，MSE 在 12 個（H, 種子）組合中有 10 個完全相同，另 2 個差 5.96e-8（float32 一個最小位數）。推測是 GPU 運算的非決定性（未設定 `torch.backends.cudnn.deterministic`），不是程式差異；未進一步驗證。
- H = 96 的種子 2025 明顯較差（MSE 0.3802，另兩個種子約 0.3623），所以 H = 96 的標準差較大。
- 這些數字尚未與論文表格逐一對照；論文的數字可能是在測試集 drop_last bug 修正前得到的，比較時要注意。
- 驗收第 4 項（測試 MSE 不差於論文預設 w 超過 2%）：ETTh1 上 M1 的 w 與預設相同，差距為 0，通過；訓練次數（0 次額外）少於 E2 掃描的 1/5，通過。這只是 ETTh1 的結果。

## 步驟 5：ETTm1（2026-12-05）

### 執行
- 步驟 4 的 commit 先推送到 `origin/m1-auto-period`（14d4dc0），再開始 ETTm1。
- 新增 `scripts/M1/ettm1.sh`：由 `etth1.sh` 改資料集名稱而來，參數與官方 `scripts/SparseTSF/linear/ettm1.sh` 相同（論文預設 w = 4、linear、lr 0.02、30 epochs、patience 5、batch 256），另加 `--num_workers 0`、`--seed`。
- 先跑 auto 組（第一次呼叫觸發估計與驗證集定案），再跑 default 組，各 4 個 H × 3 個種子，共 24 列寫入 `results.csv`，log 無錯誤。

### 驗證集定案（多候選路徑第一次在真實資料上執行）
訓練段估計：主週期 96，最終候選 [24, 16, 12, 8, 6]。各候選以種子 2023、H = 96 訓練一次，共 **5 次額外訓練、約 148 秒**：

| w | 24 | 16 | 12 | 8 | 6 |
| --- | --- | --- | --- | --- | --- |
| 驗證集 MSE | 0.4332 | 0.4119 | 0.4049 | 0.3998 | **0.3996** |

選出 w = 6。驗證集 MSE 隨 w 變小單調下降，選中的是候選中最小的一個；8 與 6 只差 0.0002。

### 測試結果（3 種子平均）
| H | M1（w = 6）MSE | 論文預設（w = 4）MSE | M1 相對差 | M1 參數量 | 預設參數量 |
| --- | --- | --- | --- | --- | --- |
| 96 | 0.3209 ± 0.0027 | 0.3163 ± 0.0048 | +1.48% | 1927 | 4325 |
| 192 | 0.3443 ± 0.0014 | 0.3426 ± 0.0045 | +0.49% | 3847 | 8645 |
| 336 | 0.3767 ± 0.0023 | 0.3683 ± 0.0017 | **+2.30%** | 6727 | 15125 |
| 720 | 0.4191 ± 0.0031 | 0.4190 ± 0.0015 | +0.04% | 14407 | 32405 |

### 對照驗收
- 第 2 項：ETTm1 主週期 96，通過。
- 第 4 項：**H = 336 差 2.30%，超過 2%，未通過**；其餘三個 H 在 2% 內。訓練次數為 5 次額外訓練，「少於 E2 掃描的 1/5」要等 E2 的掃描次數才能比較。
- M1 的 w = 6 參數量約為預設 w = 4 的一半以下。

### 觀察（尚未處理，列入待辦）
- 驗證集 MSE 在候選範圍內單調下降，最佳值落在最小候選邊界上，表示更小的 w（4、3、2）可能更好，但依步驟 2 的決定（只取 [2, 24] 中最大的 5 個因數）它們不在候選內。spec 步驟 6 的原文例子是列出 96 在 2 到 24 間的全部因數（8 個），但步驟 7 又限制最多 5 個候選。這是之後評估方法時要一併考慮的設計點。
- 依使用者「先接完測試再評估方法」的決定，**沒有修改候選規則**，結果以目前版本如實記錄。

### 清理（2026-12-05）
使用者曾自行執行 ETTh2、Electricity，中途中斷，留下 `scripts/M1/etth2.sh`、`scripts/M1/electricity.sh`、兩個估計快取，以及 `results.csv` 中 33 列未 commit 的結果（ETTh2 24 列、Electricity 9 列）。依使用者決定全部刪除，`results.csv` 還原為上次 commit 的版本（ETTh1、ETTm1 共 48 列），這兩個資料集之後重跑。`logs/M1/` 中對應的 log 不在 git 內，未刪除。

## 步驟 6：換到另一台電腦（2026-12-05）

> 本節的環境差異只是**以防萬一的紀錄**。若之後的結果顯示沒有造成影響，可以忽略。

### 原因
整個 `final/` 資料夾（含 `.git` 與 `dataset/`）從原電腦複製到新電腦。原電腦用的 pandas 1.5.3 官方不支援 Python 3.12（原電腦是另外裝上的，可以正常執行），新電腦無法直接安裝同一版本。使用者決定採用方案一：Python 3.12 + pandas 2.2.3，其餘套件維持原版本。torch 是例外，見下表。

### 新電腦實際環境（以指令查證：`python -c "import ..."`、`python -m pip list`、`nvidia-smi`）
| 項目 | 新電腦 | 原電腦 |
| --- | --- | --- |
| Python | 3.12.10（Microsoft Store 版，`python` 指向 `%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe`） | 3.12.1（`C:\Python312\python.exe`） |
| pandas | **2.2.3** | 1.5.3 |
| numpy | 1.26.3 | 1.26.3 |
| torch | **2.7.0+cu128**（CUDA 12.8） | 2.6.0+cu126 |
| scikit-learn | 1.4.2 | 1.4.2 |
| matplotlib | 3.9.0 | 3.9.0 |
| GPU | **NVIDIA GeForce RTX 5050 Laptop GPU**（8 GB，驅動 592.00） | NVIDIA GeForce RTX 3070（8 GB） |
| `torch.cuda.is_available()` | True | True |

- torch 與原先預期的「維持 2.6.0+cu126」不同。使用者說明：RTX 5050 需要 cu128 才能使用，所以裝的是 2.7.0+cu128。
- 新電腦沒有 conda，也沒有 `py` 啟動器，不使用虛擬環境。

### 環境驗證（新電腦）
| 測試 | 新電腦 | 原電腦 |
| --- | --- | --- |
| `python tests/test_crop_rule.py` | 4/4 通過 | 4/4 通過 |
| `python tests/test_auto_period.py` | 10/10 通過 | 10/10 通過 |

跑完後 `git status` 是乾淨的，測試沒有產生或修改檔案。

### 跨電腦對照（ETTh1、L = 720、H = 96、種子 2023、w = 24）
新電腦用 `scripts/M1/etth1.sh` 的參數（`--period_len 24`，即 default 組）跑一次，並加上 `--no_results_csv`，不寫入 `results.csv`。log 在 `logs/M1/xmachine_ETTh1_default_720_96_seed2023.log`（不在 git 內）。

| | MSE | MAE |
| --- | --- | --- |
| 新電腦 | 0.36227259039878845 | 0.38859280943870544 |
| 原電腦 default 列（`results.csv`） | 0.36227259039878845 | 0.38859283924102783 |
| 差值（新 − 原 default） | 0 | −2.98e-8 |
| 原電腦 auto 列（`results.csv`，同為 w = 24） | 0.36227259039878845 | 0.38859280943870544 |
| 差值（新 − 原 auto） | 0 | 0 |

- MSE 完全相同。MAE 和原電腦 auto 列完全相同，和 default 列差 −2.98e-8（float32 的一個最小位數）。原電腦的 default 列與 auto 列本身就有這個差距（見步驟 4）。
- 兩台電腦都在第 12 個 epoch early stop。逐 epoch 比對 log：Train Loss 全部相同；有 4 個 epoch 的 Vali Loss 或 Test Loss 在第 7 位小數差 1。
- 這些微小差異**沒有查證原因**。可能和 GPU、torch/CUDA 版本或 GPU 運算的非決定性有關，但都未確認。就這一次執行來看，換電腦沒有讓結果出現可察覺的差異。這只是單一設定（ETTh1、H = 96、一個種子）的對照，不代表所有資料集都一樣。

### 結果歸屬
- `results.csv` 中 ETTh1、ETTm1 的結果（共 48 列）是在**原電腦**跑的（RTX 3070、pandas 1.5.3、torch 2.6.0+cu126）。
- 之後的資料集（從 ETTh2、Electricity 重跑開始）在**新電腦**跑。
- `epoch_time_s` 受硬體影響，**不可跨電腦比較**。比較訓練時間時，只能比同一台電腦跑出的結果。

## 步驟 7：ETTh2、Electricity 重跑（新電腦，2026-12-05 至 12-06）

### 執行
- 原電腦中斷時留下的舊 log（ETTh2 24 個、Electricity 11 個）先移到 `logs/M1/old_machine_interrupted/` 保留，避免被同名檔覆蓋（`logs/` 不在 git 內）。
- 新增 `scripts/M1/etth2.sh`、`scripts/M1/electricity.sh`：由 `etth1.sh` 改出，與 `etth1.sh` 逐行比對過，差異只有以下幾處，參數都依官方 `scripts/SparseTSF/linear/` 的腳本：
  - ETTh2：學習率 **0.03**（與 ETTh1、ETTm1 的 0.02 不同）；其餘同 ETTh1（enc_in 7、batch 256）。
  - Electricity：`--data custom`、`--data_path electricity.csv`、enc_in 321、batch **128**、學習率 0.02。
  - 兩者論文預設 w 都是 24，另加 `--num_workers 0`、`--seed`，與前面相同。
- 順序：ETTh2 auto → ETTh2 default → Electricity auto → Electricity default，各 4 個 H × 3 個種子（2023、2024、2025）。在新電腦（RTX 5050）背景執行，ETTh2 約 6.5 分鐘（12-05 23:40–23:46），Electricity 約 2 小時 12 分（12-05 23:46 – 12-06 01:59）。
- 全部 exit 0；48 個 log 都沒有 error、traceback 或 nan。`results.csv` 由 49 行（表頭 + 48 列）變成 97 行，`git diff` 只有 48 行新增、沒有刪改原有列；新增列沒有缺值。
- 注意：Electricity 在 `results.csv` 的 dataset 欄是 `electricity`（小寫），ETTh2 是 `ETTh2`。程式沒有修改，之後彙整時要注意大小寫。

### 訓練段估計（新電腦重新估計，快取在 `auto_period_cache/`）
| 資料集 | 偵測主週期 | confidence | 最終候選 | 驗證集定案的額外訓練 |
| --- | --- | --- | --- | --- |
| ETTh2 | 24 | 0.818 | [24] | 0 次 |
| Electricity | 24 | 0.879 | [24] | 0 次 |

與步驟 3 在原電腦上的估計結果相同。

### 測試結果（3 種子平均 ± 標準差；auto 與 default 的 w 都是 24）
| 資料集 | H | MSE | MAE | 參數量 |
| --- | --- | --- | --- | --- |
| ETTh2 | 96 | 0.2888 ± 0.0050 | 0.3436 | 145 |
| ETTh2 | 192 | 0.3407 ± 0.0034 | 0.3778 | 265 |
| ETTh2 | 336 | 0.3592 ± 0.0028 | 0.3974 | 445 |
| ETTh2 | 720 | 0.3821 ± 0.0010 | 0.4236 | 925 |
| Electricity | 96 | 0.1387 ± 0.0002 | 0.2335 | 145 |
| Electricity | 192 | 0.1511 ± 0.0001 | 0.2447 | 265 |
| Electricity | 336 | 0.1662 ± 0.0002 | 0.2604 | 445 |
| Electricity | 720 | 0.2056 ± 0.0008 | 0.2950 | 925 |

- auto 與 default 逐個（H, 種子）比較：ETTh2 12 組中 7 組 MSE 完全相同，其餘最多差 1.19e-7；Electricity 12 組中 11 組完全相同，另一組差 1.49e-8。兩組平均的相對差都在 1.4e-5% 以內。與步驟 4 一樣，推測是 GPU 運算的非決定性，未驗證。
- 參數量欄位是 `results.csv` 的 `params` 值；Electricity 有 321 個通道但參數量與 ETTh2 相同，因為 SparseTSF 的線性層跨通道共用。
- 這些數字尚未與論文表格逐一對照。

### 與原電腦中斷前結果的附帶對照
`old_machine_interrupted/` 裡有完成的 H = 96、種子 2023（auto）log 可比：
- Electricity：MSE 0.13890032470226288、MAE 0.23425976932048798，新舊電腦完全相同。
- ETTh2：原電腦 MSE 0.294450581073761，新電腦 0.29445064067840576，差 5.96e-8；MAE 完全相同。
- 這只是附帶觀察，中斷的結果沒有寫回 `results.csv`。和步驟 6 一樣，差異在 float32 最後一兩位，原因未查證。

### 對照驗收
- 第 2 項（主週期）：ETTh2、Electricity 都估出 24，通過（與步驟 3 相同）。
- 第 4 項（不差於論文預設 w 超過 2%）：M1 的 w 與預設相同，差距約為 0，四個 H 都通過；額外訓練 0 次。
- `epoch_time_s` 是在新電腦測得（ETTh2 每 epoch 約 0.41–0.48 秒，Electricity 約 10.7–16.7 秒），**不可與 ETTh1、ETTm1（原電腦）比較**。

## 步驟 8：方法改版 v2（2026-12-06，以合成資料決定）

> 原本預計步驟 8–10 記錄 Weather、Exchange、Traffic。因為這一節的程式改動先 commit，依時間順序改成：步驟 8 是 v2，步驟 9–11 是三個資料集。

### 授權與原則
- 使用者（2026-12-06）授權 Claude 自行嘗試幾種改法並決定，原則是「方便期末上台報告、方便 merge，同時維持表現」。使用者當時在睡覺，以下決定都是 Claude 做的，使用者尚未審閱。
- Claude 自訂的執行規則：
  1. 只用**合成資料**和**訓練段**決定改法；不看任何測試集結果。Weather 的 v1 測試結果在決定時已產生，但沒有讀。ETTm1 的 v1 測試結果在步驟 5 就已知（H = 336 差 2.30%），這可能造成偏差，所以 E 的決定改以 spec 原文與候選覆蓋範圍為依據（見下）。
  2. 閾值（ACF 0.2、諧波 0.9、超長週期 48）一律不動。
  3. v1 保留為預設，所有既有結果可完全重現；v2 以參數切換，`results.csv` 的 variant 記為 `auto_v2`，欄位格式不變。
  4. 決定之後只跑一次 v2，不再依測試結果回頭修改。

### C：診斷（`scripts/M1/diag_flat_acf.py`，輸出 `docs/M1_diag_flat_acf.csv`）
新增合成情境 `tests/synthetic.py` 的 `smooth_periodic`：單一正弦波加上強自相關的 AR(1) 雜訊（φ = 0.995），模仿 Weather 這種在週期附近 ACF 很平的資料。正弦波的 ACF 在峰值附近本來就很平，加上雜訊後，局部最大值可能偏 1 步。

| 情境（10 個種子） | v1 正好偵測到 | v1 在 ±1 內 | v1 判成無週期 | v1 候選全是真週期的因數 | v2 正好偵測到 | v2 候選全是因數 |
| --- | --- | --- | --- | --- | --- | --- |
| 週期 144，AR std 0.05 | 0% | 70% | 30% | 0% | **100%** | **100%** |
| 週期 96，AR std 0.05 | 100% | 100% | 0% | 100% | 100% | 100% |
| 週期 96，AR std 0.1 | 0% | 0% | 100% | 0% | 50% | 50% |
| 週期 144，AR std 0.1、0.2；週期 96，AR std 0.2 | 0% | 0% | 90–100% | 0% | 0–10% 在 ±1 內，其餘判成無週期 | 0% |

- v1 在「週期 144、AR std 0.05」下重現了 Weather 的問題：7/10 偏 1 步，3/10 連一個候選都沒通過。
- 雜訊更強時 ACF 低於 0.2，v1、v2 都判成無週期；這是閾值的問題，不在這次改動範圍。

### 試過的改法與決定
**D（143 / 144）**：比較兩種想法後採用「峰值容許 ±1」（`peak_tol = 1`）：
- 候選 p 只要 ACF 在 p ± 1 內有局部最大值就算通過（ACF 本身仍要 ≥ 0.2）。
- 通過的候選若彼此相差 ≤ 1，視為同一個峰，保留 FFT 振幅最大的那個（其餘記 `merged_into`）。
- 報告上的說法：「週期的位置由 FFT 決定，ACF 只用來確認那附近確實有峰。」
- 另一個想法「在 p ± 1 中挑 [2, 24] 因數最多的值」被捨棄：只是為了湊整數，沒有方法上的理由，報告難以說明。

**E（超長週期的候選因數）**：改成 `divisor_pick = 'spread'`：在 [2, 24] 的因數中，依排序位置平均挑 5 個，一定包含最小和最大。96 → [24, 12, 8, 4, 2]；144 → [24, 16, 8, 4, 2]。
- 依據：spec 步驟 6 的原文例子列出 96 的全部因數（2 到 24），而步驟 7 限制最多 5 個候選；v1 只取最大的 5 個，等於整段小因數都不考慮。spread 在 5 個的限制下覆蓋整個範圍，最後仍由驗證集挑選。
- 合成資料沒辦法評估「哪個 w 的預測比較好」，所以 E 不是用合成資料決定的，是依 spec 原文和覆蓋範圍決定。步驟 5 觀察到 ETTm1 的驗證集 MSE 在最小候選處仍在下降，是促成這項改動的原因（驗證集，不是測試集）。

**F（24 + 168 時 168 進不了前 k 名）**：**維持 k = 5，不改**。
| 24 + 168，20 個種子 | k = 5 | k = 8 | k = 10 | k = 15 |
| --- | --- | --- | --- | --- |
| 雜訊 0.5：168 通過比例 | 0% | 10% | 100% | 100% |
| 雜訊 0.5：平均最終候選數 | 1.0 | 1.4 | 5.0 | 5.0 |
| 主週期判定為 24 | 100% | 100% | 100% | 100% |
- k 提高後確實能找到 168，但主週期一樣是 24，只多出 168 的因數（21、14 等）當候選，驗證集要多訓練 4 次。SparseTSF 只用一個 w，找到 168 對結果沒有直接幫助。無週期情境在各 k 下都仍是 100% 判對。

### 回歸檢查（v1 對 v2，同一份診斷）
- 週期 24（雜訊 0.5 / 1.0 / 2.0）：v1 為 100% / 100% / 90%，v2 為 100% / 100% / **100%**。
- 24 + 168：v1 為 100% / 100% / 85%，v2 為 100% / 100% / **95%**。
- 一天兩個高峰、週期 96、週期 144：兩版都 100%。
- 隨機漫步、AR(1)（各 50 個種子）：兩版都 100% 判成無週期，沒有多出誤判。

### 實作（`auto_period.py`、`m1_select.py`、`run_longExp.py`）
- `estimate_period` 新增 `peak_tol`（預設 0）與 `divisor_pick`（預設 `'largest'`），預設值的行為和原本完全相同；新增 `PRESETS = {'v1': ..., 'v2': ...}`。
- `run_longExp.py` 新增 `--ap_version v1|v2`（預設 v1）；v2 的快取檔名加 `_v2`（例如 `weather_L720_k5_v2.json`），v1 的快取檔名不變；`results.csv` 的 variant：v1 為 `auto`，v2 為 `auto_v2`。
- 驗證 v1 沒變：用新程式重新估計 5 個已有快取的資料集（ETTh1、ETTh2、ETTm1、Electricity、Weather），輸出與快取檔逐欄位完全相同。
- 測試：`tests/test_auto_period.py` 新增 5 項（v1 是預設、v2 在 ACF 平坦情境偵測到 144、spread 的因數、v2 不影響舊情境、相鄰候選併成一個峰），共 **15/15 通過**；`tests/test_crop_rule.py` **4/4 通過**。
- 注意：Weather default、Exchange、Traffic 的背景執行在這段期間開始的 python 程序，載入的是新版程式，但都用預設的 v1。依上面的驗證與程式結構（`peak_tol = 0` 時不做任何合併），結果與舊程式相同。

### v2 在真實資料訓練段上的估計（只用訓練段）
| 資料集 | v1 主週期 / 候選 | v2 主週期 / 候選 |
| --- | --- | --- |
| ETTh1、ETTh2、Electricity、Traffic | 24 / [24] | 相同 |
| Exchange | 無週期 / [2] | 相同 |
| ETTm1 | 96 / [24, 16, 12, 8, 6] | 96 / [24, 12, 8, 4, 2] |
| Weather | 143 / [13, 11] | **144** / [24, 16, 8, 4, 2] |

- 只有 ETTm1、Weather 的候選改變，所以只有這兩個資料集需要用 v2 重跑（variant `auto_v2`）；其他五個的 v2 候選與 v1 完全相同，結果等同 v1 的 auto，不重跑。
- Weather 的 v2 主週期 144，符合 spec 驗收第 2 項的原意（不再只是「±1 內」）。

## 步驟 9：Weather（新電腦，2026-12-06，M1 v1）

### 執行
- 新增 `scripts/M1/weather.sh`：設定依官方 `scripts/SparseTSF/linear/weather.sh`（`--data custom`、`weather.csv`、enc_in 21、batch 256、學習率 0.02、論文 w = 4），另加 `--num_workers 0`、`--seed`，與前面的腳本相同。
- 背景指令鏈 02:10 開始：Weather auto（02:10–02:24）→ Weather default（02:24–02:38），各 4 個 H × 3 個種子。兩段都 exit 0；24 個 log 沒有 error、traceback 或 nan。`results.csv` 由 97 行變成 121 行（新增 24 列，沒有刪改原有列）。
- 這個 commit 的 `weather.sh` 已含 `auto_v2` 選項（v2 重跑用，見步驟 12）；`auto`、`default` 兩個選項與執行時相同。
- dataset 欄是 `weather`（小寫，同 Electricity 的情況）。

### 訓練段估計與驗證集定案（v1，快取 `auto_period_cache/weather_L720_k5.json`）
- 偵測主週期 143（confidence 0.604），最終候選 [13, 11]（143 = 11 × 13，在 [2, 24] 只有這兩個因數）。與步驟 3 相同，144 的 ACF 不是局部最大值，所以 v1 選中相鄰的 143。
- 驗證集（H = 96、種子 2023）：w = 13 為 0.4235、w = 11 為 0.4209，定案 **w = 11**；額外訓練 2 次，約 80 秒。

### 測試結果（3 種子平均 ± 標準差）
| H | 論文 w = 4：MSE | M1 v1 w = 11：MSE | MSE 相對差 | MAE（w = 4 / w = 11） | 參數量（w = 4 / w = 11） |
| --- | --- | --- | --- | --- | --- |
| 96 | 0.1703 ± 0.0013 | 0.1741 ± 0.0009 | **+2.22%** | 0.2248 / 0.2290 | 4325 / 596 |
| 192 | 0.2137 ± 0.0018 | 0.2155 ± 0.0004 | +0.85% | 0.2612 / 0.2628 | 8645 / 1181 |
| 336 | 0.2582 ± 0.0007 | 0.2599 ± 0.0008 | +0.66% | 0.2948 / 0.2963 | 15125 / 2026 |
| 720 | 0.3208 ± 0.0008 | 0.3220 ± 0.0004 | +0.37% | 0.3394 / 0.3403 | 32405 / 4301 |

- 相對差 = (M1 − 論文 w) / 論文 w，用 3 種子平均的 MSE 計算。
- **H = 96 未達 2% 標準（+2.22%）**，其他三個 H 通過。這是測試集結果，依規則不據此修改方法或閾值。v2（步驟 8，commit debf884，02:27）的各項決定依據合成資料、訓練段與驗證集，見步驟 8；Weather auto 的測試列在 02:24 寫入 `results.csv`，時間上早於該 commit，這裡如實記下時間順序。
- w = 11 的參數量約為 w = 4 的 1/7～1/8。
- `epoch_time_s` 為新電腦測得，不可與 ETTh1、ETTm1 比較。

### 對照驗收
- 第 2 項（主週期，Weather 應為 144 或其 ±1）：v1 偵測 143，在 ±1 內，通過（嚴格說不是 144，v2 處理，見步驟 8）。
- 第 4 項（不差於論文 w 超過 2%）：v1 在 H = 96 **未通過**（+2.22%），H = 192、336、720 通過。v2 的結果見步驟 12。

## 步驟 10：Exchange（新電腦，2026-12-06，M1 v1）

### 執行
- 新增 `scripts/M1/exchange.sh`。官方沒有 SparseTSF 的 Exchange 腳本，論文也沒有給 Exchange 的預設 w，所以**只跑 auto**（使用者 2026-12-06 決定），腳本收到其他 variant 會直接結束。
- 設定：`--data custom`、`exchange_rate.csv`、enc_in 8、學習率 0.02，另加 `--num_workers 0`、`--seed`。
- **batch 32（所有 H）**：L = 720 時，H = 720 的驗證集只有 41 個樣本，而驗證集 loader 用 `drop_last = True`，batch 256 會得到 0 個驗證 batch。使用者決定全部 H 都用 32，讓四個 H 一致。測試集的 drop_last 維持關閉。
- 02:38–02:40 執行，4 個 H × 3 個種子，exit 0；12 個 log 沒有 error、traceback 或 nan。`results.csv` 由 121 行變成 133 行。dataset 欄是 `exchange_rate`。

### 訓練段估計（v1，快取 `auto_period_cache/exchange_rate_L720_k5.json`）
- **no_period = 是**，w = 2，最終候選 [2]，驗證集額外訓練 0 次。
- 前 5 個 FFT 候選 4、3、2、5、174 的 ACF 都很高（0.72–0.997），但沒有一個是局部最大值，所以全部不通過。
- confidence 0.997：依 spec 步驟 5 取候選中最高的 ACF。和步驟 2 隨機漫步的情況一樣，原始序列的 ACF 在各 lag 都接近 1，所以這個值偏高，不代表有週期（待辦已列）。

### 測試結果（w = 2，3 種子平均 ± 標準差）
| H | MSE | MAE | 參數量 |
| --- | --- | --- | --- |
| 96 | 0.0872 ± 0.0018 | 0.2087 | 17283 |
| 192 | 0.1803 ± 0.0016 | 0.3052 | 34563 |
| 336 | 0.3252 ± 0.0060 | 0.4136 | 60483 |
| 720 | 0.9202 ± 0.0383 | 0.7167 | 129603 |

- 沒有論文 w 可以對照，所以第 4 項不適用。這些數字尚未與其他論文的 Exchange 結果對照。
- H = 720 三個種子的差距較大（0.876–0.944），原因未查證。
- w = 2 時段數 n = 360，參數量明顯比其他資料集大（線性層 n → m）。

### 對照驗收
- 第 3 項（Exchange 被標為 no_period，或 confidence 明顯低於其他）：標為 no_period，**通過**；confidence 本身偏高，報告需說明。
- 第 4 項：不適用（沒有論文 w）。

## 步驟 11：Traffic（新電腦，2026-12-06，M1 v1）

### 執行
- 新增 `scripts/M1/traffic.sh`：與 `etth1.sh` 逐行比對，差異只有 `--data custom`、enc_in 862、batch **128**、學習率 **0.03**，都依官方 `scripts/SparseTSF/linear/traffic.sh`（論文 w = 24）。
- Traffic auto 02:40–04:24，Traffic default 04:24–06:10，各 4 個 H × 3 個種子，都 exit 0；24 個 log 沒有 error、traceback 或 nan。`results.csv` 由 133 行變成 157 行。dataset 欄是 `traffic`。

### 訓練段估計（v1，快取 `auto_period_cache/traffic_L720_k5.json`）
- 偵測主週期 24（confidence 0.740），最終候選 [24]，驗證集額外訓練 0 次。其他 FFT 候選 12、8、5、6 的 ACF 都低於 0.2，不通過。

### 測試結果（auto 與 default 的 w 都是 24；3 種子平均 ± 標準差）
| H | MSE | MAE | 參數量 |
| --- | --- | --- | --- |
| 96 | 0.3889 ± 0.0003 | 0.2673 | 145 |
| 192 | 0.3991 ± 0.0003 | 0.2706 | 265 |
| 336 | 0.4107 ± 0.0004 | 0.2758 | 445 |
| 720 | 0.4478 ± 0.0022 | 0.2962 | 925 |

- auto 與 default 逐個（H, 種子）比較，12 組的 MSE、MAE **完全相同**（差 0）。
- 這些數字尚未與論文表格逐一對照。
- `epoch_time_s` 約 16–24 秒（新電腦），不可與 ETTh1、ETTm1 比較。

### 對照驗收
- 第 2 項（主週期）：24，通過。
- 第 4 項：w 與論文相同，差距 0，四個 H 都通過；額外訓練 0 次。
