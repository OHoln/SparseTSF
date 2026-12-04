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
