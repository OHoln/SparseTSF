# M1：從訓練資料自動估計週期 w（分支 `m1-auto-period`）

SparseTSF 原本要人工指定週期 w（`--period_len`）。M1 只用**訓練集**估出 w：頻譜找候選 → 自相關確認 → 超長週期改取因數 → 多個候選時用驗證集挑一個。測試集完全不參與。

**結論**：小時資料（ETTh1、ETTh2、Electricity、Traffic）自動估出 24，與論文相同且不需額外訓練；長週期資料（ETTm1、Weather）v2 選出 w = 2，測試 MSE 與論文的 w = 4 相差在 +0.35% 以內、8 組中 6 組較好，代價是參數量約 4 倍。完整說明見 [`M1_report.md`](M1_report.md)。

| 文件 | 內容 |
| --- | --- |
| [`M1_report.md`](M1_report.md) | 成果報告 |
| [`M1_summary.md`](M1_summary.md) | 七個資料集的完整數字表（由程式產生） |
| [`M1_devlog.md`](M1_devlog.md) | 開發紀錄：每一步的做法、決定、失敗與更正 |
| [`spec.md`](spec.md) | 小組共同規格（M1 一節為本工作項的規格） |

## 快速開始

### 環境

開發與實驗所用的版本：Python 3.12、torch 2.7.0+cu128（RTX 50 系列需要 cu128）、numpy 1.26.3、pandas 2.2.3、scikit-learn 1.4.2、matplotlib 3.9.0。其他版本未測試。

資料集放在 `dataset/`（已在 `.gitignore`），檔名沿用官方：`ETTh1.csv`、`ETTh2.csv`、`ETTm1.csv`、`electricity.csv`、`weather.csv`、`exchange_rate.csv`、`traffic.csv`。下載方式見根目錄 `README.md`。

以下指令都在 repo 根目錄執行。

### 用腳本跑（建議）

```bash
# 參數：variant  預測長度  種子
bash scripts/M1/ettm1.sh auto_v2 "96 192 336 720" "2023 2024 2025"   # M1 v2（只有 ettm1、weather 有這個選項）
bash scripts/M1/ettm1.sh auto    "96 192 336 720" "2023 2024 2025"   # M1 v1（spec 字面版）
bash scripts/M1/ettm1.sh default "96 720" "2023"                     # 論文的 w
```

| 腳本 | 資料集 | 論文 w | 可用的 variant |
| --- | --- | --- | --- |
| `etth1.sh`、`etth2.sh`、`electricity.sh`、`traffic.sh` | 小時資料 | 24 | `auto`、`default` |
| `ettm1.sh`、`weather.sh` | 15 / 10 分鐘資料 | 4 | `auto`、`auto_v2`、`default` |
| `exchange.sh` | 匯率（日資料） | 無 | 只有 `auto` |

- 小時資料與 Exchange 的 v1、v2 估計完全相同，所以腳本沒有 `auto_v2`；要用 v2 跑，見下一節直接執行。
- 腳本的訓練設定沿用官方 `scripts/SparseTSF/linear/`，另加 `--num_workers 0`（Windows）與 `--seed`；Exchange 用 batch 32（理由寫在腳本開頭）。
- log 寫到 `logs/M1/<資料集>_<variant>_720_<H>_seed<種子>.log`。

### 直接執行

```bash
python -u run_longExp.py --is_training 1 --root_path ./dataset/ --data_path ETTh1.csv \
  --model_id ETTh1_720_96 --model SparseTSF --data ETTh1 --features M \
  --seq_len 720 --pred_len 96 --model_type linear --enc_in 7 \
  --train_epochs 30 --patience 5 --itr 1 --batch_size 256 --learning_rate 0.02 \
  --num_workers 0 --seed 2023 \
  --auto_period                  # 加這個就用 M1；預設 v2，要 v1 再加 --ap_version v1
```

### 只估計週期、不訓練

```bash
python auto_period.py dataset/ETTh1.csv --train_rows 8640 --L 720
```

`--train_rows` 是訓練段的列數（ETTh 為 8640、ETTm 為 34560，其餘為總列數 × 0.7 取整）。這個入口用的是函式預設值，也就是 v1；在 Python 裡可用 `estimate_period(x, 720, **PRESETS['v2'])` 指定 v2。

## 新增的參數（`run_longExp.py`）

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `--auto_period` | 關 | 開啟後用 M1 估出的 w 取代 `--period_len` |
| `--ap_version` | `v2` | `v2` 為主要方法；`v1` 為照 spec 字面實作的對照組 |
| `--ap_k` | 5 | 頻譜候選數 k |
| `--seed` | 無 | 只跑這一個種子；不給時沿用原本的 `--itr`（從 2023 開始的前 itr 個種子） |
| `--exp_name` | 不給時為 `M1` | `results.csv` 的 `exp` 欄；明確給值時也會寫入 `results.csv`（M2 的 `scripts/M2/run.py` 用這個方式） |
| `--results_csv` | 關 | 寫入 `results.csv`（每個種子一列）；`scripts/M1/*.sh` 都有加。預設不寫，避免 E1/E2 等呼叫同一入口的腳本寫入標成 M1 的列 |
| `--no_results_csv` | 關 | 一律不寫 `results.csv`，優先於上面兩個參數（冒煙測試用） |

閾值（ACF 0.2、諧波 0.9、超長週期 48）已依合成資料定案，寫死在 `auto_period.py`，沒有開成命令列參數。

## 執行流程

1. `m1_select.estimate_cached`：讀取**訓練段**，呼叫 `auto_period.estimate_period`，結果存到 `auto_period_cache/`。
2. `m1_select.select_period`：最終候選只有一個就直接用；有多個時，每個候選以 H = 96、種子 2023 各訓練一次，取**驗證集** MSE 最低者，選擇結果也寫進快取。同一資料集的其他 H 與種子直接沿用，不重複訓練。
3. 照常訓練與測試，最後在 `results.csv` 寫一列。

快取檔名：v1 為 `<資料集>_L720_k5.json`，v2 為 `<資料集>_L720_k5_v2.json`。快取的選擇結果以「種子、H、學習率、epoch、patience、batch size」為鍵，這些設定改變時會重新挑選。

## `results.csv`

欄位依 `docs/spec.md`：`exp,model,dataset,L,H,w,variant,train_ratio,corruption,seed,mse,mae,params,epoch_time_s`。

| variant | 意義 |
| --- | --- |
| `default` | 論文的 w（`--period_len`） |
| `auto` | M1 v1 |
| `auto_v2` | M1 v2 |

- `dataset` 欄：ETT 系列為 `ETTh1` 等；`--data custom` 的資料集用檔名主幹（`electricity`、`weather`、`exchange_rate`、`traffic`）。
- ETTh1、ETTm1（論文 w 與 v1）在另一台電腦跑，`epoch_time_s` 不可跨這兩組比較。
- 數字彙整：`python scripts/M1/summarize.py` 會重新產生 `docs/M1_summary.md` 與 `docs/figures/M1_rel_mse_vs_default.png`。

## 檔案地圖

**新增**

| 路徑 | 用途 |
| --- | --- |
| `auto_period.py` | 估計演算法（只看訓練資料）；`PRESETS` 定義 v1、v2 |
| `m1_select.py` | 接到訓練流程：快取、驗證集挑選、寫 `results.csv` |
| `auto_period_cache/` | 各資料集的估計與挑選結果 |
| `results.csv` | 每次執行一列 |
| `scripts/M1/*.sh` | 七個資料集的執行腳本 |
| `scripts/M1/summarize.py` | 產生彙整表與圖 |
| `scripts/M1/tune_auto_period.py` | 合成資料的閾值網格 → `docs/M1_threshold_grid.csv` |
| `scripts/M1/diag_flat_acf.py` | v1 / v2 的合成資料診斷 → `docs/M1_diag_flat_acf.csv` |
| `tests/synthetic.py` | 合成資料產生器 |
| `tests/test_auto_period.py` | 估計演算法的測試（15 項） |
| `tests/test_crop_rule.py` | 裁切規則的測試（4 項） |
| `docs/M1_*.md`、`docs/figures/` | 文件與圖 |

## 動到共用程式的地方（merge 時請注意）

| 檔案 | 改動 | 對其他工作項的影響 |
| --- | --- | --- |
| `models/SparseTSF.py` | **L 或 H 不整除 w 的裁切規則**：輸入只保留最後 n·w 點（n = ⌊L/w⌋，平均值也只用這段）；輸出預測 m·w 點（m = ⌈H/w⌉）後取前 H 點；加上 w 範圍檢查 | w 整除 L、H 時與原程式**完全相同**（`tests/test_crop_rule.py` 驗證 w = 24）。E2 掃描不整除的 w 也需要這個改動 |
| `exp/exp_main.py` | `test()` 回傳 `(mse, mae)`；記錄每個 epoch 秒數；載入 checkpoint 時 `map_location` 改用 `self.device`（原本寫死 `cuda:0`） | 訓練與測試行為不變 |
| `run_longExp.py` | 新增上表參數；checkpoint 資料夾名稱多了 `_w{period_len}`，避免不同 w 共用同一個 checkpoint；加 `--results_csv` 時訓練後寫 `results.csv` | 不加新參數時行為與原本相同，不寫 `results.csv`；`exp.test()` 沒有回傳值時（例如 E1 換掉的 Exp）也照常執行 |
| `.gitignore` | 加入 `checkpoints/` | — |

測試集的 `drop_last = False`（論文附錄 D.1 的 bug 修正）官方程式本來就有，本分支沒有改動。

## v1 與 v2

| | v1（spec 字面版） | v2（主要方法） |
| --- | --- | --- |
| ACF 確認 | 候選本身必須是 ACF 局部最大值 | 候選 ±1 內有局部最大值即可；相差 1 以內的候選併成一個峰 |
| 超長週期的因數 | [2, 24] 中最大的 5 個 | [2, 24] 中依排序平均挑 5 個（含最小、最大） |
| ETTm1 / Weather 選出的 w | 6 / 11 | 2 / 2 |

- 選 v2 為主要方法的理由，以及不做 v3 的理由，見 `M1_devlog.md` 步驟 14。
- **重現 v1**：`--ap_version v1`，或用腳本的 `auto` 選項（已固定為 v1）。加入 v2 之前的程式碼狀態在 tag **`m1-v1`**（`git checkout m1-v1`）。
- `estimate_period()` 的函式參數預設仍是 v1 的值；流程（`run_longExp.py`）預設是 v2。

## 測試

```bash
python tests/test_auto_period.py   # 15 passed
python tests/test_crop_rule.py     # 4 passed
```

兩者都不需要資料集，只用合成資料；`test_crop_rule.py` 會建立模型做前向計算。

## 目前狀態與待辦

- 七個資料集（ETTh1、ETTh2、Electricity、ETTm1、Weather、Exchange、Traffic）的 v1、論文 w 都已跑完，ETTm1、Weather 另有 v2，結果在 `results.csv`。
- 待 E2（掃描 w = 1 到 48）完成後，比較「M1 選到的 w」與「掃描找到的最佳 w」，以及兩者的訓練次數。
- 其他待辦見 `M1_devlog.md` 的「待辦（跨步驟）」。
