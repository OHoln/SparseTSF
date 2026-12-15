# readme：資料探勘期末專題（第四組）SparseTSF 週期設定的自動化與延伸實驗

程式碼：<https://github.com/OHoln/SparseTSF>（`main` 分支為最終版本）。以 SparseTSF 官方程式（ICML 2024，<https://github.com/lss-1138/SparseTSF>，commit `956823c`，保留在 tag `official-base`）為基礎，包含四個工作項：

| 工作項 | 內容 | 主要程式 |
| --- | --- | --- |
| M1 | 只用訓練集自動估計週期 w | `auto_period.py`、`m1_select.py`、`scripts/M1/` |
| M2 | 多個週期各一個分支，用可學習的 Softmax 權重融合 | `models/SparseTSF_M2.py`、`scripts/M2/` |
| E1 | 小樣本、雜訊、缺值、離群值下比較 SparseTSF、DLinear、FITS | `E1/` |
| E2 | 只換週期 w，量測測試 MSE 的變化 | `E2/` |

---

## 1. 實驗環境

### 1.1 硬體與作業系統

| 項目 | 規格 |
| --- | --- |
| 作業系統 | Windows 11 |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU（8 GB，驅動 592.00）；M1 的 ETTh1、ETTm1 前期在 NVIDIA GeForce RTX 3070（8 GB）上執行 |
| 其他 | M2 部分實驗在 Google Colab 執行；E1 以 CPU 也可執行（程式設定 `torch.set_num_threads(4)`） |

不同電腦的訓練時間（`results.csv` 的 `epoch_time_s`）不能直接比較；MSE 已在 ETTh1 上對照兩台電腦，差異只在浮點誤差等級。

### 1.2 軟體版本

| 套件 | 實驗使用的版本 | 備註 |
| --- | --- | --- |
| Python | 3.12.10 | E1/E2 的組員使用 3.11，也可執行 |
| PyTorch | 2.7.0+cu128 | RTX 50 系列 GPU 需要 CUDA 12.8 版（cu128）；其他 GPU 可用一般版本 |
| NumPy | 1.26.3 | 2.x 也可執行（程式已把 `np.Inf` 改為 `np.inf`） |
| pandas | 2.2.3 | |
| scikit-learn | 1.4.2 | 只用到 `StandardScaler` |
| matplotlib | 3.9.0 | 畫圖用 |
| Git Bash | 任一版本 | Windows 上執行 `scripts/M1/*.sh` 需要 bash |

### 1.3 安裝步驟

以下指令都在 repo 根目錄（`SparseTSF/`）執行。

```bash
git clone https://github.com/OHoln/SparseTSF.git
cd SparseTSF

# 1. 先安裝 PyTorch（依自己的 GPU 選 CUDA 版本，見 https://pytorch.org/get-started/locally/）
#    RTX 50 系列：
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
#    只用 CPU：
# python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. 其餘套件
python -m pip install -r requirements.txt

# 3. 確認 GPU 可用（印出 True 代表會用 GPU 訓練）
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`requirements.txt` 只列套件名稱（numpy、matplotlib、pandas、scikit-learn、torch），要完全重現請依 1.2 的版本安裝，例如 `python -m pip install numpy==1.26.3 pandas==2.2.3 scikit-learn==1.4.2 matplotlib==3.9.0`。

---

## 2. 資料集

### 2.1 來源

所有資料集都是長期時間序列預測的公開基準資料，取自 Autoformer 作者整理的 Google Drive（SparseTSF 官方 README 指定的來源）：

<https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy>

| 檔名 | 內容 | 取樣間隔 | 列數 | 變數數 | 論文的 w | 原始來源 |
| --- | --- | --- | --- | --- | --- | --- |
| `ETTh1.csv`、`ETTh2.csv` | 電力變壓器油溫與負載 | 1 小時 | 17,420 | 7 | 24 | [ETDataset](https://github.com/zhouhaoyi/ETDataset) |
| `ETTm1.csv` | 同上 | 15 分鐘 | 69,680 | 7 | 4 | [ETDataset](https://github.com/zhouhaoyi/ETDataset) |
| `electricity.csv` | 321 位用戶的用電量 | 1 小時 | 26,304 | 321 | 24 | UCI Electricity Load Diagrams |
| `traffic.csv` | 862 個感測器的道路佔有率 | 1 小時 | 17,544 | 862 | 24 | 美國加州交通局（PeMS） |
| `weather.csv` | 21 項氣象指標 | 10 分鐘 | 52,696 | 21 | 4 | 德國 Max Planck 生物地球化學研究所氣象站 |
| `exchange_rate.csv` | 8 國貨幣匯率 | 1 天 | 7,588 | 8 | 無 | Lai et al.（LSTNet） |

（列數不含標題列；Exchange 沒有 SparseTSF 官方腳本，論文沒有對應的 w。）

### 2.2 放置位置

- M1、M2：CSV 直接放在 `dataset/`，例如 `dataset/ETTh1.csv`。檔名要和上表相同（大小寫一致）。
- E1、E2：另外讀取 `E1/dataset/ETTh1.csv`，需要再放一份（或複製 `dataset/ETTh1.csv`）。E1/E2 的組員是從 ETDataset 直接下載：

```bash
mkdir -p E1/dataset
curl -fL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv -o E1/dataset/ETTh1.csv
```

資料集、checkpoint 與訓練產物都不放進 repo（已寫在 `.gitignore`）。

### 2.3 切分方式

沿用官方程式（`data_provider/data_loader.py`）：

- ETTh：前 12 個月訓練、接著 4 個月驗證、4 個月測試（8,640 / 2,880 / 2,880 列）。
- ETTm：同樣的月份切分，列數 ×4（34,560 / 11,520 / 11,520）。
- 其他資料集：依時間順序 70% / 10% / 20%。
- 標準化只用訓練段計算平均與標準差。測試集的 `drop_last` 已關閉（論文附錄 D.1 提到的 bug，官方程式已修正）。

---

## 3. 如何執行

以下指令都在 repo 根目錄執行。Windows 請用 Git Bash 執行 `.sh` 腳本，`python` 指令在 PowerShell 或 Git Bash 都可以。

### 3.0 共同設定

| 設定 | 值 |
| --- | --- |
| 輸入長度 L | 720 |
| 預測長度 H | 96、192、336、720（M2、E1、E2 只做部分） |
| 模型 | SparseTSF，線性版（`--model_type linear`） |
| 最佳化 | Adam，學習率 0.02（ETTh2、Traffic 為 0.03），最多 30 epoch，early stopping patience 5 |
| Batch size | 256（Electricity、Traffic 128；Exchange 32；E1 64） |
| 種子 | M1、M2：2023、2024、2025；E1、E2：0、1、2 |

### 3.1 單元測試（約 1 分鐘，不需要資料集）

```bash
python tests/test_crop_rule.py                            # 裁切規則：4 項，w = 24 時與官方原版輸出完全相同
python tests/test_auto_period.py                          # M1 週期估計：15 項，合成資料
python -m unittest discover -s tests -p test_m2.py        # M2 多分支模型的形狀、梯度、單分支等價
```

### 3.2 M1：自動估計週期 w

**用腳本跑（建議）**：每個資料集一個腳本，參數依序為 `variant`、預測長度、種子。

```bash
# 參數：variant  預測長度（空白分隔，加引號）  種子
bash scripts/M1/etth1.sh       auto    "96 192 336 720" "2023 2024 2025"   # M1 估出的 w
bash scripts/M1/etth1.sh       default "96 192 336 720" "2023 2024 2025"   # 論文的 w（對照組）
bash scripts/M1/ettm1.sh       auto_v2 "96 192 336 720" "2023 2024 2025"   # M1 主要版本 v2
bash scripts/M1/weather.sh     auto_v2 "96 192 336 720" "2023 2024 2025"
bash scripts/M1/exchange.sh    auto    "96 192 336 720" "2023 2024 2025"
```

| 腳本 | 資料集 | 可用的 variant |
| --- | --- | --- |
| `etth1.sh`、`etth2.sh`、`electricity.sh`、`traffic.sh` | 小時資料 | `auto`（M1）、`default`（論文 w = 24） |
| `ettm1.sh`、`weather.sh` | 15 / 10 分鐘資料 | `auto`（v1）、`auto_v2`（v2，主要）、`default`（論文 w = 4） |
| `exchange.sh` | 匯率 | `auto` |

- 小時資料與 Exchange 的 v1、v2 估計結果相同，所以只有 `auto`。
- 每次訓練在 `results.csv` 追加一列（`exp = M1`），log 寫到 `logs/M1/<資料集>_<variant>_720_<H>_seed<種子>.log`。
- 第一次對某資料集執行 `auto` 時會先估計週期；若有多個候選，會以 H = 96、種子 2023 每個候選各訓練一次，用驗證集 MSE 挑選（ETTm1、Weather 各多 5 次訓練）。結果存到 `auto_period_cache/`，之後直接讀取。repo 已附上快取，刪掉該資料集的 JSON 檔即可重新估計。
- 大約時間（RTX 5050）：ETTh1 一次訓練不到 1 分鐘；Electricity、Traffic 較久（數十分鐘）。

**直接呼叫訓練入口**：

```bash
python -u run_longExp.py --is_training 1 --root_path ./dataset/ --data_path ETTh1.csv \
  --model_id ETTh1_720_96 --model SparseTSF --data ETTh1 --features M \
  --seq_len 720 --pred_len 96 --model_type linear --enc_in 7 \
  --train_epochs 30 --patience 5 --itr 1 --batch_size 256 --learning_rate 0.02 \
  --num_workers 0 --seed 2023 \
  --auto_period --results_csv
```

| 參數 | 說明 |
| --- | --- |
| `--auto_period` | 用 M1 估出的 w 取代 `--period_len`；不加時用 `--period_len`（預設 24） |
| `--ap_version v1\|v2` | M1 版本，預設 v2（主要方法）；v1 為照規格字面實作的對照組 |
| `--ap_k` | 頻譜候選數，預設 5 |
| `--seed` | 只跑這個種子；不給時沿用官方 `--itr`（從 2023 開始） |
| `--results_csv` | 把結果追加到 `results.csv`；不加則不寫 |
| `--exp_name` | `results.csv` 的 `exp` 欄；給值時也會寫入 |
| `--no_results_csv` | 一律不寫 `results.csv`（優先於上面兩個） |

其他資料集只要換 `--data_path`、`--data`、`--enc_in`：Electricity 為 `electricity.csv custom 321`，Traffic 為 `traffic.csv custom 862`，Weather 為 `weather.csv custom 21`，Exchange 為 `exchange_rate.csv custom 8`，ETTm1 為 `ETTm1.csv ETTm1 7`。

**只估計週期、不訓練**：

```bash
python auto_period.py dataset/ETTh1.csv --train_rows 8640 --L 720
```

`--train_rows` 是訓練段的列數（ETTh 為 8640、ETTm 為 34560，其他資料集為總列數 × 0.7 取整數）。這個入口使用 v1 的預設值；在 Python 中可用 `estimate_period(x, 720, **PRESETS['v2'])` 指定 v2。

**彙整結果**：

```bash
python scripts/M1/summarize.py     # 由 results.csv 產生 docs/M1_summary.md 與圖表
python scripts/M1/tune_auto_period.py   # 重跑閾值網格（合成資料），輸出 docs/M1_threshold_grid.csv
```

### 3.3 M2：多週期 Softmax 融合

```bash
# 冒煙測試（2 個 epoch，只確認能跑）
python scripts/M2/run.py --datasets ETTh1 --horizons 96 --seeds 2023 --epochs 2 --smoke

# 主要實驗：固定候選集合 {6, 12, 24, 48, 168}
python scripts/M2/run.py --datasets ETTh1 ETTh2 electricity --variants fixed --horizons 96 720 --seeds 2023 2024 2025 --epochs 30

# 長週期資料：固定集合，以及改用 M1 的候選當集合
python scripts/M2/run.py --datasets ETTm1 weather --variants fixed m1 --horizons 96 720 --seeds 2023 2024 2025 --epochs 30

# 畫權重變化圖
python scripts/M2/plot.py
```

| 參數 | 說明 |
| --- | --- |
| `--datasets` | `ETTh1`、`ETTh2`、`electricity`、`ETTm1`、`weather` |
| `--variants` | `fixed`（固定集合）、`m1`（M1 候選當集合）、`baseline`（論文 w 的單一 SparseTSF）、`m1_single`（M1 選出的單一 w） |
| `--entropy` | 熵正則係數，預設 0 |
| `--horizons`、`--seeds`、`--epochs` | 預測長度、種子、epoch 數 |

結果追加到 `results.csv`（`exp = M2`，`w` 欄為逗號分隔的週期清單），每個 epoch 的權重寫到 `m2_weights/`。報告使用的凍結結果在 `experiment_records/M2/`。

### 3.4 E1：訓練資料穩健性

```bash
python E1/run_e1.py
```

- 3 個模型（SparseTSF、DLinear、FITS）× 3 個種子 × 9 種條件，共 81 次訓練；ETTh1、H = 96。
- 9 種條件：乾淨、小樣本 5% / 50%、高斯雜訊 σ = 0.1 / 0.5、隨機缺失 10% / 30%、離群值 1% / 5%。擾動只加在訓練集。
- 輸出 `E1/results.csv`（每種條件三個模型的平均測試 MSE）。若檔案已存在會直接結束；要重跑請先把既有的 `E1/results.csv` 改名。
- FITS 程式取自官方 repo（<https://github.com/VEWOXIC/FITS>），放在 `E1/vendor/`，保留原授權。

### 3.5 E2：週期敏感度

```bash
python E2/run_e2.py --output E2/rerun.csv
```

- 依序以 w = 24、2、3、4、8、12 呼叫官方訓練入口，ETTh1、H = 96。
- 參數：`--periods`（要比較的 w，預設 2 3 4 8 12）、`--epochs`（預設 30）、`--itr`（每個 w 的重複次數，預設 3，種子從 2023 開始）、`--output`（輸出 CSV，不可已存在）。
- 隨附的 `E2/results.csv` 使用種子 0、1、2；重跑時會用官方種子 2023–2025，數字會略有不同。
- `E2/local_compat/sitecustomize.py` 只在執行期補上 NumPy 2 移除的 `np.Inf`，以及沒有 GPU 時改用 CPU，不修改官方程式。

### 3.6 官方原始實驗

官方的論文重現腳本保留在 `scripts/SparseTSF/`，例如：

```bash
bash scripts/SparseTSF/linear/etth1.sh
```

---

## 4. 結果檔案

| 檔案 | 內容 |
| --- | --- |
| `results.csv` | M1、M2 每次訓練一列：`exp, model, dataset, L, H, w, variant, train_ratio, corruption, seed, mse, mae, params, epoch_time_s` |
| `auto_period_cache/*.json` | M1 對每個資料集的估計結果、候選與驗證集挑選紀錄 |
| `docs/M1_summary.md`、`docs/figures/` | M1 的數字表與圖 |
| `experiment_records/M2/` | M2 的結果、與論文 w 的對照、權重統計 |
| `E1/results.csv`、`E2/results.csv` | E1、E2 的平均測試 MSE |

## 5. 其他文件

- `docs/spec.md`：小組共同規格。
- `docs/M1_README.md`、`docs/M1_report.md`、`docs/M1_devlog.md`：M1 的使用說明、成果報告、開發紀錄。
- `README_M2.md`、`README_GITHUB.md`：M2 說明。
- `README_E1_E2.md`：E1、E2 說明。

## 6. 主要結果

所有數字都是測試集 MSE 的種子平均，輸入長度 L = 720。完整數字見各工作項的結果檔。

**M1**（種子 2023、2024、2025）
- 小時資料（ETTh1、ETTh2、Electricity、Traffic）都估出 w = 24，與論文相同，不需要額外訓練。
- 長週期資料（ETTm1、Weather）偵測到 96、144，改從因數中由驗證集選出 w = 2。和論文的 w = 4 相比，8 組（2 個資料集 × 4 個預測長度）中 6 組 MSE 較低，最差的一組高 0.35%；代價是參數量約為 4 倍。
- Exchange 判定為沒有週期。

**M2**（種子 2023、2024、2025；與論文 w 的 SparseTSF 比較，來源 `experiment_records/M2/matched_comparison.csv`）

| 資料集 | M2 週期組合 | H = 96 | H = 720 |
| --- | --- | --- | --- |
| ETTh1 | 6, 12, 24, 48, 168 | +2.08% | +0.45% |
| ETTh2 | 6, 12, 24, 48, 168 | −3.72% | −0.46% |
| Electricity | 6, 12, 24, 48, 168 | −2.37% | −0.81%（只有 2 個種子） |
| ETTm1 | 6, 12, 24, 48, 168 | +0.05% | +0.16% |
| ETTm1 | M1 的候選 24, 12, 8, 4, 2 | −1.54% | −0.43% |
| Weather | 6, 12, 24, 48, 168 | +0.77% | +0.49% |
| Weather | M1 的候選 24, 16, 8, 4, 2 | −0.68% | +0.05% |

負值代表比論文設定好。M2 的參數量較多（例如 H = 96 時 2,822，論文 w = 24 為 145）。Electricity H = 720 種子 2025 沒有跑完，未用估計值補上。

**E1**（ETTh1、H = 96、種子 0、1、2）：九種訓練資料條件下，SparseTSF 的 MSE 都低於 DLinear 和 FITS。只用 5% 訓練資料時，SparseTSF 為 0.368，DLinear 升到 0.655。

**E2**（ETTh1、H = 96、種子 0、1、2）：w = 24 最好（0.3627）；w 換成 2、3、4、8、12 時 MSE 高 3.24%–5.23%。

## 7. 分支

| 分支 / tag | 內容 |
| --- | --- |
| `main` | 最終版本：M1、M2、E1、E2 全部合併 |
| `integration` | 合併用的分支，目前與 `main` 相同 |
| `m1-auto-period` | M1 的開發分支 |
| `M2` | M2 的開發分支 |
| `e1-e2-experiments` | E1、E2 的程式 |
| tag `official-base` | 官方 SparseTSF 原始程式碼 |

---

# 以下為官方 SparseTSF README（原文）

# SparseTSF


[[Poster|海报]](https://drive.google.com/file/d/1pJ32EdIPgtRAYTQWYd768N6lPxtDx3sV/view?usp=drive_link) -
[[Slides|幻灯片]](https://drive.google.com/file/d/1UJOwT0SOEoBsPVaLEBX4gMhNKZX7CF9q/view?usp=drive_link) - 
[[中文解读]](https://zhuanlan.zhihu.com/p/701070533)

Welcome to the official repository of the SparseTSF paper: 

**Conference** version **(ICML 2024 Oral)**："[SparseTSF: Modeling Long-term Time Series Forecasting with *1k* Parameters](https://arxiv.org/pdf/2405.00946)"

**Journal** version **(TPAMI 2026)**: "[SparseTSF: Lightweight and Robust Time Series Forecasting via Sparse Modeling](https://ieeexplore.ieee.org/abstract/document/11141354)" 


If this is your first time learning about SparseTSF, we highly recommend starting with the [Journal version (TPAMI 2026)](https://ieeexplore.ieee.org/abstract/document/11141354), which provides a more comprehensive and thorough introduction, theoretical analysis, and experimental evaluation.


## Updates
🚩 **News** (2025.08): 
Congratulations! The extended version of SparseTSF has been accepted by **[TPAMI 2026](https://ieeexplore.ieee.org/abstract/document/11141354)**. It introduces three new contributions:
(i) a new variant **SparseTSF/MLP**; (ii) a more in-depth theoretical analysis regarding **implicit regularization**; (iii) a more comprehensive and **extensive evaluation**.

🚩 **News** (2025.05): Our latest work, [**TQNet**](https://github.com/ACAT-SCUT/TQNet), has been accepted to **ICML 2025**. TQNet is a powerful successor to [**CycleNet**](https://github.com/ACAT-SCUT/CycleNet), addressing its limitation in *modeling inter-variable correlations* effectively.

🚩 **News** (2024.10):
We have introduced a new variant, **SparseTSF/MLP**, which replaces the fully connected linear layer with a dual-layer MLP structure. SparseTSF/MLP enhances non-linear learning capabilities, demonstrating stronger competitiveness on _high-dimensional multivariate datasets_, such as Traffic (Average MSE **0.412 -> 0.396**).

🚩 **News** (2024.09): Another one of our recent works, [**CycleNet**](https://github.com/ACAT-SCUT/CycleNet) has been accepted as **NeurIPS 2024 Spotlight**.
CycleNet, similar to SparseTSF, focuses on _leveraging data periodicity_. However, it distinguishes itself by introducing a novel RCF technique, which uses _**learnable** recurrent cycles_ to explicitly model periodic patterns.

🚩 **News** (2024.07): We have now fixed a long-standing bug (see description in [FITS](https://github.com/VEWOXIC/FITS) and [TFB](https://github.com/decisionintelligence/TFB) ) in the code framework and supplemented the full results (including **MSE and MAE**) of SparseTSF after fixing the bug in [this table](https://github.com/lss-1138/SparseTSF?tab=readme-ov-file#full-results).

🚩 **News** (2024.06): **SparseTSF** paper has been accepted as **ICML 2024 _Oral_** (acceptance rate less than 1.5%).

**Please note that** [**SparseTSF**](https://github.com/lss-1138/SparseTSF), [**CycleNet**](https://github.com/ACAT-SCUT/CycleNet), and [**TQNet**](https://github.com/ACAT-SCUT/TQNet) represent our continued exploration of **leveraging periodicity** for long-term time series forecasting (LTSF). 
The differences and connections among them are as follows:

|                            Model                             |        Use of Periodicity         |            Technique             |                   Effect                   |      Efficiency      |                   Strengths                   |                      Limitation                       |
| :----------------------------------------------------------: | :-------------------------------: | :------------------------------: | :----------------------------------------: | :------------------: | :-------------------------------------------: | :---------------------------------------------------: |
| [**SparseTSF**](https://github.com/lss-1138/SparseTSF)  <br> **(ICML 2024 Oral**) |    Indirectly via downsampling    | Cross-Period Sparse Forecasting  |             Ultra-light design             |   < 1k parameters    |       Extremely lightweight, near SOTA        | Hard to model long periods without extending the input length **(solved by CycleNet)** |
| [**CycleNet**](https://github.com/ACAT-SCUT/CycleNet) <br> **(NeurIPS 2024 Spotlight)** | Explicit via learnable parameters | Residual Cycle Forecasting (RCF) |         Better use of periodicity          | 100k ~ 1M parameters |      Strong performance on periodic data      | Fails in multivariate modeling **(solved by TQNet)**  |
|                  [**TQNet**](https://github.com/ACAT-SCUT/TQNet) <br> **(ICML 2025)**                   |    Serve as global correlations     |   Temporal Query in attention mechanism  | Robust inter-variable correlation modeling |    ~1M parameters    | Enhanced multivariate forecasting performance |     Hard to scale to ultra-long look-back inputs due to low SNR in multivariate histories      |

## Introduction
SparseTSF is a novel, extremely lightweight model for Long-term Time Series Forecasting (LTSF).
At the heart of SparseTSF lies the **Cross-Period Sparse Forecasting** technique, which simplifies the forecasting task by decoupling the periodicity and trend in time series data.

Technically, it first downsamples the original sequences with constant periodicity into subsequences, then performs predictions on each downsampled subsequence, simplifying the original time series forecasting task into a cross-period trend prediction task. 

![image](Figures/Model.png)

Intuitively, SparseTSF can be perceived as a sparsely connected linear layer performing sliding prediction across periods

![image](Figures/Sparse.png)

This approach yields two benefits: (i) effective decoupling of data periodicity and trend, enabling the model to stably identify and extract periodic features while focusing on predicting trend changes, and (ii) extreme compression of the model's parameter size, significantly reducing the demand for computational resources.

![img.png](Figures/Table2.png)

SparseTSF achieves near state-of-the-art prediction performance with less than **_1k_** trainable parameters, which makes it **_1 ~ 4_** orders of magnitude smaller than its counterparts.

![img.png](Figures/Table4.png)

Additionally, SparseTSF showcases remarkable generalization capabilities (cross-domain), making it well-suited for scenarios with limited computational resources, small samples, or low-quality data.

![img.png](Figures/Table7.png)

The proposed Sparse technique functions as a form of **structural implicit regularization**, guiding the model to focus on the most informative elements within historical periods. This mechanism substantially improves the model’s robustness.
![img.png](Figures/Figure5.png)


Furthermore, the distribution of normalized weights learned by the trained SparseTSF model provides additional evidence for this effect.
![img.png](Figures/Figure6.png)





## Getting Started

### Environment Requirements

To get started, ensure you have Conda installed on your system and follow these steps to set up the environment:

```
conda create -n SparseTSF python=3.8
conda activate SparseTSF
pip install -r requirements.txt
```

### Data Preparation

All the datasets needed for SparseTSF can be obtained from the [Google Drive](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy) provided in Autoformer. 
Create a separate folder named ```./dataset``` and place all the CSV files in this directory. 
**Note**: Place the CSV files directly into this directory, such as "./dataset/ETTh1.csv"

### Training Example

You can easily reproduce the results from the paper by running the provided script command. For instance, to reproduce the main results, execute the following command:

```
sh run_all.sh
```

Similarly, you can specify separate scripts to run independent tasks, such as obtaining results on etth1:

```
sh scripts/SparseTSF/linear/etth1.sh;
```

## Usage on Your Data

SparseTSF relies on the inherent periodicity in the data. If you intend to use SparseTSF on your data, please first ascertain **whether your data exhibits periodicity**, which can be determined through ACF analysis. 

We provide an example in the [ACF_ETTh1.ipynb](https://github.com/lss-1138/SparseTSF/blob/main/ACF_ETTh1.ipynb) notebook to determine the primary period of the ETTh1 dataset. You can utilize it to ascertain the periodicity of your dataset and set the `period_len` parameter accordingly.
Alternatively, you can set it to [2-6] when the period length is excessively large, as mentioned in the paper.



## Contact
If you have any questions or suggestions, feel free to contact:
- Shengsheng Lin ([cslinshengsheng@mail.scut.edu.cn]())
- Weiwei Lin ([linww@scut.edu.cn]())
- Wentai Wu ([wentaiwu@jnu.edu.cn]())


## Citation
If you find this repo useful, please cite our paper.

```
@article{lin2026sparsetsf,
  author={Lin, Shengsheng and Lin, Weiwei and Wu, Wentai and Chen, Haojun and Chen, C. L. Philip},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, 
  title={SparseTSF: Lightweight and Robust Time Series Forecasting via Sparse Modeling}, 
  year={2026},
  volume={48},
  number={1},
  pages={170-183},
  doi={10.1109/TPAMI.2025.3602445}
}
```

```
@inproceedings{lin2024sparsetsf,
  title={SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters},
  author={Lin, Shengsheng and Lin, Weiwei and Wu, Wentai and Chen, Haojun and Yang, Junjie},
  booktitle={Forty-first International Conference on Machine Learning},
  year={2024}
}
```


## Acknowledgement

We extend our heartfelt appreciation to the following GitHub repositories for providing valuable code bases and datasets:

https://github.com/lss-1138/SegRNN

https://github.com/VEWOXIC/FITS

https://github.com/yuqinie98/patchtst

https://github.com/cure-lab/LTSF-Linear

https://github.com/zhouhaoyi/Informer2020

https://github.com/thuml/Autoformer

https://github.com/MAZiqing/FEDformer

https://github.com/alipay/Pyraformer

https://github.com/ts-kim/RevIN

https://github.com/timeseriesAI/tsai
