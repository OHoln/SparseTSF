# SparseTSF 小組專題：M1 / M2 程式交接

此套件以現有 M1 + M2 原始碼為基底，保留原始 SparseTSF 的 LICENSE、README 與引用資訊。小組 GitHub：https://github.com/OHoln/SparseTSF 。此 ZIP 尚未推送。E1/E2 專屬腳本未出現在目前提供的備份中，需向負責組員取得，不代表已整合全組實驗。

## 安裝與資料

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q tests
```

下載原始 README 所述資料，放進 `dataset/`（不提交至 GitHub）：`ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `electricity.csv`, `weather.csv`。訓練設定：L=720，H=96/720，Adam lr=0.02，最多 30 epochs，patience=5，seeds=2023/2024/2025，entropy=0。M1 候選快取已保留。各分支裁切後個別減均值。

## M2 重現指令（於專案根目錄執行）

```bash
python scripts/M2/run.py --datasets ETTh1 ETTh2 electricity --variants fixed --horizons 96 720 --seeds 2023 2024 2025 --epochs 30
python scripts/M2/run.py --datasets ETTm1 weather --variants fixed m1 --horizons 96 720 --seeds 2023 2024 2025 --epochs 30
python scripts/M2/plot.py
```

只補跑報告未完成的一組：

```bash
python -u scripts/M2/run.py --datasets electricity --variants fixed --horizons 720 --seeds 2025 --epochs 30
```

Electricity H720 的 M2 測試自動採用 B.ipynb 的 streaming evaluation（float64 累計 MAE/MSE/RSE），不累積全部預測陣列。其他設定保留原測試流程。訓練與 batch size 不變。這項整合需以實際資料再次驗證。

## 結果與版本管理

- `results.csv`：原始 M1 紀錄與 41 筆已完成 M2 紀錄，維持原 runner 欄位，重跑會追加。
- `experiment_records/M2/`：報告當時的凍結結果（原始、去重、比較、權重、來源註記）。不會被 runner 更新；補跑後應另產生新版統計，保留舊版來源。
- `m2_weights/`：可確認的 S1/S2 與 C 權重原始 CSV；不確定是否對應 B 的 Electricity 權重隔離於 `experiment_records/unverified_weights/`，不可直接當成正式結果。
- `notebooks/`：已更新路徑的 Colab 指令及 B 修正歷史，已清除輸出；B 是歷史紀錄，不要直接在已修正版本重複執行 patch cell。
- 41/42 組已完成，Electricity H720 seed2025 未完成；不以估計值冒充實測。ETTm1/Electricity 正式權重缺失。B epoch time 為重建，params 由架構推得；不同 GPU 的時間不能直接公平比較。
- `scripts/M1/` 與 `docs/M1_README.md`：組員 M1 原始碼、重現說明；`scripts/SparseTSF/`：原論文腳本。

## 推送到小組既有 GitHub

建議先 clone 小組 repo，從最新預設分支建立 `m2-cleanup`，比較此 ZIP 與現有 repo 的差異，只合併 M2 相關檔案，尤其 `run_longExp.py`、`exp/exp_main.py`、`models/SparseTSF.py` 等共用檔不可直接覆蓋組員新版。保留 E1/E2 檔案與原 Git 歷史。檢查 `git status`、`git diff` 後 commit，推送分支並開 Pull Request。禁止提交 dataset、checkpoints、原始大型輸出或憑證。

## 驗證紀錄

CPU 環境：Python 語法編譯通過；pytest 20/20 通過。未重新執行完整資料集訓練，未驗證遠端 Git 分支的相容性。
