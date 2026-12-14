# SparseTSF E1／E2 延伸實驗

此專案包含 SparseTSF 官方程式及 E1（資料穩健性）和 E2（週期敏感度）。
官方原始碼版本：`956823c43739ffd95f89d0c2b3c73897a37a1c07`。
官方來源與授權請見 [SparseTSF](https://github.com/lss-1138/SparseTSF) 和根目錄的 `LICENSE`。
FITS 模型及授權位於 `E1/vendor/`，來源為 [FITS 官方程式](https://github.com/VEWOXIC/FITS/tree/d040bb015b6299da26d879b90dd19c80fb72c160)。

## 查看結果

- `E1/results.csv`：ETTh1 上三個模型、各條件的三種子平均測試 MSE。
- `E2/results.csv`：ETTh1 上各週期的三種子平均測試 MSE，以及相對週期 24 的變化。

兩組既有結果皆使用 720 步輸入、96 步預測與種子 0、1、2。

## 執行

使用 Python 3.11，在專案根目錄安裝依賴，並下載 ETTh1。
以下是 Windows PowerShell 指令：

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force E1/dataset | Out-Null
curl.exe -fL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv -o E1/dataset/ETTh1.csv
```

E1 若已有結果會直接結束；要重新訓練，先把既有 CSV 改名，再執行
`python E1/run_e1.py`。E1 共 81 次訓練。

E2 可執行 `python E2/run_e2.py --output E2/rerun.csv` 另存結果。
E2 目前直接呼叫官方入口，新重跑沿用官方種子 2023、2024、2025，與隨附正式結果的種子不同。

## 上傳 Git

將 ZIP 解壓縮。把解壓後的檔案匯入 repo 並提交，ZIP 是傳遞用的壓縮檔。
資料集、快取和訓練產物請留在本機。
