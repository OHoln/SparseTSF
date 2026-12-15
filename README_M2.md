> 歷史開發說明；最新執行方式、正式結果及 Electricity 修正請見 README_GITHUB.md。

# M2 多分支軟融合
以提供的 m1-auto-period ZIP 為基底；沿用各分支裁切後均值，非原 spec 共用一次均值。保留 M1 原始 results.csv。

## 執行（repo 根目錄）
- 安裝：`pip install -r requirements.txt`
- 測試：`python -m unittest discover -s tests -p test_m2.py`
- 資料放 dataset/，檔名 ETTh1.csv、ETTh2.csv、electricity.csv、ETTm1.csv、weather.csv。
- 煙霧測試：`python scripts/M2/run.py --datasets ETTh1 --horizons 96 --seeds 2023 --epochs 2 --smoke`
- 主要：`python scripts/M2/run.py --datasets ETTh1 ETTh2 electricity --horizons 96 720`
- 延伸：`python scripts/M2/run.py --datasets ETTm1 weather --variants fixed m1 --horizons 96 720`
- 選做：主要命令加 `--entropy 0.01`；補 H=192 336 時替換 horizons。
- 繪圖：`python scripts/M2/plot.py`
- 結果：results.csv 的 exp=M2；w 欄位多分支使用逗號分隔字串；m2_weights/ 包含 epoch 0、每 epoch、最佳 checkpoint；m2_figures/ 包含圖與統計。
- M1 參考資料：附帶 results.csv 已有 default 與 auto_v2；ETTm1/weather default w=4，auto_v2 w=2。若自行重跑，--variants baseline m1_single。
- M2 Fixed 使用 6,12,24,48,168；M1 候選從 JSON 讀取。所有分支與 alpha 使用同一 optimizer。
- 完成 CPU 合成資料兩 epoch 整合測試與四種 H forward/backward、單分支等價測試，未跑真實資料。模型大小 H=96/192/336/720: 2822/5376/9201/19413。
- 注意原 repo 每 epoch 顯示 test loss，但 early stopping 只用 validation；不要依 test loss 調參。沿用 M1 batch size、scheduler、資料切分等設定。重跑相同設定會追加 CSV，繪圖取同 seed 最後一筆。Electricity 可能記憶體不足，先與組員協調 batch size，避免不公平比較。
