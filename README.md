# SparseTSF 期末專題：週期設定的自動化與延伸實驗

本 repo 以官方 [SparseTSF](https://github.com/lss-1138/SparseTSF)（ICML 2024）為基礎，做了兩項方法改進（M1、M2）與兩項延伸實驗（E1、E2）。
官方原始程式碼保留在 tag [`official-base`](https://github.com/OHoln/SparseTSF/tree/official-base)（官方 commit `956823c`），官方 README 原文附在本頁最後。

## 專題內容

| 工作項 | 在做什麼 | 主要程式 | 說明文件 | 結果 |
| --- | --- | --- | --- | --- |
| **M1** 自動估計週期 w | 只用訓練集估出週期 w：差分 → rFFT 找候選 → ACF 驗證 → 合併諧波 → 超長週期改取因數 → 多個候選時用驗證集挑選 | `auto_period.py`、`m1_select.py`、`scripts/M1/` | [`docs/M1_README.md`](docs/M1_README.md)、[`docs/M1_report.md`](docs/M1_report.md) | `results.csv`（`exp = M1`）、[`docs/M1_summary.md`](docs/M1_summary.md) |
| **M2** 多週期 Softmax 融合 | 同時用多個週期各自預測，再以可學習的 Softmax 權重加權融合 | `models/SparseTSF_M2.py`、`scripts/M2/` | [`README_M2.md`](README_M2.md)、[`README_GITHUB.md`](README_GITHUB.md) | `results.csv`（`exp = M2`）、`experiment_records/M2/` |
| **E1** 訓練資料穩健性 | 減少或擾動訓練資料（小樣本、雜訊、缺失、離群值），比較 SparseTSF、DLinear、FITS | `E1/run_e1.py` | [`README_E1_E2.md`](README_E1_E2.md) | [`E1/results.csv`](E1/results.csv) |
| **E2** 週期敏感度 | 固定其他設定，只換週期 w，看測試 MSE 的變化 | `E2/run_e2.py` | [`README_E1_E2.md`](README_E1_E2.md) | [`E2/results.csv`](E2/results.csv) |

## 主要結果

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

## 執行

1. 安裝套件：`python -m pip install -r requirements.txt`。
2. 下載資料集（下方官方 README 的 Data Preparation），CSV 直接放在 `dataset/`，例如 `dataset/ETTh1.csv`。資料集、checkpoint 與訓練產物不放進 repo。
3. 依工作項執行，指令都在 repo 根目錄下：
   - M1：`bash scripts/M1/ettm1.sh auto_v2 "96 192 336 720" "2023 2024 2025"`，其他資料集與參數見 [`docs/M1_README.md`](docs/M1_README.md)。
   - M2：`python scripts/M2/run.py --datasets ETTh1 --horizons 96 720`，詳見 [`README_GITHUB.md`](README_GITHUB.md)。
   - E1、E2：`python E1/run_e1.py`、`python E2/run_e2.py --output E2/rerun.csv`，E1 的資料放在 `E1/dataset/`，詳見 [`README_E1_E2.md`](README_E1_E2.md)。
4. 測試：`python tests/test_auto_period.py`、`python tests/test_crop_rule.py`、`python -m unittest discover -s tests -p test_m2.py`。

`run_longExp.py` 只在加上 `--results_csv` 或 `--exp_name` 時，才會把結果追加到 `results.csv`。
M1、M2 的腳本已經帶上這些參數；E1、E2 另外寫入自己的 CSV，不會混進 `results.csv`。

## 分支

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


