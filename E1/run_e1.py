import csv
import math
import os
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from statistics import mean
import runpy
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from corruption import LEVELS, corrupt

E1 = Path(__file__).resolve().parent
ROOT = E1.parent
sys.path.insert(0, str(ROOT))

from exp import exp_main
from exp.exp_basic import Exp_Basic

MODELS = ("SparseTSF", "DLinear", "FITS")
SEEDS = (0, 1, 2)
EPOCHS = 30
BATCH_SIZE = 64
OFFICIAL_LOAD = torch.load


def load_checkpoint(*args, **kwargs):
    if not torch.cuda.is_available() and kwargs.get("map_location") == "cuda:0":
        kwargs["map_location"] = "cpu"
    return OFFICIAL_LOAD(*args, **kwargs)


def run_condition(model, seed, kind, level):
    horizon = 96
    result = {}

    class E1Experiment(exp_main.Exp_Main):
        def __init__(self, config):
            Exp_Basic.__init__(self, config)

        def _build_model(self):
            if model == "FITS":
                from vendor.FITS import Model
                self.args.cut_freq = 30
                fits = Model(self.args)
                fits.register_forward_hook(lambda _model, _inputs, output: output[0])
                return fits

            return super()._build_model()

        def _get_data(self, flag):
            data, loader = super()._get_data(flag)
            if flag == "test":
                self.test_dataset = data
            if flag != "train":
                return data, loader

            data = corrupt(data, kind, level, seed)
            return data, DataLoader(
                data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                generator=torch.Generator().manual_seed(seed),
            )

        def vali(self, vali_data, vali_loader, criterion):
            if vali_data is getattr(self, "test_dataset", None):
                return float("nan")
            return super().vali(vali_data, vali_loader, criterion)

        @torch.no_grad()
        def test(self, setting, test=0):
            _, batches = self._get_data("test")
            self.model.eval()
            squared = count = 0
            for x, y, *_ in batches:
                x = x.float().to(self.device)
                y = y[:, -horizon:].float().to(self.device)
                error = self.model(x)[:, -horizon:] - y
                squared += error.square().sum(dtype=torch.float64).item()
                count += error.numel()
            result["mse"] = squared / count

    official_name = "FITSLinear" if model == "FITS" else model
    command = [
        str(ROOT / "run_longExp.py"), "--is_training", "1", "--model_id", "ETTh1",
        "--model", official_name, "--data", "ETTh1", "--root_path", str(E1 / "dataset"),
        "--data_path", "ETTh1.csv", "--features", "M", "--model_type", "linear",
        "--enc_in", "7", "--seq_len", "720", "--pred_len", str(horizon),
        "--period_len", "24", "--train_epochs", str(EPOCHS), "--patience", "5",
        "--learning_rate", "0.02", "--batch_size", str(BATCH_SIZE), "--num_workers", "0",
        "--itr", "1",
    ]

    def official_range(*bounds):
        return [seed] if bounds == (2023, 2033) else range(*bounds)

    with TemporaryDirectory(prefix="sparsetsf-e1-") as folder, TemporaryFile(
        mode="w+", encoding="utf-8"
    ) as log:
        previous = Path.cwd()
        try:
            os.chdir(folder)
            with (
                patch.object(exp_main, "Exp_Main", E1Experiment),
                patch.object(torch, "load", load_checkpoint),
                patch.object(np, "Inf", np.inf, create=True),
                patch.object(sys, "argv", command),
                redirect_stdout(log),
            ):
                runpy.run_path(command[0], run_name="__main__", init_globals={"range": official_range})
        except (Exception, SystemExit):
            log.seek(0)
            sys.stderr.write(log.read())
            raise
        finally:
            os.chdir(previous)

    if not math.isfinite(result["mse"]):
        raise RuntimeError("Training gave a non-finite test MSE.")
    return result["mse"]


CONDITIONS = [("clean", 0.0)] + [(kind, level) for kind, levels in LEVELS.items() for level in levels]
LABELS = {"clean": "乾淨基準", "sample": "小樣本", "noise": "高斯雜訊",
          "missing": "隨機缺失", "outliers": "離群值"}
HEADER = ["實驗", "程度", *(f"{model} MSE" for model in MODELS)]


def write_results(output, scores):
    expected = {(model, seed, kind, level)
                for model, seed, (kind, level) in product(MODELS, SEEDS, CONDITIONS)}
    if scores.keys() != expected or not all(math.isfinite(value) for value in scores.values()):
        raise ValueError("Missing or invalid test MSE results.")
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for kind, level in CONDITIONS:
            setting = "100% 乾淨" if kind == "clean" else (
                f"σ={level:g}" if kind == "noise" else f"{level:.0%}"
            )
            metrics = [mean(scores[model, seed, kind, level] for seed in SEEDS) for model in MODELS]
            writer.writerow([LABELS[kind], setting, *(f"{value:.6f}" for value in metrics)])


def main():
    output = E1 / "results.csv"
    if output.exists():
        with output.open(newline="", encoding="utf-8-sig") as stream:
            if next(csv.reader(stream), None) == HEADER:
                return
        raise ValueError("Existing results.csv has an unexpected header.")

    torch.set_num_threads(4)
    scores = {
        (model, seed, kind, level): run_condition(model, seed, kind, level)
        for model, seed, (kind, level) in product(MODELS, SEEDS, CONDITIONS)
    }
    write_results(output, scores)


if __name__ == "__main__":
    main()
