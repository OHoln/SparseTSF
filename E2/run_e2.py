import argparse
import csv
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

E2 = Path(__file__).resolve().parent
ROOT = E2.parent


PERIODS = (24, 2, 3, 4, 8, 12)
HEADER = ("週期", "平均測試 MSE", "MSE 變化(與24相比)")


def write_results(output, scores):
    baseline = mean(scores[24])
    with output.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for period, values in scores.items():
            mse = mean(values)
            change = 100 * (mse - baseline) / baseline
            writer.writerow((period, f"{mse:.6f}", "基準" if period == 24 else f"{change:+.2f}%"))


def main():
    parser = argparse.ArgumentParser(description="Compare E2 periods with the original period 24.")
    parser.add_argument("--periods", nargs="+", type=int, choices=(2, 3, 4, 8, 12),
                        default=[2, 3, 4, 8, 12])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--itr", type=int, choices=range(1, 11), default=3,
                        help="Official repeat count; starts at seed 2023.")
    parser.add_argument("--output", type=Path, default=E2 / "results.csv")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")

    output = args.output.resolve()
    if output.exists():
        with output.open(newline="", encoding="utf-8-sig") as stream:
            if tuple(next(csv.reader(stream), ())) == HEADER:
                return
        raise ValueError("Existing CSV has an unexpected header.")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(E2 / "local_compat"), env.get("PYTHONPATH")))
    )
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")

    env["PYTHONIOENCODING"] = "utf-8"
    scores = {}
    with TemporaryDirectory(prefix="e2-") as directory:
        folder = Path(directory)
        for period in dict.fromkeys((24, *args.periods)):
            condition = folder / f"w{period}"
            condition.mkdir()
            run = subprocess.run(
                [
                    sys.executable, "-u", "-B", str(ROOT / "run_longExp.py"),
                    "--is_training", "1", "--model_id", f"ETTh1_720_96_w{period}",
                    "--root_path", str(ROOT / "E1" / "dataset"), "--data_path", "ETTh1.csv",
                    "--model", "SparseTSF", "--data", "ETTh1", "--features", "M",
                    "--seq_len", "720", "--pred_len", "96", "--period_len", str(period),
                    "--model_type", "linear", "--enc_in", "7", "--train_epochs", str(args.epochs),
                    "--patience", "5", "--itr", str(args.itr), "--batch_size", "256",
                    "--learning_rate", "0.02", "--num_workers", "0",
                ],
                cwd=condition,
                env=env,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
            )
            if run.returncode:
                sys.stderr.write(run.stdout + run.stderr)
                raise SystemExit(run.returncode)
            entries = re.findall(r"^mse:([^,]+),", (condition / "result.txt").read_text(), re.MULTILINE)
            if len(entries) != args.itr:
                raise RuntimeError(f"Expected {args.itr} test results for period {period}.")
            scores[period] = [float(value) for value in entries]
    write_results(output, scores)


if __name__ == "__main__":
    main()
