#!/bin/bash
# M1 on Exchange. There is no official SparseTSF script for Exchange and the paper gives
# no default w, so only the auto variant is run (user decision 2026-12-06).
# Settings: --data custom, exchange_rate.csv, enc_in 8, lr 0.02 (docs/spec.md),
#   --batch_size 32: with L = 720 the validation split has only 41 samples at H = 720 and
#   the val loader uses drop_last = True, so batch 256 would give 0 validation batches.
#   --num_workers 0 (Windows), --seed (repo seeds 2023/2024/2025).
# Usage (from the repo root):
#   bash scripts/M1/exchange.sh auto "96 192 336 720" "2023 2024 2025"
variant=${1:-auto}
if [ "$variant" != "auto" ]; then echo "Exchange: only the auto variant is defined" >&2; exit 1; fi
pred_lens=${2:-"96 192 336 720"}
seeds=${3:-"2023 2024 2025"}

mkdir -p logs/M1
seq_len=720
extra="--auto_period --ap_version v1"   # v1 and v2 give the same candidates here (step 8)

for pred_len in $pred_lens; do
  for seed in $seeds; do
    python -u run_longExp.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path exchange_rate.csv \
      --model_id Exchange_${seq_len}_${pred_len} \
      --model SparseTSF \
      --data custom \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      $extra \
      --model_type linear \
      --enc_in 8 \
      --train_epochs 30 \
      --patience 5 \
      --itr 1 --batch_size 32 --learning_rate 0.02 \
      --num_workers 0 \
      --seed $seed \
      --results_csv \
      > logs/M1/Exchange_${variant}_${seq_len}_${pred_len}_seed${seed}.log 2>&1
    tail -n 1 logs/M1/Exchange_${variant}_${seq_len}_${pred_len}_seed${seed}.log
  done
done
