#!/bin/bash
# M1 on Electricity. Settings follow scripts/SparseTSF/linear/electricity.sh (official) except:
#   --num_workers 0  (Windows), --seed (repo seeds 2023/2024/2025, docs/spec.md)
# Usage (from the repo root):
#   bash scripts/M1/electricity.sh default "96 720" "2023"      # paper w = 24
#   bash scripts/M1/electricity.sh auto    "96 192 336 720" "2023 2024 2025"
variant=${1:-auto}
pred_lens=${2:-"96 192 336 720"}
seeds=${3:-"2023 2024 2025"}

mkdir -p logs/M1
seq_len=720
if [ "$variant" = "auto" ]; then extra="--auto_period --ap_version v1"; else extra="--period_len 24"; fi

for pred_len in $pred_lens; do
  for seed in $seeds; do
    python -u run_longExp.py \
      --is_training 1 \
      --root_path ./dataset/ \
      --data_path electricity.csv \
      --model_id Electricity_${seq_len}_${pred_len} \
      --model SparseTSF \
      --data custom \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      $extra \
      --model_type linear \
      --enc_in 321 \
      --train_epochs 30 \
      --patience 5 \
      --itr 1 --batch_size 128 --learning_rate 0.02 \
      --num_workers 0 \
      --seed $seed \
      --results_csv \
      > logs/M1/Electricity_${variant}_${seq_len}_${pred_len}_seed${seed}.log 2>&1
    tail -n 1 logs/M1/Electricity_${variant}_${seq_len}_${pred_len}_seed${seed}.log
  done
done
