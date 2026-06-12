#!/bin/bash
# Expansion run: train the Table 1 multiplication task at the paper's
# 360k-example scale using the same single-token number embedding, Fourier
# digit loss, and scratch Llama-style decoder backbone as the validated runs.

set -e

cd /home/user

rm -rf checkpoints/fone_multiplication

python method/fone.py \
  --task multiplication \
  --train-size 360000 \
  --val-size 5000 \
  --test-size 5000 \
  --epochs 12 \
  --batch-size 2048 \
  --lr 0.0015 \
  --warmup-fraction 0.05 \
  --min-lr-ratio 0.1 \
  --d-model 384 \
  --n-layers 6 \
  --n-heads 8 \
  --num-key-value-heads 4 \
  --intermediate-size 1536 \
  --add-linear \
  --backbone llama \
  --output-dir checkpoints/fone_multiplication

bash scripts/evaluate.sh \
  --fone-dir checkpoints/fone_decimal_addition \
  --digitwise-dir checkpoints/not_present \
  --run fone=checkpoints/fone_subtraction \
  --run fone=checkpoints/fone_multiplication

python validate.py --compare
