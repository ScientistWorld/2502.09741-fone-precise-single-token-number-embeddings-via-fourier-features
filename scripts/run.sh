#!/bin/bash
# Expansion run: retry the Table 1 multiplication task using the same
# single-token number embedding, Fourier digit loss, and scratch Llama-style
# decoder backbone as the validated decimal-addition and subtraction runs.

set -e

cd /home/user

rm -rf checkpoints/fone_multiplication

python method/fone.py \
  --task multiplication \
  --train-size 50000 \
  --val-size 2000 \
  --test-size 5000 \
  --epochs 40 \
  --batch-size 1024 \
  --lr 0.001 \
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
