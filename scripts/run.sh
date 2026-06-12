#!/bin/bash
# Core decimal-addition reproduction with FoNE's single-token number embedding,
# Fourier digit loss, and decoder-only causal attention.

set -e

cd /home/user

rm -rf checkpoints/digitwise_decimal_addition checkpoints/fone_decimal_addition

python method/fone.py \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 500 \
  --batch-size 512 \
  --lr 0.0015 \
  --warmup-fraction 0.05 \
  --min-lr-ratio 0.1 \
  --d-model 768 \
  --n-layers 4 \
  --n-heads 8 \
  --add-linear \
  --output-dir checkpoints/fone_decimal_addition

bash scripts/evaluate.sh
