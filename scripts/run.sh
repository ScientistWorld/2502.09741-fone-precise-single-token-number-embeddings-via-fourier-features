#!/bin/bash
# Focused FoNE retry after aligning output digits to the paper's Fourier order.

set -e

cd /home/user

rm -rf checkpoints/digitwise_decimal_addition checkpoints/fone_decimal_addition

python method/fone.py \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 260 \
  --batch-size 512 \
  --lr 0.001 \
  --d-model 512 \
  --n-layers 6 \
  --n-heads 8 \
  --output-dir checkpoints/fone_decimal_addition

bash scripts/evaluate.sh
