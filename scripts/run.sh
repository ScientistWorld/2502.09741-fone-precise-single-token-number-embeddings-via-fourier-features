#!/bin/bash
# Larger decimal-addition run after the smoke test verified end-to-end execution.

set -e

cd /home/user

rm -rf checkpoints/digitwise_decimal_addition checkpoints/fone_decimal_addition

python baseline/digitwise.py \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 40 \
  --batch-size 512 \
  --d-model 256 \
  --n-layers 4 \
  --n-heads 8 \
  --output-dir checkpoints/digitwise_decimal_addition

python method/fone.py \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 100 \
  --batch-size 512 \
  --d-model 512 \
  --n-layers 6 \
  --n-heads 8 \
  --output-dir checkpoints/fone_decimal_addition

bash scripts/evaluate.sh
