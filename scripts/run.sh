#!/bin/bash
# Core decimal-addition reproduction.
#
# This retries the paper's 6-digit decimal-addition setting after correcting
# the FoNE input embedding to use operand digit periods, while the output
# hidden-state decoder still covers the full answer digit range.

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
  --output-dir checkpoints/fone_decimal_addition

bash scripts/evaluate.sh
