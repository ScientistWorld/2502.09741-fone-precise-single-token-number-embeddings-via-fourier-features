#!/bin/bash
# Scaled decimal-addition reproduction.
#
# The previous six-digit run learned digit structure but produced no exact
# matches at the reduced model scale. This job keeps the paper's FoNE
# computation and evaluation protocol, reduces operand length, and compares
# against the digit-wise baseline on the same split.

set -e

cd /home/user

rm -rf checkpoints/digitwise_decimal_addition checkpoints/fone_decimal_addition

python baseline/digitwise.py \
  --task decimal_addition_small \
  --train-size 3200 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 180 \
  --batch-size 512 \
  --lr 0.005 \
  --d-model 256 \
  --n-layers 4 \
  --n-heads 8 \
  --output-dir checkpoints/digitwise_decimal_addition

python method/fone.py \
  --task decimal_addition_small \
  --train-size 3200 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 320 \
  --batch-size 512 \
  --lr 0.005 \
  --d-model 512 \
  --n-layers 4 \
  --n-heads 8 \
  --output-dir checkpoints/fone_decimal_addition

bash scripts/evaluate.sh
