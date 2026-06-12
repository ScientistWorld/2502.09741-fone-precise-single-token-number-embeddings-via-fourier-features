#!/bin/bash
# Core decimal-addition reproduction.
#
# This retries the paper's 6-digit decimal-addition setting after replacing
# LayerNorm Transformer blocks with RMSNorm pre-norm blocks and scaling the
# model close to the reported 37.55M-parameter FoNE setting.

set -e

cd /home/user

rm -rf checkpoints/digitwise_decimal_addition checkpoints/fone_decimal_addition

python method/fone.py \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 360 \
  --batch-size 512 \
  --lr 0.003 \
  --d-model 768 \
  --n-layers 4 \
  --n-heads 8 \
  --output-dir checkpoints/fone_decimal_addition

bash scripts/evaluate.sh
