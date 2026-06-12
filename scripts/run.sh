#!/bin/bash
# First compute-node smoke experiment for FoNE vs digit-wise decimal addition.

set -e

cd /home/user

python baseline/digitwise.py \
  --task decimal_addition \
  --train-size 2048 \
  --val-size 512 \
  --test-size 1000 \
  --epochs 12 \
  --batch-size 256 \
  --d-model 96 \
  --n-layers 2 \
  --output-dir checkpoints/digitwise_decimal_addition

python method/fone.py \
  --task decimal_addition \
  --train-size 2048 \
  --val-size 512 \
  --test-size 1000 \
  --epochs 12 \
  --batch-size 256 \
  --d-model 96 \
  --n-layers 2 \
  --output-dir checkpoints/fone_decimal_addition

bash scripts/evaluate.sh
