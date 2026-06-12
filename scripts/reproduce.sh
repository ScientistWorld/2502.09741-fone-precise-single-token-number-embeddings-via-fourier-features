#!/bin/bash
# End-to-end reproduction for the core decimal-addition experiment.

set -e

cd /home/user

rm -rf checkpoints/fone_decimal_addition

bash scripts/method.sh \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 500 \
  --batch-size 512 \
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
  --output-dir checkpoints/fone_decimal_addition
