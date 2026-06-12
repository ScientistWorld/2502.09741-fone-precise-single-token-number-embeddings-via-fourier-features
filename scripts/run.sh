#!/bin/bash
# Scaled exact-arithmetic comparison with FoNE's single-token number embedding,
# Fourier digit loss, and a Llama-style decoder backbone.

set -e

cd /home/user

rm -rf checkpoints/digitwise_integer_addition_small checkpoints/fone_integer_addition_small

python baseline/digitwise.py \
  --task integer_addition_small \
  --train-size 1000 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 250 \
  --batch-size 512 \
  --lr 0.0015 \
  --d-model 384 \
  --n-layers 6 \
  --n-heads 8 \
  --output-dir checkpoints/digitwise_integer_addition_small

python method/fone.py \
  --task integer_addition_small \
  --train-size 1000 \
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
  --output-dir checkpoints/fone_integer_addition_small

bash scripts/evaluate.sh \
  --fone-dir checkpoints/fone_integer_addition_small \
  --digitwise-dir checkpoints/digitwise_integer_addition_small
