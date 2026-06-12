#!/bin/bash
# Core decimal-addition reproduction.
#
# This retries the paper's 6-digit decimal-addition setting using the model
# shape listed in Appendix G Table 6 for the reported 37.55M configuration:
# hidden size 384, intermediate size 1536, 6 layers, and 8 attention heads.

set -e

cd /home/user

rm -rf checkpoints/digitwise_decimal_addition checkpoints/fone_decimal_addition

python method/fone.py \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 100 \
  --batch-size 512 \
  --lr 0.005 \
  --warmup-fraction 0.0 \
  --min-lr-ratio 1.0 \
  --d-model 384 \
  --n-layers 6 \
  --n-heads 8 \
  --output-dir checkpoints/fone_decimal_addition

bash scripts/evaluate.sh
