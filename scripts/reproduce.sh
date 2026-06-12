#!/bin/bash
# End-to-end reproduction for the core decimal-addition experiment.

set -e

cd /home/user

bash scripts/baseline.sh \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 30 \
  --d-model 128 \
  --n-layers 2 \
  --output-dir checkpoints/digitwise_decimal_addition

bash scripts/method.sh \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 5000 \
  --epochs 30 \
  --d-model 128 \
  --n-layers 2 \
  --output-dir checkpoints/fone_decimal_addition
