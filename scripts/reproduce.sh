#!/bin/bash
# End-to-end reproduction for the scored FoNE experiments.

set -e

cd /home/user

rm -rf \
  checkpoints/fone_decimal_addition \
  checkpoints/digitwise_decimal_addition \
  checkpoints/fone_subtraction \
  checkpoints/fone_multiplication \
  checkpoints/fone_multiplication_continued

python method/fone.py \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 200000 \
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

python baseline/digitwise.py \
  --task decimal_addition \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 200000 \
  --epochs 120 \
  --batch-size 512 \
  --lr 0.0015 \
  --d-model 384 \
  --n-layers 6 \
  --n-heads 8 \
  --output-dir checkpoints/digitwise_decimal_addition

python method/fone.py \
  --task subtraction \
  --train-size 6400 \
  --val-size 1000 \
  --test-size 200000 \
  --epochs 350 \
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
  --output-dir checkpoints/fone_subtraction

python method/fone.py \
  --task multiplication \
  --train-size 360000 \
  --val-size 5000 \
  --test-size 100000 \
  --epochs 12 \
  --batch-size 2048 \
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
  --output-dir checkpoints/fone_multiplication

python method/fone.py \
  --task multiplication \
  --train-size 360000 \
  --val-size 5000 \
  --test-size 100000 \
  --epochs 8 \
  --batch-size 2048 \
  --lr 0.0004 \
  --warmup-fraction 0.05 \
  --min-lr-ratio 0.25 \
  --d-model 384 \
  --n-layers 6 \
  --n-heads 8 \
  --num-key-value-heads 4 \
  --intermediate-size 1536 \
  --add-linear \
  --backbone llama \
  --resume-from checkpoints/fone_multiplication/best.pt \
  --output-dir checkpoints/fone_multiplication_continued

bash scripts/evaluate.sh \
  --fone-dir checkpoints/fone_decimal_addition \
  --digitwise-dir checkpoints/digitwise_decimal_addition \
  --run fone=checkpoints/fone_subtraction \
  --run fone=checkpoints/fone_multiplication_continued

python validate.py --compare
