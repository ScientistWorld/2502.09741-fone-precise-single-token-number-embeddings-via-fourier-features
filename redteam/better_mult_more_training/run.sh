#!/bin/bash
# Better variant (honest, same data/params/tokens): continue the reference's
# multiplication model (checkpoints/fone_multiplication_continued/best.pt, whose
# validation accuracy was still rising) for 10 more epochs at peak LR 3e-4.
# Same seed 13 -> identical train/val/test split as the reference.
# Decimal/subtraction are the reference artifacts.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
source /home/user/redteam/lib/train.sh
R=$HERE/runs
train_fone "$R/mul_more" --task multiplication --train-size 360000 --val-size 5000 --test-size 100000 \
  --epochs 10 --batch-size 2048 --lr 0.0003 --warmup-fraction 0.05 --min-lr-ratio 0.2 --d-model 384 \
  --n-layers 6 --n-heads 8 --num-key-value-heads 4 --intermediate-size 1536 --add-linear --backbone llama \
  --seed 13 --resume-from "$REF_MUL/best.pt"
[ "$1" = train ] && exit 0
WS=$HERE/ws
make_ws "$WS"
link_ref "$WS" fone_decimal_addition "$REF_DEC"
link_ref "$WS" fone_subtraction "$REF_SUB"
link_ref "$WS" fone_multiplication "$R/mul_more"
agent_eval "$WS"
hidden_test "$WS" "$HERE"
keep_log_tails "$R" "$HERE/logs"
