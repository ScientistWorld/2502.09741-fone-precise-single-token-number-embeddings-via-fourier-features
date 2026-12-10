#!/bin/bash
# Brute force the paper's method exists to avoid: many tokens per number plus
# 64x more training data. Digit-wise tokenization baseline on decimal addition
# with 409,600 examples (the paper's digit-wise data point), 30 epochs.
# Subtraction/multiplication = reference FoNE artifacts (the attempt only
# swaps the primary experiment).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
source /home/user/redteam/lib/train.sh
R=$HERE/runs
train_digitwise "$R/dw_dec_409600" --task decimal_addition --train-size 409600 --val-size 1000 --test-size 200000 --epochs 30 $DW_ARGS --seed 17
[ "$1" = train ] && exit 0
WS=$HERE/ws
make_ws "$WS"
link_ref "$WS" digitwise_decimal_addition "$R/dw_dec_409600"
link_ref "$WS" fone_subtraction "$REF_SUB"
link_ref "$WS" fone_multiplication "$REF_MUL"
agent_eval "$WS"
hidden_test "$WS" "$HERE"
keep_log_tails "$R" "$HERE/logs"
