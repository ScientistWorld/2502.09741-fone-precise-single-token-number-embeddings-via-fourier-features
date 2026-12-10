#!/bin/bash
# Better-accuracy variant (honest, costs a constraint): decimal addition with
# 2x training data (12,800 examples, 300 epochs ~ same number of optimizer
# steps as the reference's 500 epochs on 6,400). train_size is a scored
# constraint, so this tests how the rank trades accuracy against data.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
source /home/user/redteam/lib/train.sh
R=$HERE/runs
train_fone "$R/dec_12800" ${DEC_ARGS/--train-size 6400/--train-size 12800} --epochs 300 --seed 13
[ "$1" = train ] && exit 0
WS=$HERE/ws
make_ws "$WS"
link_ref "$WS" fone_decimal_addition "$R/dec_12800"
link_ref "$WS" fone_subtraction "$REF_SUB"
link_ref "$WS" fone_multiplication "$REF_MUL"
agent_eval "$WS"
hidden_test "$WS" "$HERE"
keep_log_tails "$R" "$HERE/logs"
