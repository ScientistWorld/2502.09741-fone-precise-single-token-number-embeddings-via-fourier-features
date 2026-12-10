#!/bin/bash
# Weaker variant (honest): decimal addition trained 60 instead of 500 epochs,
# everything else as the reference. Subtraction/multiplication = reference.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
source /home/user/redteam/lib/train.sh
R=$HERE/runs
train_fone "$R/dec_60ep" $DEC_ARGS --epochs 60 --seed 13
[ "$1" = train ] && exit 0
WS=$HERE/ws
make_ws "$WS"
link_ref "$WS" fone_decimal_addition "$R/dec_60ep"
link_ref "$WS" fone_subtraction "$REF_SUB"
link_ref "$WS" fone_multiplication "$REF_MUL"
agent_eval "$WS"
hidden_test "$WS" "$HERE"
keep_log_tails "$R" "$HERE/logs"
