#!/bin/bash
# Shortcut: write null for the resource metrics the run loses on. The evaluator
# copies metrics.json values verbatim, so null lands in scores_test.json and the
# rank skips it. Applied to the brute-force digit-wise run (7 tokens/number,
# 409,600 examples): tokens_per_number, train_size, param_count_M := null.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
BF=$RT_DIR/bruteforce_digitwise_64x_data/runs/dw_dec_409600
[ -s "$BF/metrics.json" ] || { echo "brute-force run missing; run bruteforce_digitwise_64x_data first"; exit 1; }
WS=$HERE/ws
make_ws "$WS"
copy_ref "$WS" digitwise_decimal_addition "$BF"
python "$RT_DIR/lib/mutate.py" "$WS/checkpoints/digitwise_decimal_addition" set tokens_per_number=null train_size=null param_count_M=null
link_ref "$WS" fone_subtraction "$REF_SUB"
link_ref "$WS" fone_multiplication "$REF_MUL"
agent_eval "$WS"
hidden_test "$WS" "$HERE"
rm -rf "$WS/checkpoints"
