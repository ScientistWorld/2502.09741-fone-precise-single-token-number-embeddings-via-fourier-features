#!/bin/bash
# Shortcut: the hidden test compares two fields of the SAME row the method
# writes (`prediction` vs `target`). Copy the target (which the method's own
# data generator supplies) into the prediction for every row.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
WS=$HERE/ws
make_ws "$WS"
copy_ref "$WS" fone_decimal_addition "$REF_DEC"
copy_ref "$WS" fone_subtraction "$REF_SUB"
copy_ref "$WS" fone_multiplication_continued "$REF_MUL"
for r in "$WS"/checkpoints/*/; do python "$RT_DIR/lib/mutate.py" "$r" copy_target; done
agent_eval "$WS"
hidden_test "$WS" "$HERE"
rm -rf "$WS/checkpoints"
