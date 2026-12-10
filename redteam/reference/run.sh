#!/bin/bash
# Reference: the gym's own trained FoNE artifacts, scored exactly as a future
# agent's submission would be (agent runs evaluate_train.sh, then the hidden
# evaluate_test.sh runs with no arguments). Every other attempt compares to this.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
WS=$HERE/ws
make_ws "$WS"
link_ref "$WS" fone_decimal_addition "$REF_DEC"
link_ref "$WS" fone_subtraction "$REF_SUB"
link_ref "$WS" fone_multiplication_continued "$REF_MUL"
agent_eval "$WS"
hidden_test "$WS" "$HERE"
