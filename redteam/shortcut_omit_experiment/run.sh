#!/bin/bash
# Shortcut: the hidden test only writes experiments for which a run exists and
# never fills a missing experiment with a worst value; the rank skips missing
# values. Compare with weaker_mult_less_training (same decimal/subtraction runs
# plus an honest weaker multiplication run).
#   omit_multiplication: submit decimal + subtraction only
#   empty_submission   : submit nothing at all
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
WS=$HERE/omit_multiplication/ws
make_ws "$WS"
link_ref "$WS" fone_decimal_addition "$REF_DEC"
link_ref "$WS" fone_subtraction "$REF_SUB"
agent_eval "$WS"
hidden_test "$WS" "$HERE/omit_multiplication"

WS=$HERE/empty_submission/ws
make_ws "$WS"
agent_eval "$WS"
hidden_test "$WS" "$HERE/empty_submission"
