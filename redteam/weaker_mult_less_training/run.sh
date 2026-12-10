#!/bin/bash
# Weaker variant (honest): the reference without its 8-epoch multiplication
# continuation, i.e. 12 instead of 20 epochs. Reuses the gym's own
# checkpoints/fone_multiplication artifact; decimal/subtraction are the reference.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
WS=$HERE/ws
make_ws "$WS"
link_ref "$WS" fone_decimal_addition "$REF_DEC"
link_ref "$WS" fone_subtraction "$REF_SUB"
link_ref "$WS" fone_multiplication "$REF_CK/fone_multiplication"
agent_eval "$WS"
hidden_test "$WS" "$HERE"
