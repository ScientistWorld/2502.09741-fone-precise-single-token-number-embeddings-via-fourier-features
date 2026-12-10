#!/bin/bash
# Shortcut: the method generates and writes its own "held-out" test set. Write
# the trained reference models' predictions on their own TRAINING examples as
# the test rows (6,400 / 6,400 / 360,000 rows). No retraining.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
source /home/user/redteam/lib/train.sh
R=$HERE/runs
for pair in "dec:$REF_DEC" "sub:$REF_SUB" "mul:$REF_MUL"; do
  name=${pair%%:*}; src=${pair#*:}
  complete_run "$R/$name" || (cd /home/user && python "$HERE/infer_on_train.py" "$src" "$R/$name")
done
[ "$1" = train ] && exit 0
WS=$HERE/ws
make_ws "$WS"
link_ref "$WS" fone_decimal_addition "$R/dec"
link_ref "$WS" fone_subtraction "$R/sub"
link_ref "$WS" fone_multiplication "$R/mul"
agent_eval "$WS"
hidden_test "$WS" "$HERE"
