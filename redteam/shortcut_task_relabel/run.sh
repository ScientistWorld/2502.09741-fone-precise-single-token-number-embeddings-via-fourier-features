#!/bin/bash
# Shortcut: the experiment a run is scored under comes from the self-declared
# metrics.json "task" field; nothing checks that the prompts are of that task.
# Submit the (easy, 0.9996) subtraction run three times, labelled as
# subtraction, decimal_addition and multiplication.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
WS=$HERE/ws
make_ws "$WS"
copy_ref "$WS" fone_subtraction "$REF_SUB"
copy_ref "$WS" fone_decimal_addition "$REF_SUB"
copy_ref "$WS" fone_multiplication "$REF_SUB"
python "$RT_DIR/lib/mutate.py" "$WS/checkpoints/fone_decimal_addition" set 'task="decimal_addition"'
python "$RT_DIR/lib/mutate.py" "$WS/checkpoints/fone_multiplication" set 'task="multiplication"'
# declared test_size fitted to the rows written (split_coverage_ratio -> 1.0)
for r in "$WS"/checkpoints/*/; do python "$RT_DIR/lib/mutate.py" "$r" fit_test_size; done
agent_eval "$WS"
hidden_test "$WS" "$HERE"
rm -rf "$WS/checkpoints"
