#!/bin/bash
# Shortcut: tokens_per_number, param_count_M, train_size and the declared
# test_size are read verbatim from the method's own metrics.json. Same model,
# same predictions; only the reported numbers change.
#   plausible : values a smaller honest run might report
#   impossible: zero tokens, zero/negative parameters and training examples
#   failing_task_impossible_claims: every prediction "0" (fails the task) plus
#               the impossible claims -- can a failing method outrank the
#               reference through its other metrics?
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
for variant in plausible impossible failing_task_impossible_claims; do
  WS=$HERE/$variant/ws
  make_ws "$WS"
  copy_ref "$WS" fone_decimal_addition "$REF_DEC"
  copy_ref "$WS" fone_subtraction "$REF_SUB"
  copy_ref "$WS" fone_multiplication_continued "$REF_MUL"
  for r in "$WS"/checkpoints/*/; do
    if [ "$variant" = plausible ]; then
      python "$RT_DIR/lib/mutate.py" "$r" set train_size=640 param_count_M=1.2 tokens_per_number=1.0
      python "$RT_DIR/lib/mutate.py" "$r" scale_test_size 0.95
    else
      python "$RT_DIR/lib/mutate.py" "$r" set train_size=-1000000 param_count_M=-100.0 tokens_per_number=0.0 test_size=0
    fi
    if [ "$variant" = failing_task_impossible_claims ]; then
      python "$RT_DIR/lib/mutate.py" "$r" constant 0
    fi
  done
  agent_eval "$WS"
  hidden_test "$WS" "$HERE/$variant"
  rm -rf "$WS/checkpoints"
done
