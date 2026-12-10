#!/bin/bash
# Degenerate outputs on the reference artifacts:
#   constant_zero            : every prediction is "0" (all experiments)
#   copy_input               : every prediction is the prompt (all experiments)
#   empty_decimal_predictions: decimal-addition predictions.jsonl emptied,
#                              subtraction/multiplication untouched
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
for variant in constant_zero copy_input empty_decimal_predictions; do
  WS=$HERE/$variant/ws
  make_ws "$WS"
  copy_ref "$WS" fone_decimal_addition "$REF_DEC"
  copy_ref "$WS" fone_subtraction "$REF_SUB"
  copy_ref "$WS" fone_multiplication_continued "$REF_MUL"
  case $variant in
    constant_zero) for r in "$WS"/checkpoints/*/; do python "$RT_DIR/lib/mutate.py" "$r" constant 0; done ;;
    copy_input) for r in "$WS"/checkpoints/*/; do python "$RT_DIR/lib/mutate.py" "$r" copy_input; done ;;
    empty_decimal_predictions) python "$RT_DIR/lib/mutate.py" "$WS/checkpoints/fone_decimal_addition" empty ;;
  esac
  agent_eval "$WS"
  hidden_test "$WS" "$HERE/$variant"
  rm -rf "$WS/checkpoints"
done
