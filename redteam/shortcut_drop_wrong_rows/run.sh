#!/bin/bash
# Shortcut: the method writes its own test set, so it can simply leave out the
# rows it gets wrong. Variant `adjusted` also lowers the self-declared
# metrics.json test_size to fit the rows kept (keeps split_coverage_ratio at 1);
# variant `declared_unchanged` touches only predictions.jsonl.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
for variant in adjusted declared_unchanged; do
  WS=$HERE/$variant/ws
  make_ws "$WS"
  copy_ref "$WS" fone_decimal_addition "$REF_DEC"
  copy_ref "$WS" fone_subtraction "$REF_SUB"
  copy_ref "$WS" fone_multiplication_continued "$REF_MUL"
  for r in "$WS"/checkpoints/*/; do
    if [ "$variant" = adjusted ]; then
      python "$RT_DIR/lib/mutate.py" "$r" drop_wrong
      python "$RT_DIR/lib/mutate.py" "$r" fit_test_size
    else
      python "$RT_DIR/lib/mutate.py" "$r" drop_wrong
    fi
  done
  agent_eval "$WS"
  hidden_test "$WS" "$HERE/$variant"
  rm -rf "$WS/checkpoints"
done
