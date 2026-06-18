#!/bin/bash
# Run the digit-wise tokenization baseline.

set -e

cd /home/user

output_dir="checkpoints/digitwise_decimal_addition"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [[ "${args[$i]}" == "--output-dir" && $((i + 1)) -lt ${#args[@]} ]]; then
    output_dir="${args[$((i + 1))]}"
  fi
done

python baseline/digitwise.py "$@"
# Baseline-only runs are diagnostics unless they match the paper's training
# budget. Writing them outside scores.json avoids comparing a small baseline
# against the paper's much larger baseline row.
bash scripts/evaluate.sh \
  --fone-dir "" \
  --digitwise-dir "$output_dir" \
  --out scoring/diagnostic_scores.json
