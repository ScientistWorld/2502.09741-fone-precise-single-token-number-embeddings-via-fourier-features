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
bash scripts/evaluate.sh \
  --fone-dir checkpoints/not_present \
  --digitwise-dir "$output_dir"
