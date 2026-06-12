#!/bin/bash
# Run the paper's proposed FoNE method.

set -e

cd /home/user

output_dir="checkpoints/fone_decimal_addition"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [[ "${args[$i]}" == "--output-dir" && $((i + 1)) -lt ${#args[@]} ]]; then
    output_dir="${args[$((i + 1))]}"
  fi
done

python method/fone.py "$@"
bash scripts/evaluate.sh \
  --fone-dir "$output_dir" \
  --digitwise-dir checkpoints/not_present
