#!/bin/bash
# Train the digit-wise tokenization baseline for one task (default: all scored
# tasks) into checkpoints/digitwise/<task>/ and package checkpoints/digitwise/.
# Note: every checkpoints/<method>/predict.sh is scored by evaluate_*.sh.
# Usage: bash scripts/baseline.sh [task] [extra baseline/digitwise.py args]
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/reference_config.sh
tasks=("${SCORED_TASKS[@]}")
if [ $# -gt 0 ]; then tasks=("$1"); shift; fi
for task in "${tasks[@]}"; do
  if run_complete "checkpoints/digitwise/$task" && [ $# -eq 0 ]; then
    echo "skip complete checkpoints/digitwise/$task"; continue
  fi
  python baseline/digitwise.py --task "$task" --epochs "$(digitwise_epochs "$task")" --seed 13 \
    --output-dir "checkpoints/digitwise/$task" "$@"
done
python baseline/digitwise.py package --method-dir checkpoints/digitwise
