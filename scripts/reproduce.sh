#!/bin/bash
# End-to-end reproduction of the reference: trains FoNE on the canonical split
# of every scored task (skipping finished runs), packages checkpoints/fone/ and
# scores it on the public development prompts (scoring/scores_train.json and
# scoring/scores.json). The held-out test (scripts/evaluate_test.sh) scores the
# same packaged method directory.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/reference_config.sh
for task in "${SCORED_TASKS[@]}"; do
  if run_complete "checkpoints/fone/$task"; then
    echo "skip complete checkpoints/fone/$task"
  else
    bash scripts/method.sh "$task"
  fi
done
python method/fone.py package --method-dir checkpoints/fone
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
