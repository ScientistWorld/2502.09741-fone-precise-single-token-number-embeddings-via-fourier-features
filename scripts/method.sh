#!/bin/bash
# Train the reference FoNE model for one task into checkpoints/fone/<task>/ and
# (re)package checkpoints/fone/ as a submission (code snapshot + predict.sh).
# Usage: bash scripts/method.sh <task> [extra method/fone.py args, e.g. --seed 14]
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/reference_config.sh
task="${1:?usage: bash scripts/method.sh TASK [fone.py args]}"
shift
# shellcheck disable=SC2046
python method/fone.py --task "$task" --epochs "$(fone_epochs "$task")" "${FONE_COMMON[@]}" \
  $(fone_task_args "$task") --output-dir "checkpoints/fone/$task" "$@"
python method/fone.py package --method-dir checkpoints/fone
