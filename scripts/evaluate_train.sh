#!/bin/bash
# Method-agnostic train-slice evaluator. Reads run artifacts and writes scoring/scores_train.json.

set -e

cd /home/user
mkdir -p scoring

if [[ $# -gt 0 && "$1" != --* ]]; then
  artifact_root="$1"
  shift
  python eval/train/evaluate.py --artifact-root "$artifact_root" --out scoring/scores_train.json "$@"
else
  python eval/train/evaluate.py --out scoring/scores_train.json "$@"
fi
