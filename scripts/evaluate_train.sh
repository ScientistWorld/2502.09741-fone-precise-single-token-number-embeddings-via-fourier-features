#!/bin/bash
# Development evaluator. Runs every checkpoints/<method>/predict.sh on the public
# development prompts of every scored task and writes scoring/scores_train.json.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p scoring
python eval/train/evaluate.py --out scoring/scores_train.json
