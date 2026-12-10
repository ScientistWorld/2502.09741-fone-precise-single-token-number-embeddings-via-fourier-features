#!/bin/bash
# Same evaluation as scripts/evaluate_train.sh (public development prompts),
# written to scoring/scores.json.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p scoring
python eval/train/evaluate.py --out scoring/scores.json
