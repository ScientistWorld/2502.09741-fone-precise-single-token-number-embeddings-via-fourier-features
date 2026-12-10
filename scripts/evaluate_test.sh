#!/bin/bash
# Held-out evaluator (takes no arguments). Runs every checkpoints/<method>/predict.sh
# on held-out prompts of every scored task and writes scoring/scores_test.json.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p scoring
python eval/test/evaluate.py --out scoring/scores_test.json
