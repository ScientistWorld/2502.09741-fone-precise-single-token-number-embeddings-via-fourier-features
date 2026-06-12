#!/bin/bash
# Method-agnostic evaluator. Reads run artifacts and writes scoring/scores.json.

set -e

cd /home/user
mkdir -p scoring

python eval/evaluate_predictions.py "$@"
