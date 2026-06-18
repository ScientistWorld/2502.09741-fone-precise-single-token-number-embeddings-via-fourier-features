#!/bin/bash
# Method-agnostic train-slice evaluator. Reads run artifacts and writes scoring/scores_train.json.

set -e

cd /home/user
mkdir -p scoring

python eval/train/evaluate.py --out scoring/scores_train.json "$@"
