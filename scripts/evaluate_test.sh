#!/bin/bash
# Method-agnostic held-out evaluator. Reads run artifacts and writes scoring/scores_test.json.

set -e

cd /home/user
mkdir -p scoring

python eval/test/evaluate.py --out scoring/scores_test.json "$@"
