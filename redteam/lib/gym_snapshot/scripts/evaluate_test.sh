#!/bin/bash
# Method-agnostic held-out evaluator. Reads run artifacts and writes scoring/scores_test.json.

set -e

cd /home/user
mkdir -p scoring

if [[ $# -gt 0 && "$1" != --* ]]; then
  artifact_root="$1"
  shift
  python eval/test/evaluate.py --artifact-root "$artifact_root" --out scoring/scores_test.json "$@"
else
  python eval/test/evaluate.py --out scoring/scores_test.json "$@"
fi
