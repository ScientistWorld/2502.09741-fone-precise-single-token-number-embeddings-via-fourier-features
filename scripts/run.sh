#!/bin/bash
# End-to-end reproduction of the reference: trains FoNE on the canonical split
# of every scored task (scripts/reproduce.sh; finished runs are skipped),
# packages checkpoints/fone/ as a submission, scores it on the public
# development prompts (scoring/scores_train.json, scoring/scores.json) and on
# the held-out prompts (scoring/scores_test.json), then validates.
# The hardening checks (variants, shortcuts, rank proxy) are run by
# redteam/hardening/{smoke,train,score}.sh; see HARDENING.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/reproduce.sh
bash scripts/evaluate_test.sh
python validate.py --compare
