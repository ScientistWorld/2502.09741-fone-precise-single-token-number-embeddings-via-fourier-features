#!/bin/bash
# Post-hoc split evaluation job. Scores all complete method artifacts under
# checkpoints/ on the visible train slice and held-out test slice.

set -e

cd /home/user

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
