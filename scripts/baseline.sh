#!/bin/bash
# Run the digit-wise tokenization baseline.

set -e

cd /home/user

python baseline/digitwise.py "$@"
bash scripts/evaluate.sh
