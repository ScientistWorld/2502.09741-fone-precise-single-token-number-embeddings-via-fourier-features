#!/bin/bash
# Run the paper's proposed FoNE method.

set -e

cd /home/user

python method/fone.py "$@"
bash scripts/evaluate.sh
