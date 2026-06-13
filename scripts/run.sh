#!/bin/bash
# Self-contained reproduction job. This starts from source code and procedural
# data, writes FoNE artifacts for the scored targets, and evaluates them.

set -e

cd /home/user

bash scripts/reproduce.sh
