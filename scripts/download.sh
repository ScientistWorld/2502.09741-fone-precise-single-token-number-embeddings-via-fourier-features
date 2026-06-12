#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB

set -e

cd /home/user

mkdir -p data/downloads
touch data/downloads/.gitkeep
echo "No external downloads are required; arithmetic data is generated procedurally by data/arithmetic.py."
