#!/bin/bash
# Install Python packages into the container overlay.

set -e

uv pip install --system torch numpy transformers
