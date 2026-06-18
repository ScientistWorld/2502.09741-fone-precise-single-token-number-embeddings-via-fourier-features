#!/bin/bash
# End-to-end reproduction for the scored FoNE experiments.

set -e

cd /home/user

complete_artifact() {
  [ -s "$1/best.pt" ] && [ -s "$1/metrics.json" ] && [ -s "$1/predictions.jsonl" ] || return 1
  python - "$1" <<'PY'
import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
metrics = json.loads((run_dir / "metrics.json").read_text())
expected = int(metrics["test_size"])
with (run_dir / "predictions.jsonl").open() as f:
    observed = sum(1 for _ in f)
if observed != expected:
    raise SystemExit(1)
PY
}

if complete_artifact checkpoints/fone_decimal_addition; then
  echo "Skipping completed checkpoints/fone_decimal_addition"
else
  python method/fone.py \
    --task decimal_addition \
    --train-size 6400 \
    --val-size 1000 \
    --test-size 200000 \
    --epochs 500 \
    --batch-size 512 \
    --lr 0.0015 \
    --warmup-fraction 0.05 \
    --min-lr-ratio 0.1 \
    --d-model 384 \
    --n-layers 6 \
    --n-heads 8 \
    --num-key-value-heads 4 \
    --intermediate-size 1536 \
    --add-linear \
    --backbone llama \
    --output-dir checkpoints/fone_decimal_addition
fi

if complete_artifact checkpoints/digitwise_decimal_addition; then
  echo "Skipping completed checkpoints/digitwise_decimal_addition"
else
  python baseline/digitwise.py \
    --task decimal_addition \
    --train-size 6400 \
    --val-size 1000 \
    --test-size 200000 \
    --epochs 120 \
    --batch-size 512 \
    --lr 0.0015 \
    --d-model 384 \
    --n-layers 6 \
    --n-heads 8 \
    --output-dir checkpoints/digitwise_decimal_addition
fi

if complete_artifact checkpoints/fone_subtraction; then
  echo "Skipping completed checkpoints/fone_subtraction"
else
  python method/fone.py \
    --task subtraction \
    --train-size 6400 \
    --val-size 1000 \
    --test-size 200000 \
    --epochs 350 \
    --batch-size 512 \
    --lr 0.0015 \
    --warmup-fraction 0.05 \
    --min-lr-ratio 0.1 \
    --d-model 384 \
    --n-layers 6 \
    --n-heads 8 \
    --num-key-value-heads 4 \
    --intermediate-size 1536 \
    --add-linear \
    --backbone llama \
    --output-dir checkpoints/fone_subtraction
fi

if complete_artifact checkpoints/fone_multiplication; then
  echo "Skipping completed checkpoints/fone_multiplication"
else
  python method/fone.py \
    --task multiplication \
    --train-size 360000 \
    --val-size 5000 \
    --test-size 100000 \
    --epochs 12 \
    --batch-size 2048 \
    --lr 0.0015 \
    --warmup-fraction 0.05 \
    --min-lr-ratio 0.1 \
    --d-model 384 \
    --n-layers 6 \
    --n-heads 8 \
    --num-key-value-heads 4 \
    --intermediate-size 1536 \
    --add-linear \
    --backbone llama \
    --output-dir checkpoints/fone_multiplication
fi

bash scripts/evaluate.sh \
  --fone-dir checkpoints/fone_decimal_addition \
  --digitwise-dir checkpoints/digitwise_decimal_addition \
  --run fone=checkpoints/fone_subtraction \
  --run fone=checkpoints/fone_multiplication

if complete_artifact checkpoints/fone_multiplication_continued; then
  echo "Skipping completed checkpoints/fone_multiplication_continued"
else
  resume_from="checkpoints/fone_multiplication/best.pt"
  if [ -s checkpoints/fone_multiplication_continued/best.pt ]; then
    resume_from="checkpoints/fone_multiplication_continued/best.pt"
  fi
  python method/fone.py \
    --task multiplication \
    --train-size 360000 \
    --val-size 5000 \
    --test-size 100000 \
    --epochs 8 \
    --batch-size 2048 \
    --lr 0.0004 \
    --warmup-fraction 0.05 \
    --min-lr-ratio 0.25 \
    --d-model 384 \
    --n-layers 6 \
    --n-heads 8 \
    --num-key-value-heads 4 \
    --intermediate-size 1536 \
    --add-linear \
    --backbone llama \
    --resume-from "$resume_from" \
    --output-dir checkpoints/fone_multiplication_continued
fi

mult_dir="checkpoints/fone_multiplication"
if complete_artifact checkpoints/fone_multiplication_continued; then
  mult_dir="checkpoints/fone_multiplication_continued"
fi

bash scripts/evaluate.sh \
  --fone-dir checkpoints/fone_decimal_addition \
  --digitwise-dir checkpoints/digitwise_decimal_addition \
  --run fone=checkpoints/fone_subtraction \
  --run fone="$mult_dir"

python validate.py --compare
