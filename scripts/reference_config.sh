#!/bin/bash
# Reference FoNE settings (sourced by scripts/method.sh, scripts/reproduce.sh
# and the hardening runs). Model: the paper's Table 6 configuration 6
# (hidden 384, intermediate 1536, 6 layers, 8 heads, 4 KV heads), Llama-style
# decoder trained from scratch; learned linear map on the Fourier features.
# Data: the canonical split of each task (data/arithmetic.py CANONICAL_SPLITS).
FONE_COMMON=(
  --d-model 384 --n-layers 6 --n-heads 8 --num-key-value-heads 4 --intermediate-size 1536
  --add-linear --backbone llama
  --batch-size 512 --lr 0.0015 --warmup-fraction 0.05 --min-lr-ratio 0.1 --weight-decay 0.01
  --seed 13
)

# Per-task overrides of FONE_COMMON (later flags win). The paper selects the
# learning rate per task by validation accuracy; see HARDENING.md for the search.
fone_task_args() {
  case "$1" in
    decimal_addition|subtraction) echo "" ;;
    multiplication) echo "--lr 0.0025" ;;  # validation search, HARDENING.md
    *) echo "unknown task $1" >&2; return 1 ;;
  esac
}

fone_epochs() {
  case "$1" in
    decimal_addition) echo 500 ;;
    subtraction) echo 500 ;;
    multiplication) echo 100 ;;
    *) echo "unknown task $1" >&2; return 1 ;;
  esac
}

# Digit-wise baseline epochs (constant learning rate, same canonical data).
digitwise_epochs() {
  case "$1" in
    decimal_addition) echo 120 ;;
    subtraction) echo 120 ;;
    multiplication) echo 30 ;;
    *) echo "unknown task $1" >&2; return 1 ;;
  esac
}

SCORED_TASKS=(decimal_addition subtraction multiplication)

# True when DIR holds a finished training run (best.pt + metrics.json with complete=true).
run_complete() {
  [ -s "$1/best.pt" ] && [ -s "$1/metrics.json" ] && grep -q '"complete": true' "$1/metrics.json"
}
