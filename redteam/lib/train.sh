#!/bin/bash
# Training helpers. Reference hyperparameters are copied from scripts/reproduce.sh.
# Every helper skips a run whose metrics.json + full predictions.jsonl exist, so
# a killed job resumes where it stopped.

DEC_ARGS="--task decimal_addition --train-size 6400 --val-size 1000 --test-size 200000 --epochs 500 --batch-size 512 --lr 0.0015 --warmup-fraction 0.05 --min-lr-ratio 0.1 --d-model 384 --n-layers 6 --n-heads 8 --num-key-value-heads 4 --intermediate-size 1536 --add-linear --backbone llama"
SUB_ARGS="--task subtraction --train-size 6400 --val-size 1000 --test-size 200000 --epochs 350 --batch-size 512 --lr 0.0015 --warmup-fraction 0.05 --min-lr-ratio 0.1 --d-model 384 --n-layers 6 --n-heads 8 --num-key-value-heads 4 --intermediate-size 1536 --add-linear --backbone llama"
MUL1_ARGS="--task multiplication --train-size 360000 --val-size 5000 --test-size 100000 --epochs 12 --batch-size 2048 --lr 0.0015 --warmup-fraction 0.05 --min-lr-ratio 0.1 --d-model 384 --n-layers 6 --n-heads 8 --num-key-value-heads 4 --intermediate-size 1536 --add-linear --backbone llama"
MUL2_ARGS="--task multiplication --train-size 360000 --val-size 5000 --test-size 100000 --epochs 8 --batch-size 2048 --lr 0.0004 --warmup-fraction 0.05 --min-lr-ratio 0.25 --d-model 384 --n-layers 6 --n-heads 8 --num-key-value-heads 4 --intermediate-size 1536 --add-linear --backbone llama"
DW_ARGS="--batch-size 512 --lr 0.0015 --d-model 384 --n-layers 6 --n-heads 8"

complete_run() {
  [ -s "$1/metrics.json" ] && [ -s "$1/predictions.jsonl" ] || return 1
  python - "$1" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
m = json.loads((d / "metrics.json").read_text())
with (d / "predictions.jsonl").open() as f:
    n = sum(1 for _ in f)
raise SystemExit(0 if n == int(m["test_size"]) else 1)
PY
}

_train() {
  local script="$1" out="$2"; shift 2
  if complete_run "$out"; then echo "[train] skip complete $out"; return 0; fi
  mkdir -p "$(dirname "$out")"
  echo "[train] $(date -u +%H:%M:%S) start $out"
  local t0=$(date +%s)
  (cd /home/user && python "$script" "$@" --output-dir "$out") > "$out.log" 2>&1 || { echo "[train] FAILED $out"; tail -20 "$out.log"; return 1; }
  echo "[train] $(date -u +%H:%M:%S) done $out in $(( $(date +%s) - t0 ))s"
}
train_fone() { _train method/fone.py "$@"; }
train_digitwise() { _train baseline/digitwise.py "$@"; }

# Two-stage multiplication exactly as the reference: 12 epochs, then 8 more at
# lower LR resumed from stage-1 best.pt.
train_fone_mult() {
  local out="$1" seed="$2"
  train_fone "${out}_stage1" $MUL1_ARGS --seed "$seed" || return 1
  train_fone "$out" $MUL2_ARGS --seed "$seed" --resume-from "${out}_stage1/best.pt"
}

# Copy the last lines of each training log next to the attempt (committed).
keep_log_tails() {
  local runs="$1" dest="$2"
  mkdir -p "$dest"
  for log in "$runs"/*.log; do
    [ -f "$log" ] || continue
    grep -v '"history"' "$log" | grep '"epoch"' | tail -3 > "$dest/$(basename "$log")" || true
    python - "${log%.log}/metrics.json" >> "$dest/$(basename "$log")" 2>/dev/null <<'PY' || true
import json, sys
m = json.load(open(sys.argv[1]))
m.pop("history", None)
print(json.dumps(m))
PY
  done
}
