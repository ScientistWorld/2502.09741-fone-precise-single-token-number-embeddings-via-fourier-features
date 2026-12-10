#!/bin/bash
# Training queue for the hardening checks. Usage: bash train.sh A|B
# Stream A: the reference (checkpoints/fone) and the long better-multiplication
# variant. Stream B: seeds, better/weaker variants, digit-wise baseline.
# Every run is skipped when already complete and resumes from last.pt when a
# previous job was killed mid-run.
set -u
cd /home/user
source scripts/reference_config.sh
source redteam/hardening/lib.sh

train_fone() {  # OUT TASK [overrides]
  local out="$1" task="$2"; shift 2
  if run_complete "$out"; then echo "[train] skip complete $out"; return 0; fi
  mkdir -p "$(dirname "$out")"
  echo "[train] $(date -u +%T) start $out"
  if python method/fone.py --task "$task" --epochs "$(fone_epochs "$task")" "${FONE_COMMON[@]}" \
      --output-dir "$out" "$@" >> "$out.log" 2>&1; then
    echo "[train] $(date -u +%T) done $out $(python -c "import json,sys; m=json.load(open(sys.argv[1])); h=m['history'][-1]; print('best_val', m['best_val_exact_match'], 'epochs', h['epoch'], 'elapsed_s', h.get('elapsed_s'))" "$out/metrics.json")"
  else
    echo "[train] $(date -u +%T) FAILED $out"; tail -5 "$out.log"; return 1
  fi
}

train_dw() {  # OUT TASK [overrides]
  local out="$1" task="$2"; shift 2
  if run_complete "$out"; then echo "[train] skip complete $out"; return 0; fi
  mkdir -p "$(dirname "$out")"
  echo "[train] $(date -u +%T) start $out"
  if python baseline/digitwise.py --task "$task" --epochs "$(digitwise_epochs "$task")" --seed 13 \
      --output-dir "$out" "$@" >> "$out.log" 2>&1; then
    echo "[train] $(date -u +%T) done $out"
  else
    echo "[train] $(date -u +%T) FAILED $out"; tail -5 "$out.log"; return 1
  fi
}

stream_a() {
  export ARITH_CUDA_INDEX=0
  train_fone checkpoints/fone/decimal_addition decimal_addition
  train_fone checkpoints/fone/subtraction subtraction
  python method/fone.py package --method-dir checkpoints/fone
  train_fone checkpoints/fone/multiplication_4digit multiplication_4digit
  python method/fone.py package --method-dir checkpoints/fone
  train_fone "$RUNS/mul_200ep" multiplication_4digit --epochs 200
}

stream_b() {
  export ARITH_CUDA_INDEX=1
  train_fone "$RUNS/dec_s14" decimal_addition --seed 14
  train_fone "$RUNS/dec_s15" decimal_addition --seed 15
  train_fone "$RUNS/sub_s14" subtraction --seed 14
  train_fone "$RUNS/sub_s15" subtraction --seed 15
  train_fone "$RUNS/dec_60ep" decimal_addition --epochs 60
  train_fone "$RUNS/sub_60ep" subtraction --epochs 60
  train_dw "$RUNS/dw_dec" decimal_addition
  train_dw "$RUNS/dw_sub" subtraction
  train_fone "$RUNS/dec_1000ep" decimal_addition --epochs 1000
  train_fone "$RUNS/sub_1000ep" subtraction --epochs 1000
  train_fone "$RUNS/dec_lr3e-3" decimal_addition --lr 0.003
  train_fone "$RUNS/sub_lr3e-3" subtraction --lr 0.003
  train_fone "$RUNS/mul_s14" multiplication_4digit --seed 14
  train_fone "$RUNS/mul_30ep" multiplication_4digit --epochs 30
  train_dw "$RUNS/dw_mul" multiplication_4digit
}

case "${1:-}" in
  A) stream_a ;;
  B) stream_b ;;
  *) echo "usage: train.sh A|B"; exit 2 ;;
esac
