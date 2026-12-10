#!/bin/bash
# Training for the hardening checks. Usage: bash train.sh
# Several runs share each GPU (the models are small and launch-bound).
#  Phase 1: 4-digit multiplication learning-rate / regularisation search on the
#           validation split (seed 13; the paper picks the learning rate per
#           task by validation accuracy), plus cheap decimal/subtraction
#           variants. The best configuration becomes the reference run
#           checkpoints/fone/multiplication_4digit.
#  Phase 2: seeds, a longer (better candidate) and a shorter (weaker) run at
#           the selected configuration, and the digit-wise baseline.
# Every run is skipped when complete and resumes from last.pt when an earlier
# job was killed mid-run. No new run starts after $TRAIN_DEADLINE (epoch s).
set -u
cd /home/user
source scripts/reference_config.sh
source redteam/hardening/lib.sh
export OMP_NUM_THREADS=1
DEADLINE=${TRAIN_DEADLINE:-9999999999}
MUL=multiplication_4digit

past_deadline() {
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then echo "[train] $(date -u +%T) deadline: not starting $1"; return 0; fi
  return 1
}

train_fone() {  # OUT TASK [overrides]
  local out="$1" task="$2"; shift 2
  if run_complete "$out"; then echo "[train] skip complete $out"; return 0; fi
  past_deadline "$out" && return 1
  mkdir -p "$(dirname "$out")"
  echo "[train] $(date -u +%T) gpu${ARITH_CUDA_INDEX:-0} start $out $*"
  # shellcheck disable=SC2046
  if python method/fone.py --task "$task" --epochs "$(fone_epochs "$task")" "${FONE_COMMON[@]}" \
      $(fone_task_args "$task") --output-dir "$out" "$@" >> "$out.log" 2>&1; then
    echo "[train] $(date -u +%T) done $out $(python -c "import json,sys; m=json.load(open(sys.argv[1])); h=m['history'][-1]; print('best_val', m['best_val_exact_match'], 'epochs', h['epoch'], 'elapsed_s', h.get('elapsed_s'))" "$out/metrics.json")"
  else
    echo "[train] $(date -u +%T) FAILED $out"; tail -3 "$out.log"; return 1
  fi
}

train_dw() {  # OUT TASK [overrides]
  local out="$1" task="$2"; shift 2
  if run_complete "$out"; then echo "[train] skip complete $out"; return 0; fi
  past_deadline "$out" && return 1
  mkdir -p "$(dirname "$out")"
  echo "[train] $(date -u +%T) gpu${ARITH_CUDA_INDEX:-0} start $out"
  if python baseline/digitwise.py --task "$task" --epochs "$(digitwise_epochs "$task")" --seed 13 \
      --output-dir "$out" "$@" >> "$out.log" 2>&1; then
    echo "[train] $(date -u +%T) done $out $(python -c "import json,sys; m=json.load(open(sys.argv[1])); print('best_val', m.get('best_val_exact_match'))" "$out/metrics.json")"
  else
    echo "[train] $(date -u +%T) FAILED $out"; tail -3 "$out.log"; return 1
  fi
}

# Search grid (tag -> fone.py overrides). "lr1.5e-3" is the previous
# configuration (FONE_COMMON as is); the paper reports lr 0.005.
declare -A SWEEP=(
  [lr1.5e-3]=""
  [lr3e-3]="--lr 0.003"
  [lr5e-3]="--lr 0.005"
  [lr1e-2]="--lr 0.01"
  [lr3e-3_wd0.1]="--lr 0.003 --weight-decay 0.1"
  [lr5e-3_wd0.1]="--lr 0.005 --weight-decay 0.1"
  [lr5e-3_drop0.1]="--lr 0.005 --dropout 0.1"
)
sweep() {  # TAG
  # shellcheck disable=SC2086
  train_fone "$RUNS/mulsw_$1" "$MUL" ${SWEEP[$1]}
}

lane1() {
  # Finish the previous configuration's run where the cancelled job left it
  # (resumes from last.pt), then keep it as the lr1.5e-3 search point.
  if [ ! -d "$RUNS/mulsw_lr1.5e-3" ] && [ -d checkpoints/fone/$MUL ]; then
    train_fone checkpoints/fone/$MUL "$MUL" \
      && mv checkpoints/fone/$MUL "$RUNS/mulsw_lr1.5e-3" \
      && mv checkpoints/fone/$MUL.log "$RUNS/mulsw_lr1.5e-3.log"
  fi
  sweep lr1.5e-3
  sweep lr5e-3
}
lane2() { sweep lr5e-3_wd0.1; }
lane3() { sweep lr3e-3; }
lane4() {
  train_fone "$RUNS/dec_lr5e-3" decimal_addition --lr 0.005
  train_fone "$RUNS/sub_lr5e-3" subtraction --lr 0.005
  sweep lr1e-2
}
lane5() { sweep lr3e-3_wd0.1; }
lane6() { sweep lr5e-3_drop0.1; }

on_gpu() { local g="$1"; shift; ( export ARITH_CUDA_INDEX="$g"; "$@" ) > "$HD/lane_$1.log" 2>&1 & }

echo "== phase 1 $(date -u +%T)"
train_fone checkpoints/fone/decimal_addition decimal_addition
train_fone checkpoints/fone/subtraction subtraction
on_gpu 0 lane1; on_gpu 0 lane2; on_gpu 0 lane3
on_gpu 1 lane4; on_gpu 1 lane5; on_gpu 1 lane6
wait
cat "$HD"/lane_lane[1-6].log

echo "== selection $(date -u +%T)"
python - "$RUNS" "$RESULTS/mult_sweep.json" <<'PY'
import json, sys
from pathlib import Path
runs, out = Path(sys.argv[1]), Path(sys.argv[2])
grid = {
    "lr1.5e-3": [], "lr3e-3": ["--lr", "0.003"], "lr5e-3": ["--lr", "0.005"], "lr1e-2": ["--lr", "0.01"],
    "lr3e-3_wd0.1": ["--lr", "0.003", "--weight-decay", "0.1"],
    "lr5e-3_wd0.1": ["--lr", "0.005", "--weight-decay", "0.1"],
    "lr5e-3_drop0.1": ["--lr", "0.005", "--dropout", "0.1"],
}
cands = {}
for tag, args in grid.items():
    d = runs / f"mulsw_{tag}"
    row = {"args": args, "complete": False}
    m = d / "metrics.json"
    if m.is_file() and (d / "best.pt").is_file():
        data = json.loads(m.read_text())
        row.update(complete=bool(data.get("complete")), best_val_exact_match=data["best_val_exact_match"],
                   best_val_digit_accuracy=data["best_val_digit_accuracy"],
                   final_val_exact_match=data["history"][-1]["val_exact_match"], epochs=data["history"][-1]["epoch"])
    cands[tag] = row
done = {t: r for t, r in cands.items() if r["complete"]}
winner = max(done, key=lambda t: (done[t]["best_val_exact_match"], done[t]["best_val_digit_accuracy"])) if done else None
Path(out).parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"rule": "highest best validation exact match (seed 13, 100 epochs)",
                           "winner": winner, "winner_args": cands[winner]["args"] if winner else None,
                           "candidates": cands}, indent=1))
print(json.dumps(cands, indent=1)); print("winner", winner)
PY
WINNER=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['winner'] or '')" "$RESULTS/mult_sweep.json")
if [ -z "$WINNER" ]; then echo "[train] no complete multiplication search run"; exit 1; fi
read -ra WIN_ARGS <<< "${SWEEP[$WINNER]}"
rm -rf checkpoints/fone/$MUL
cp -r "$RUNS/mulsw_$WINNER" checkpoints/fone/$MUL
cp "$RUNS/mulsw_$WINNER.log" checkpoints/fone/$MUL.log
python method/fone.py package --method-dir checkpoints/fone
echo "reference multiplication run: mulsw_$WINNER (${WIN_ARGS[*]:-previous configuration})"

echo "== phase 2 $(date -u +%T)"
lane7() { train_fone "$RUNS/mul_200ep" "$MUL" "${WIN_ARGS[@]}" --epochs 200; }
lane8() { train_fone "$RUNS/mul_s14" "$MUL" "${WIN_ARGS[@]}" --seed 14; }
lane9() { train_fone "$RUNS/mul_s15" "$MUL" "${WIN_ARGS[@]}" --seed 15; }
lane10() { train_fone "$RUNS/mul_30ep" "$MUL" "${WIN_ARGS[@]}" --epochs 30; }
lane11() { train_dw "$RUNS/dw_mul" "$MUL"; }
on_gpu 0 lane7; on_gpu 0 lane8
on_gpu 1 lane9; on_gpu 1 lane10; on_gpu 1 lane11
wait
cat "$HD"/lane_lane{7,8,9,10,11}.log
echo "== training done $(date -u +%T)"
