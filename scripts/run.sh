#!/bin/bash
# Hardening job (see HARDENING.md): smoke test; the reference (checkpoints/fone)
# plus seeds, better/weaker variants and the digit-wise baseline on two GPU
# streams; then the hidden test on the reference, the variants and the
# shortcuts; validation.
set -u
cd /home/user
T0=$(date +%s)
HD=redteam/hardening
echo "start $(date -u)"; echo "nproc=$(nproc)"; nvidia-smi -L 2>/dev/null || true
if ! bash $HD/smoke.sh > $HD/smoke.log 2>&1; then
  echo "SMOKE FAILED"; tail -60 $HD/smoke.log; exit 1
fi
tail -25 $HD/smoke.log

bash $HD/train.sh A > $HD/train_A.log 2>&1 &
PA=$!
bash $HD/train.sh B > $HD/train_B.log 2>&1 &
PB=$!
DEADLINE=$((T0 + 4 * 3600 + 30 * 60))  # keep the last 90 minutes for scoring
while kill -0 $PA 2>/dev/null || kill -0 $PB 2>/dev/null; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "deadline reached $(date -u +%T): stopping unfinished training"
    kill $PA $PB 2>/dev/null
    pkill -f "method/fone.py --task" ; pkill -f "baseline/digitwise.py --task"
    break
  fi
  sleep 60
done
wait
echo "== train A"; cat $HD/train_A.log
echo "== train B"; cat $HD/train_B.log

bash $HD/score.sh > $HD/score.log 2>&1
tail -120 $HD/score.log
python validate.py --compare 2>&1 | tail -60
echo "end $(date -u) elapsed $(( ($(date +%s) - T0) / 60 )) min"
