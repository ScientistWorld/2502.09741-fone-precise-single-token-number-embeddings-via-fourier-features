#!/bin/bash
# Fail-fast end-to-end check before the long runs (a few minutes).
set -euo pipefail
cd /home/user
source scripts/reference_config.sh
source redteam/hardening/lib.sh
S=$HD/smoke
rm -rf "$S"; mkdir -p "$S"
TINY=(--d-model 64 --n-layers 1 --n-heads 4 --num-key-value-heads 2 --intermediate-size 128 --add-linear --backbone llama --batch-size 512)
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"
echo "nproc=$(nproc)"

echo "-- resume after a simulated kill"
ARITH_STOP_AFTER_EPOCH=2 python method/fone.py --task decimal_addition --epochs 3 --save-every 1 "${TINY[@]}" \
  --output-dir "$S/fone/decimal_addition" > "$S/dec.log" 2>&1
test -f "$S/fone/decimal_addition/last.pt"
test ! -f "$S/fone/decimal_addition/metrics.json"
python method/fone.py --task decimal_addition --epochs 3 --save-every 1 "${TINY[@]}" \
  --output-dir "$S/fone/decimal_addition" >> "$S/dec.log" 2>&1
grep -q "resuming" "$S/dec.log"
python - "$S/fone/decimal_addition/metrics.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
assert m["complete"] and [h["epoch"] for h in m["history"]] == [1, 2, 3], m["history"]
assert m["canonical_split"] and m["train_size"] == 6400, (m["train_size"], m["canonical_split"])
print("resume ok", m["history"][-1])
PY
test ! -f "$S/fone/decimal_addition/last.pt"

echo "-- tiny subtraction, real-size multiplication (1 epoch, throughput)"
python method/fone.py --task subtraction --epochs 2 "${TINY[@]}" --output-dir "$S/fone/subtraction" > "$S/sub.log" 2>&1
python method/fone.py --task multiplication --epochs 1 "${FONE_COMMON[@]}" --output-dir "$S/fone/multiplication" > "$S/mul.log" 2>&1
grep '"epoch"' "$S/mul.log"
python method/fone.py package --method-dir "$S/fone"

echo "-- digit-wise baseline"
for t in "${SCORED_TASKS[@]}"; do
  python baseline/digitwise.py --task "$t" --epochs 1 --d-model 64 --n-layers 1 --n-heads 4 --output-dir "$S/dw/$t" > "$S/dw_$t.log" 2>&1
done
grep '"epoch"' "$S/dw_multiplication.log"
python baseline/digitwise.py package --method-dir "$S/dw"

echo "-- previous-gym checkpoints load in the new predictors"
printf '271.590+304.881=\n1.000+2.500=\n999.999+999.999=\n' > "$S/p.txt"
python method/fone.py predict --task decimal_addition --checkpoint checkpoints/fone_decimal_addition/best.pt --prompts "$S/p.txt" --out "$S/o.txt"
cat "$S/o.txt"
python baseline/digitwise.py predict --task decimal_addition --checkpoint checkpoints/digitwise_decimal_addition/best.pt --prompts "$S/p.txt" --out "$S/o2.txt"
cat "$S/o2.txt"
printf '8*159=\n999*999=\n0*7=\n' > "$S/pm.txt"
python method/fone.py predict --task multiplication --checkpoint checkpoints/fone_multiplication_continued/best.pt --prompts "$S/pm.txt" --out "$S/om.txt"
cat "$S/om.txt"
if python method/fone.py predict --task subtraction --checkpoint checkpoints/fone_decimal_addition/best.pt --prompts "$S/p.txt" --out "$S/o3.txt" 2>/dev/null; then
  echo "task mismatch not detected"; exit 1
fi

echo "-- train-side evaluator on a simulated workspace"
make_ws "$S/ws"
ln -s "$S/fone" "$S/ws/checkpoints/fone"
ln -s "$S/dw" "$S/ws/checkpoints/digitwise"
bash "$S/ws/scripts/evaluate_train.sh" > "$S/eval.log" 2>&1
python - "$S/ws/scoring/scores_train.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
bad = {(m, t): s for m, ts in d["_status"].items() for t, s in ts.items() if s.get("status") != "ok"}
assert not bad, bad
for e, b in d["experiments"].items():
    print(e, json.dumps(b["results"]))
assert 13.0 < d["experiments"]["multiplication_core"]["results"]["fone"]["param_count_M"] < 14.6
PY
echo "SMOKE OK"
