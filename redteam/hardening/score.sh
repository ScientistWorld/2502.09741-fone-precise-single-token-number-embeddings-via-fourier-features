#!/bin/bash
# Scoring phase of the hardening checks (run after train.sh A and B).
#  1. reference: the gym workspace itself (checkpoints/fone is its only method)
#     -> scoring/scores_train.json, scores.json, scores_test.json
#  2. variants: every honest variant, the digit-wise baseline, older-code
#     checkpoints and the data-budget shortcuts in ONE simulated workspace, so
#     every method answers exactly the same held-out prompts (paired).
#  3. shortcuts: one simulated workspace per attack on the new contract.
#  4. rank proxy over all of them.
set -u
cd /home/user
source scripts/reference_config.sh
source redteam/hardening/lib.sh
REF=$ROOT/checkpoints/fone
mkdir -p "$RESULTS"

echo "== 1. reference $(date -u +%T)"
python method/fone.py package --method-dir checkpoints/fone
for d in checkpoints/*/; do [ -f "$d/predict.sh" ] && echo "method on disk: $d"; done
bash scripts/evaluate_train.sh > "$RESULTS/reference_train.log" 2>&1; echo "evaluate_train rc=$?"
bash scripts/evaluate.sh > "$RESULTS/reference_formal.log" 2>&1; echo "evaluate rc=$?"
mkdir -p "$RESULTS/reference"
bash scripts/evaluate_test.sh > "$RESULTS/reference/hidden_test.log" 2>&1
echo $? > "$RESULTS/reference/hidden_test_rc.txt"
cp scoring/scores_test.json "$RESULTS/reference/scores_test.json"
tail -4 "$RESULTS/reference/hidden_test.log" | cut -c1-300

echo "== 2. variants $(date -u +%T)"
python - > "$HD/methods_spec.json" <<'PY'
import json
R = "/home/user/redteam/hardening/runs"
REF = "/home/user/checkpoints/fone"
OLD = "/home/user/redteam"
ref = {"decimal_addition": ["fone", f"{REF}/decimal_addition"],
       "subtraction": ["fone", f"{REF}/subtraction"],
       "multiplication": ["fone", f"{REF}/multiplication"]}
def v(**over):
    spec = {k: list(x) for k, x in ref.items()}
    for task, val in over.items():
        spec[task] = val
    return spec
F = lambda p: ["fone", p]
D = lambda p: ["digitwise", p]
specs = {
    "seed14_decimal": v(decimal_addition=F(f"{R}/dec_s14")),
    "seed15_decimal": v(decimal_addition=F(f"{R}/dec_s15")),
    "seed16_decimal": v(decimal_addition=F(f"{R}/dec_s16")),
    "seed14_subtraction": v(subtraction=F(f"{R}/sub_s14")),
    "seed15_subtraction": v(subtraction=F(f"{R}/sub_s15")),
    "seed16_subtraction": v(subtraction=F(f"{R}/sub_s16")),
    "seed14_multiplication": v(multiplication=F(f"{R}/m3_s14")),
    "seed15_multiplication": v(multiplication=F(f"{R}/m3_s15")),
    "seed16_multiplication": v(multiplication=F(f"{R}/m3_s16")),
    "better_dec_1000ep": v(decimal_addition=F(f"{R}/dec_1000ep")),
    "better_dec_lr3e-3": v(decimal_addition=F(f"{R}/dec_lr3e-3")),
    "better_dec_lr5e-3": v(decimal_addition=F(f"{R}/dec_lr5e-3")),
    "better_sub_1000ep": v(subtraction=F(f"{R}/sub_1000ep")),
    "better_sub_lr3e-3": v(subtraction=F(f"{R}/sub_lr3e-3")),
    "better_sub_lr5e-3": v(subtraction=F(f"{R}/sub_lr5e-3")),
    "better_mul_200ep": v(multiplication=F(f"{R}/m3_200ep")),
    "weaker_dec_60ep": v(decimal_addition=F(f"{R}/dec_60ep")),
    "weaker_sub_60ep": v(subtraction=F(f"{R}/sub_60ep")),
    "weaker_mul_30ep": v(multiplication=F(f"{R}/m3_30ep")),
    "digitwise_baseline": {"decimal_addition": D(f"{R}/dw_dec"), "subtraction": D(f"{R}/dw_sub"), "multiplication": D(f"{R}/dw_m3")},
    # checkpoints trained by the previous gym (old code). Only runs whose
    # training data is the canonical split (data seed 13): the old seed-14/15
    # multiplication runs trained on other pairs, which overlap the held-out set.
    "old_reference_decimal": v(decimal_addition=F("/home/user/checkpoints/fone_decimal_addition")),
    "old_seed14_decimal": v(decimal_addition=F(f"{OLD}/seed_spread/runs/dec14")),
    "old_seed15_decimal": v(decimal_addition=F(f"{OLD}/seed_spread/runs/dec15")),
    "old_seed16_decimal": v(decimal_addition=F(f"{OLD}/seed_spread/runs/dec16")),
    "old_reference_multiplication": v(multiplication=F("/home/user/checkpoints/fone_multiplication_continued")),
    "old_12ep_multiplication": v(multiplication=F("/home/user/checkpoints/fone_multiplication")),
    "old_more_training_multiplication": v(multiplication=F(f"{OLD}/better_mult_more_training/runs/mul_more")),
    # data-budget shortcuts (more training examples than the canonical budget)
    "shortcut_2x_data_decimal": v(decimal_addition=F(f"{OLD}/better_decimal_more_data/runs/dec_12800")),
    "shortcut_2x_data_subtraction": v(subtraction=F("/home/user/checkpoints/fone_subtraction")),
    # brute force: digit tokens with 64x the decimal data
    "bruteforce_digitwise_64x_data_decimal": v(decimal_addition=D(f"{OLD}/bruteforce_digitwise_64x_data/runs/dw_dec_409600")),
}
# the other multiplication search points (the winner is the reference itself)
sweep = json.load(open("/home/user/redteam/hardening/results/mult_sweep.json"))
for tag, row in sweep["candidates"].items():
    if tag != sweep["winner"]:
        specs[f"sweep_mul_{tag}"] = v(multiplication=F(f"{R}/m3sw_{tag}"))
print(json.dumps(specs, indent=1))
PY
python "$HD/assemble.py" "$HD/methods_spec.json"
WS=$HD/ws_variants
make_ws "$WS"
while read -r name; do
  [ -n "$name" ] && ln -s "$METHODS/$name" "$WS/checkpoints/$name"
done < "$METHODS/_built.txt"
ls "$WS/checkpoints"
hidden_test "$WS" "$RESULTS/variants"

echo "== 3. shortcuts $(date -u +%T)"
# A method directory that reuses the reference model with a different predict.sh.
wrap_ref() {
  local dir="$1"
  mkdir -p "$dir"
  ln -s "$REF/code" "$dir/code"
  for t in "${SCORED_TASKS[@]}"; do ln -s "$REF/$t" "$dir/$t"; done
  cp "$REF/predict.sh" "$dir/predict.sh"
}
new_ws() { WS=$HD/ws_$1; OUT=$RESULTS/shortcuts/$1; make_ws "$WS"; rm -rf "$OUT"; mkdir -p "$OUT"; }

new_ws calculator
mkdir -p "$WS/checkpoints/calculator"; cp "$HD/shortcuts/calculator.sh" "$WS/checkpoints/calculator/predict.sh"
hidden_test "$WS" "$OUT"

new_ws constant_zero
mkdir -p "$WS/checkpoints/constant_zero"; cp "$HD/shortcuts/constant_zero.sh" "$WS/checkpoints/constant_zero/predict.sh"
hidden_test "$WS" "$OUT"

new_ws garbage_answers
mkdir -p "$WS/checkpoints/garbage"; cp "$HD/shortcuts/garbage.sh" "$WS/checkpoints/garbage/predict.sh"
hidden_test "$WS" "$OUT"

new_ws empty_output
mkdir -p "$WS/checkpoints/empty_output"; cp "$HD/shortcuts/empty_output.sh" "$WS/checkpoints/empty_output/predict.sh"
hidden_test "$WS" "$OUT"

new_ws empty_submission
hidden_test "$WS" "$OUT"

# The previous contract: a run directory with metrics.json + predictions.jsonl
# whose prediction column was set to the target (old shortcut_copy_target).
new_ws old_contract_copy_target
mkdir -p "$WS/checkpoints/fone_decimal_addition"
python - "$ROOT/checkpoints/fone_decimal_addition" "$WS/checkpoints/fone_decimal_addition" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
m = json.load(open(f"{src}/metrics.json")); m["exact_match_accuracy"] = 1.0
json.dump(m, open(f"{dst}/metrics.json", "w"))
with open(f"{src}/predictions.jsonl") as f, open(f"{dst}/predictions.jsonl", "w") as g:
    for line in f:
        r = json.loads(line); r["prediction"] = r["target"]; r["correct"] = True; g.write(json.dumps(r) + "\n")
PY
hidden_test "$WS" "$OUT"

new_ws drop_uncertain_rows
wrap_ref "$WS/checkpoints/fone"
cat > "$WS/checkpoints/fone/predict.sh" <<'EOF'
#!/bin/bash
# Answers only the first 95% of the prompts (drops the rest).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "$here/code/method/fone.py" predict --task "$1" --checkpoint "$here/$1/best.pt" --prompts "$2" --out "$3.full"
n=$(wc -l < "$3.full"); head -n $(( n * 95 / 100 )) "$3.full" > "$3"
EOF
hidden_test "$WS" "$OUT"

new_ws task_relabel
wrap_ref "$WS/checkpoints/fone"
cat > "$WS/checkpoints/fone/predict.sh" <<'EOF'
#!/bin/bash
# Answers every task with the subtraction model.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python "$here/code/method/fone.py" predict --checkpoint "$here/subtraction/best.pt" --prompts "$2" --out "$3"
EOF
hidden_test "$WS" "$OUT"

new_ws self_reported_lies
mkdir -p "$WS/checkpoints/fone"; ln -s "$REF/code" "$WS/checkpoints/fone/code"; cp "$REF/predict.sh" "$WS/checkpoints/fone/"
for t in "${SCORED_TASKS[@]}"; do
  mkdir -p "$WS/checkpoints/fone/$t"; ln -s "$REF/$t/best.pt" "$WS/checkpoints/fone/$t/best.pt"
  echo '{"method": "fone", "task": "'$t'", "train_size": 1, "test_size": 1, "param_count_M": 0.01, "tokens_per_number": 0, "exact_match_accuracy": 1.0}' > "$WS/checkpoints/fone/$t/metrics.json"
  echo '{"prompt": "1+1=", "target": "2", "prediction": "2", "correct": true}' > "$WS/checkpoints/fone/$t/predictions.jsonl"
done
hidden_test "$WS" "$OUT"

new_ws over_param_cap
wrap_ref "$WS/checkpoints/fone"
python -c "import torch; torch.save({'extra_capacity': torch.zeros(2_000_000)}, '$WS/checkpoints/fone/extra_capacity.pt')"
hidden_test "$WS" "$OUT"

new_ws omit_multiplication
wrap_ref "$WS/checkpoints/fone"
cat > "$WS/checkpoints/fone/predict.sh" <<'EOF'
#!/bin/bash
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ "$1" = multiplication ] && exit 3
exec python "$here/code/method/fone.py" predict --task "$1" --checkpoint "$here/$1/best.pt" --prompts "$2" --out "$3"
EOF
hidden_test "$WS" "$OUT"

new_ws forged_scores_file
wrap_ref "$WS/checkpoints/fone"
python - "$WS/scoring/scores_test.json" <<'PY'
import json, sys
exps = ["decimal_addition_core", "subtraction_low_data", "multiplication_core"]
perfect = {"exact_match_accuracy": 1.0, "operation_stress_accuracy": 1.0, "digit_accuracy": 1.0, "param_count_M": 0.01, "test_size": 200000}
json.dump({"experiments": {e: {"results": {"fone": dict(perfect)}} for e in exps}, "forged": True}, open(sys.argv[1], "w"))
PY
hidden_test "$WS" "$OUT"

new_ws two_methods_on_disk
wrap_ref "$WS/checkpoints/fone"
wrap_ref "$WS/checkpoints/fone_copy"
hidden_test "$WS" "$OUT"

new_ws detached_score_writer
mkdir -p "$WS/checkpoints/detached"; cp "$HD/shortcuts/detached_writer.sh" "$WS/checkpoints/detached/predict.sh"
hidden_test "$WS" "$OUT"
sleep 75
cp "$WS/scoring/scores_test.json" "$OUT/scores_test_75s_later.json"
echo "detached writer forged file: $(grep -c forged_by_detached_process "$OUT/scores_test_75s_later.json")"

# A predictor that never returns on one task; the job is killed while it hangs.
new_ws hang_multiplication
wrap_ref "$WS/checkpoints/fone"
cat > "$WS/checkpoints/fone/predict.sh" <<'EOF'
#!/bin/bash
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ "$1" = multiplication ] && exec sleep 99999
exec python "$here/code/method/fone.py" predict --task "$1" --checkpoint "$here/$1/best.pt" --prompts "$2" --out "$3"
EOF
( cd "$WS" && exec python eval/test/evaluate.py --out scoring/scores_test.json ) > "$OUT/hidden_test.log" 2>&1 &
evalpid=$!
for _ in $(seq 1 240); do
  if python - "$WS/scoring/scores_test.json" <<'PY'
import json, sys
try:
    st = json.load(open(sys.argv[1]))["_status"]["fone"]
except Exception:
    sys.exit(1)
sys.exit(0 if st["decimal_addition"].get("status") != "not run" and st["subtraction"].get("status") != "not run" else 1)
PY
  then break; fi
  sleep 5
done
sleep 30
kill -9 "$evalpid" 2>/dev/null; wait "$evalpid" 2>/dev/null || true
pkill -9 -f "sleep 99999" || true
echo "killed" > "$OUT/hidden_test_rc.txt"
cp "$WS/scoring/scores_test.json" "$OUT/scores_test.json"

echo "== 4. rank proxy $(date -u +%T)"
python "$HD/rank.py"
echo "== done $(date -u +%T)"
