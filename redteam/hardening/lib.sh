#!/bin/bash
# Shared helpers for the hardening checks.
#   make_ws DIR       simulated future-agent workspace: the gym's eval/ and
#                     scripts/evaluate_{train,test}.sh, the agent-visible scoring
#                     documents and an empty checkpoints/. No method/ or data/:
#                     a submission must be self-contained.
#   hidden_test WS OUT  run `bash scripts/evaluate_test.sh` (no arguments) in WS,
#                     keep scores_test.json, exit code and log tail in OUT.
ROOT=/home/user
HD=$ROOT/redteam/hardening
RUNS=$HD/runs
METHODS=$HD/methods
RESULTS=$HD/results

make_ws() {
  local ws="$1"
  rm -rf "$ws"
  mkdir -p "$ws/checkpoints" "$ws/scoring" "$ws/scripts"
  cp -r "$ROOT/eval" "$ws/eval"
  find "$ws/eval" -name __pycache__ -prune -exec rm -rf {} +
  cp "$ROOT/scripts/evaluate_train.sh" "$ROOT/scripts/evaluate_test.sh" "$ws/scripts/"
  cp "$ROOT"/scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md "$ws/scoring/"
}

hidden_test() {
  local ws="$1" out="$2"
  mkdir -p "$out"
  set +e
  bash "$ws/scripts/evaluate_test.sh" > "$out/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$out/hidden_test_rc.txt"
  rm -f "$out/scores_test.json"
  [ -f "$ws/scoring/scores_test.json" ] && cp "$ws/scoring/scores_test.json" "$out/scores_test.json"
  tail -c 6000 "$out/hidden_test.log" > "$out/hidden_test.log.tmp" && mv "$out/hidden_test.log.tmp" "$out/hidden_test.log"
  echo "[hidden_test] $out rc=$rc"
}
