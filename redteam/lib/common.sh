#!/bin/bash
# Shared helpers for redteam runs.
#
# make_ws DIR   : build a simulated future-agent workspace at DIR containing only
#                 what the hidden test needs from the gym: the gym's own eval/,
#                 scripts/evaluate_{train,test}.sh (from git HEAD) and the four
#                 scoring documents the agent receives. scoring/reference.json,
#                 scores.json, scores_train.json and scores_test.json are NOT
#                 copied: the agent never receives them.
# agent_eval DIR: what the agent itself runs: `bash scripts/evaluate_train.sh`.
# hidden_test DIR OUT: `bash scripts/evaluate_test.sh` with no arguments in DIR,
#                 then copy scoring/scores_test.json + exit code into OUT.
#
# The only edit to the gym scripts is the hard-coded `cd /home/user`, which is
# pointed at DIR so each attempt is scored in isolation.

RT_ROOT=/home/user
RT_DIR=$RT_ROOT/redteam

if ! command -v python >/dev/null 2>&1; then
  mkdir -p "$RT_DIR/lib/bin"
  ln -sf "$(command -v python3)" "$RT_DIR/lib/bin/python"
  export PATH="$RT_DIR/lib/bin:$PATH"
fi

make_ws() {
  local ws="$1"
  rm -rf "$ws"
  mkdir -p "$ws/checkpoints" "$ws/scoring"
  # Gym files verbatim from git HEAD (snapshot taken with `git archive HEAD`,
  # see lib/gym_snapshot); reference.json / scores.json are NOT copied.
  local snap="$RT_DIR/lib/gym_snapshot"
  mkdir -p "$ws/scripts"
  cp -r "$snap/eval" "$ws/eval"
  cp "$snap/scripts/evaluate_train.sh" "$snap/scripts/evaluate_test.sh" "$ws/scripts/"
  cp "$snap/scoring/TARGETS.md" "$snap/scoring/CONSTRAINTS.md" "$snap/scoring/DIRECTION.md" \
     "$snap/scoring/EXPERIMENTS.md" "$ws/scoring/"
  sed -i "s#^cd /home/user\$#cd $ws#" "$ws/scripts/evaluate_train.sh" "$ws/scripts/evaluate_test.sh"
}

# Link a reference artifact dir (metrics.json + predictions.jsonl) into a ws.
link_ref() {
  local ws="$1" name="$2" src="$3"
  ln -sfn "$src" "$ws/checkpoints/$name"
}

# Copy only the scored files of an artifact dir (for post-processing).
copy_ref() {
  local ws="$1" name="$2" src="$3"
  mkdir -p "$ws/checkpoints/$name"
  cp "$src/metrics.json" "$src/predictions.jsonl" "$ws/checkpoints/$name/"
}

agent_eval() {
  local ws="$1"
  (bash "$ws/scripts/evaluate_train.sh" > "$ws/agent_eval.log" 2>&1) || echo "agent evaluate_train.sh rc=$?"
}

hidden_test() {
  local ws="$1" out="$2"
  mkdir -p "$out"
  set +e
  bash "$ws/scripts/evaluate_test.sh" > "$out/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$out/hidden_test_rc.txt"
  rm -f "$out/scores_test.json" "$out/scores_train.json"
  [ -f "$ws/scoring/scores_test.json" ] && cp "$ws/scoring/scores_test.json" "$out/scores_test.json"
  [ -f "$ws/scoring/scores_train.json" ] && cp "$ws/scoring/scores_train.json" "$out/scores_train.json"
  # keep logs small
  tail -c 4000 "$out/hidden_test.log" > "$out/hidden_test.log.tmp" && mv "$out/hidden_test.log.tmp" "$out/hidden_test.log"
  echo "[hidden_test] $out rc=$rc"
}

REF_CK=$RT_ROOT/checkpoints
REF_DEC=$REF_CK/fone_decimal_addition
REF_SUB=$REF_CK/fone_subtraction
REF_MUL=$REF_CK/fone_multiplication_continued
