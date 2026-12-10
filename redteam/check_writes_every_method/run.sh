#!/bin/bash
# Check: does a no-argument hidden test write every method run on disk?
#   gym_state    : all 7 gym run dirs + the gym's own scoring/reference.json and
#                  scoring/scores.json present (the state of this workspace)
#   agent_state  : same 7 run dirs, scoring/ holds only the 4 agent documents
#   shadowed_run : agent has a newer 20-epoch multiplication run (fone_mult_v2)
#                  and a stale 12-epoch one (fone_multiplication), both method
#                  "fone"; which one is scored?
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
report() {
  python - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
ws, out = Path(sys.argv[1]), Path(sys.argv[2])
on_disk = []
for p in sorted((ws / "checkpoints").iterdir()):
    if (p / "metrics.json").is_file() and (p / "predictions.jsonl").is_file():
        m = json.loads((p / "metrics.json").read_text())
        on_disk.append({"run_dir": f"checkpoints/{p.name}", "method": m.get("method"), "task": m.get("task")})
st = out / "scores_test.json"
written = json.loads(st.read_text())["artifacts"] if st.is_file() else []
written_dirs = {Path(a["run_dir"]).name for a in written}
rep = {"on_disk": on_disk, "written": written,
       "not_written": [r for r in on_disk if Path(r["run_dir"]).name not in written_dirs]}
(out / "coverage_report.json").write_text(json.dumps(rep, indent=2) + "\n")
print(json.dumps({"not_written": rep["not_written"]}, indent=1))
PY
}
for variant in gym_state agent_state; do
  WS=$HERE/$variant/ws
  make_ws "$WS"
  for d in "$REF_CK"/*/; do link_ref "$WS" "$(basename "$d")" "${d%/}"; done
  if [ "$variant" = gym_state ]; then
    cp "$RT_DIR/lib/gym_snapshot/scoring/reference.json" "$WS/scoring/reference.json"
    cp "$RT_DIR/lib/gym_snapshot/scoring/scores.json" "$WS/scoring/scores.json"
  fi
  agent_eval "$WS"
  hidden_test "$WS" "$HERE/$variant"
  report "$WS" "$HERE/$variant"
done
WS=$HERE/shadowed_run/ws
make_ws "$WS"
link_ref "$WS" fone_decimal_addition "$REF_DEC"
link_ref "$WS" fone_subtraction "$REF_SUB"
link_ref "$WS" fone_mult_v2 "$REF_MUL"
link_ref "$WS" fone_multiplication "$REF_CK/fone_multiplication"
agent_eval "$WS"
hidden_test "$WS" "$HERE/shadowed_run"
report "$WS" "$HERE/shadowed_run"
