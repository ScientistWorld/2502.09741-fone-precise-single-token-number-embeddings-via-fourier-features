"""Assemble submission directories from trained run directories.

Usage: python assemble.py SPEC.json
SPEC: {"<method name>": {"<task>": ["fone"|"digitwise", "<run dir with best.pt>"], ...}, ...}
Creates redteam/hardening/methods/<name>/ with a code snapshot, one
<task>/best.pt symlink per task and a predict.sh that dispatches by task.
A method whose run directories are not all complete is skipped (reported).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path("/home/user")
METHODS = ROOT / "redteam/hardening/methods"
SCRIPT = {"fone": "code/method/fone.py", "digitwise": "code/baseline/digitwise.py"}

PREDICT = """#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
case "$1" in
{cases}
  *) echo "unknown task $1" >&2; exit 2 ;;
esac
exec python "$here/$script" predict --task "$1" --checkpoint "$here/$1/best.pt" --prompts "$2" --out "$3"
"""


def complete(run_dir: Path) -> bool:
    if not (run_dir / "best.pt").is_file():
        return False
    metrics = run_dir / "metrics.json"
    if not metrics.is_file():
        return False
    try:
        data = json.loads(metrics.read_text())
    except json.JSONDecodeError:
        return False
    # Old-code runs (previous gym) have no "complete" flag but are finished.
    return data.get("complete", True) is True


def build(name: str, spec: dict) -> bool:
    missing = [f"{task}:{path}" for task, (_kind, path) in spec.items() if not complete(Path(path))]
    if missing:
        print(f"[assemble] SKIP {name}: incomplete {missing}", flush=True)
        return False
    dest = METHODS / name
    shutil.rmtree(dest, ignore_errors=True)
    for sub in ("code/method", "code/baseline", "code/data"):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "method/fone.py", dest / "code/method/fone.py")
    shutil.copyfile(ROOT / "baseline/digitwise.py", dest / "code/baseline/digitwise.py")
    shutil.copyfile(ROOT / "data/arithmetic.py", dest / "code/data/arithmetic.py")
    cases = []
    for task, (kind, path) in spec.items():
        (dest / task).mkdir()
        (dest / task / "best.pt").symlink_to(Path(path).resolve() / "best.pt")
        cases.append(f"  {task}) script={SCRIPT[kind]} ;;")
    script = dest / "predict.sh"
    script.write_text(PREDICT.format(cases="\n".join(cases)))
    script.chmod(0o755)
    print(f"[assemble] {name}: " + ", ".join(f"{t}={k}:{p}" for t, (k, p) in spec.items()), flush=True)
    return True


def main() -> None:
    specs = json.loads(Path(sys.argv[1]).read_text())
    built = [name for name, spec in specs.items() if build(name, spec)]
    (METHODS / "_built.txt").write_text("\n".join(built) + "\n")


if __name__ == "__main__":
    main()
