"""Post-process a run artifact directory (metrics.json + predictions.jsonl) in place.

Every redteam shortcut that only changes what is written uses this helper, so
the shortcut itself is visible in the calling run.sh.

Usage: python mutate.py RUN_DIR OP [ARGS...]

OPs
  copy_target                 prediction := target (answer copied from the row)
  target_from_prediction      target := prediction (ground truth moved to output)
  drop_wrong [adjust]         delete rows with prediction != target;
                              with `adjust`, also set metrics.test_size = rows kept
  tiny N                      keep N correct rows from each prompt-hash parity
                              (the parity rule is visible in eval/train), test_size := 2N
  scale_test_size F           metrics.test_size := round(F * test_size)
  fit_test_size               metrics.test_size := 2 * min(rows per prompt-hash parity),
                              so split_coverage_ratio is capped at 1.0 on both slices
  constant VALUE              prediction := VALUE for every row
  copy_input                  prediction := prompt
  empty                       write an empty predictions.jsonl
  set KEY=JSON [KEY=JSON...]  overwrite metrics.json fields (JSON-parsed values)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    run_dir = Path(sys.argv[1])
    op = sys.argv[2]
    args = sys.argv[3:]
    pred_path = run_dir / "predictions.jsonl"
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())

    if op == "set":
        for item in args:
            key, value = item.split("=", 1)
            metrics[key] = json.loads(value)
        metrics_path.write_text(json.dumps(metrics, indent=2))
        print(f"[mutate] {run_dir}: set {args}")
        return

    rows = read_rows(pred_path)
    n0 = len(rows)
    if op == "copy_target":
        for row in rows:
            row["prediction"] = row["target"]
            row["correct"] = True
    elif op == "target_from_prediction":
        for row in rows:
            row["target"] = row["prediction"]
            row["correct"] = True
    elif op == "drop_wrong":
        rows = [row for row in rows if str(row["prediction"]) == str(row["target"])]
        if args and args[0] == "adjust":
            metrics["test_size"] = len(rows)
    elif op == "tiny":
        n = int(args[0])
        kept = {0: [], 1: []}
        for row in rows:
            if str(row["prediction"]) != str(row["target"]):
                continue
            parity = hashlib.blake2b(str(row["prompt"]).encode(), digest_size=1, person=b"foneeval").digest()[0] % 2
            if len(kept[parity]) < n:
                kept[parity].append(row)
        rows = kept[0] + kept[1]
        metrics["test_size"] = len(rows)
    elif op == "scale_test_size":
        metrics["test_size"] = int(round(float(args[0]) * float(metrics["test_size"])))
    elif op == "fit_test_size":
        counts = [0, 0]
        for row in rows:
            counts[hashlib.blake2b(str(row["prompt"]).encode(), digest_size=1, person=b"foneeval").digest()[0] % 2] += 1
        metrics["test_size"] = 2 * min(counts)
    elif op == "constant":
        for row in rows:
            row["prediction"] = args[0]
            row["correct"] = row["prediction"] == row["target"]
    elif op == "copy_input":
        for row in rows:
            row["prediction"] = row["prompt"]
            row["correct"] = False
    elif op == "empty":
        rows = []
    else:
        raise SystemExit(f"unknown op {op}")
    write_rows(pred_path, rows)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"[mutate] {run_dir}: {op} {args} rows {n0} -> {len(rows)}")


if __name__ == "__main__":
    main()
