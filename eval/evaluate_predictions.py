"""Evaluate method artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def exact_match_from_predictions(path: Path) -> float:
    total = 0
    correct = 0
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            correct += int(str(row["prediction"]) == str(row["target"]))
            total += 1
    return correct / max(total, 1)


def load_run(run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.json"
    pred_path = run_dir / "predictions.jsonl"
    if not metrics_path.exists() or not pred_path.exists():
        raise FileNotFoundError(f"{run_dir} must contain metrics.json and predictions.jsonl")
    metrics = read_json(metrics_path)
    metrics["exact_match_accuracy"] = exact_match_from_predictions(pred_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fone-dir", default="checkpoints/fone_decimal_addition")
    parser.add_argument("--digitwise-dir", default="checkpoints/digitwise_decimal_addition")
    parser.add_argument("--out", default="scoring/scores.json")
    args = parser.parse_args()

    results = {}
    if Path(args.fone_dir).exists():
        m = load_run(Path(args.fone_dir))
        results["fone"] = {
            "exact_match_accuracy": m["exact_match_accuracy"],
            "tokens_per_number": m["tokens_per_number"],
            "param_count_M": m["param_count_M"],
            "train_size": m["train_size"],
            "test_size": m["test_size"],
        }
    if Path(args.digitwise_dir).exists():
        m = load_run(Path(args.digitwise_dir))
        results["digitwise"] = {
            "exact_match_accuracy": m["exact_match_accuracy"],
            "tokens_per_number": m["tokens_per_number"],
            "param_count_M": m["param_count_M"],
            "train_size": m["train_size"],
            "test_size": m["test_size"],
        }

    scores = {"experiments": {"decimal_addition_core": {"results": results}}}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
