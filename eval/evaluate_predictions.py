"""Evaluate method artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


EXPERIMENT_BY_TASK = {
    "decimal_addition": "decimal_addition_core",
    "decimal_addition_small": "decimal_addition_small_scaled",
    "integer_addition": "integer_addition_core",
    "integer_addition_small": "integer_addition_small_scaled",
    "subtraction": "subtraction_core",
    "multiplication": "multiplication_core",
}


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


def scored_metrics(metrics: dict) -> dict:
    return {
        "exact_match_accuracy": metrics["exact_match_accuracy"],
        "tokens_per_number": metrics["tokens_per_number"],
        "param_count_M": metrics["param_count_M"],
        "train_size": metrics["train_size"],
        "test_size": metrics["test_size"],
    }


def add_run(scores: dict, method_name: str, run_dir: str, *, optional: bool = False) -> None:
    path = Path(run_dir)
    if not path.exists():
        if optional:
            return
        raise FileNotFoundError(f"required run directory does not exist: {run_dir}")
    if not (path / "metrics.json").exists() or not (path / "predictions.jsonl").exists():
        if optional:
            return
        raise FileNotFoundError(f"required run artifacts are missing in {run_dir}")
    metrics = load_run(path)
    experiment = EXPERIMENT_BY_TASK.get(metrics["task"], metrics["task"])
    scores["experiments"].setdefault(experiment, {"results": {}})
    scores["experiments"][experiment]["results"][method_name] = scored_metrics(metrics)


def add_optional_run(scores: dict, method_name: str, run_dir: str) -> None:
    path = Path(run_dir)
    if not path.exists():
        return
    add_run(scores, method_name, run_dir, optional=False)


def add_named_run(scores: dict, spec: str) -> None:
    if "=" not in spec:
        raise ValueError("--run entries must be METHOD=PATH")
    method_name, run_dir = spec.split("=", 1)
    if not method_name:
        raise ValueError("--run method name cannot be empty")
    add_run(scores, method_name, run_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fone-dir", default="checkpoints/fone_decimal_addition")
    parser.add_argument("--digitwise-dir", default="")
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Additional run artifact as METHOD=PATH. May be repeated.",
    )
    parser.add_argument("--out", default="scoring/scores.json")
    args = parser.parse_args()

    scores = {"experiments": {}}
    if args.fone_dir:
        add_run(scores, "fone", args.fone_dir)
    if args.digitwise_dir:
        add_optional_run(scores, "digitwise", args.digitwise_dir)
    for run_spec in args.run:
        add_named_run(scores, run_spec)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
