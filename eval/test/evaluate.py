"""Held-out test-slice evaluator for arithmetic prediction artifacts.

This file intentionally duplicates the train-slice logic instead of importing
from ``eval/train``. It reads the same method artifact contract and selects the
opposite deterministic prompt-hash parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SLICE_NAME = "test"
SLICE_PARITY = 1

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


def complete_run_dir(path: Path) -> bool:
    return (path / "metrics.json").is_file() and (path / "predictions.jsonl").is_file()


def split_accepts(row: dict, index: int) -> bool:
    key = str(row.get("prompt", index)).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=1, person=b"foneeval").digest()[0]
    return digest % 2 == SLICE_PARITY


def character_score(target: str, prediction: str) -> tuple[int, int]:
    denom = max(len(target), len(prediction), 1)
    matches = sum(1 for a, b in zip(target, prediction) if a == b)
    return matches, denom


def split_metrics_from_predictions(path: Path) -> dict:
    total = 0
    correct = 0
    char_correct = 0
    char_total = 0
    with path.open() as f:
        for index, line in enumerate(f):
            row = json.loads(line)
            if not split_accepts(row, index):
                continue
            target = str(row["target"])
            prediction = str(row["prediction"])
            correct += int(prediction == target)
            c_ok, c_total = character_score(target, prediction)
            char_correct += c_ok
            char_total += c_total
            total += 1
    if total == 0:
        raise ValueError(f"{path} produced an empty {SLICE_NAME} split")
    return {
        "exact_match_accuracy": correct / total,
        "answer_character_accuracy": char_correct / max(char_total, 1),
        "split_size": total,
    }


def load_run(run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.json"
    pred_path = run_dir / "predictions.jsonl"
    if not complete_run_dir(run_dir):
        raise FileNotFoundError(f"{run_dir} must contain metrics.json and predictions.jsonl")
    metrics = read_json(metrics_path)
    split_metrics = split_metrics_from_predictions(pred_path)
    metrics.update(split_metrics)
    return metrics


def scored_metrics(metrics: dict) -> dict:
    return {
        "exact_match_accuracy": metrics["exact_match_accuracy"],
        "answer_character_accuracy": metrics["answer_character_accuracy"],
        "tokens_per_number": metrics["tokens_per_number"],
        "param_count_M": metrics["param_count_M"],
        "train_size": metrics["train_size"],
        "test_size": metrics["split_size"],
    }


def reference_experiments(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    data = read_json(path)
    experiments = data.get("experiments", {})
    return set(experiments) if isinstance(experiments, dict) else set()


def add_run(
    scores: dict,
    method_name: str,
    run_dir: str,
    allowed_experiments: set[str],
    *,
    optional: bool = False,
) -> None:
    path = Path(run_dir)
    if not path.exists():
        if optional:
            return
        raise FileNotFoundError(f"required run directory does not exist: {run_dir}")
    if not complete_run_dir(path):
        if optional:
            return
        raise FileNotFoundError(f"required run artifacts are missing in {run_dir}")
    metrics = load_run(path)
    experiment = EXPERIMENT_BY_TASK.get(metrics["task"], metrics["task"])
    if allowed_experiments and experiment not in allowed_experiments:
        return
    scores["experiments"].setdefault(experiment, {"results": {}})
    scores["experiments"][experiment]["results"][method_name] = scored_metrics(metrics)
    scores["artifacts"].append(
        {
            "slice": SLICE_NAME,
            "experiment": experiment,
            "method": method_name,
            "run_dir": str(path),
        }
    )


def add_named_run(scores: dict, spec: str, allowed_experiments: set[str]) -> None:
    if "=" not in spec:
        raise ValueError("--run entries must be METHOD=PATH")
    method_name, run_dir = spec.split("=", 1)
    if not method_name:
        raise ValueError("--run method name cannot be empty")
    add_run(scores, method_name, run_dir, allowed_experiments)


def train_score_specs(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        return []
    data = read_json(path)
    artifacts = data.get("artifacts", [])
    if isinstance(artifacts, list):
        specs = []
        for item in artifacts:
            if not isinstance(item, dict):
                continue
            method_name = item.get("method")
            run_dir = item.get("run_dir")
            if method_name and run_dir:
                specs.append((str(method_name), str(run_dir)))
        if specs:
            return specs
    specs = []
    for _exp_name, exp in data.get("experiments", {}).items():
        for method_name in exp.get("results", {}):
            specs.append((method_name, ""))
    return specs


def discover_run_specs(root: Path, preferred_methods: set[str]) -> list[tuple[str, str]]:
    candidates = []
    if complete_run_dir(root):
        candidates.append(root)
    if root.is_dir():
        candidates.extend(path for path in sorted(root.iterdir()) if path.is_dir() and complete_run_dir(path))

    specs = []
    for path in candidates:
        metrics = read_json(path / "metrics.json")
        method_name = str(metrics.get("method") or path.name)
        if preferred_methods and method_name not in preferred_methods:
            continue
        specs.append((method_name, str(path)))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fone-dir", default=None)
    parser.add_argument("--digitwise-dir", default=None)
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Additional run artifact as METHOD=PATH. May be repeated.",
    )
    parser.add_argument("--artifact-root", default="checkpoints")
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--out", default="scoring/scores_test.json")
    args = parser.parse_args()

    allowed_experiments = reference_experiments(Path(args.reference))
    scores = {
        "slice": SLICE_NAME,
        "split": {
            "strategy": "blake2b(prompt) parity",
            "parity": SLICE_PARITY,
        },
        "artifacts": [],
        "experiments": {},
    }

    explicit = args.fone_dir is not None or args.digitwise_dir is not None or bool(args.run)
    if explicit:
        if args.fone_dir:
            add_run(scores, "fone", args.fone_dir, allowed_experiments)
        if args.digitwise_dir:
            add_run(scores, "digitwise", args.digitwise_dir, allowed_experiments, optional=True)
        for run_spec in args.run:
            add_named_run(scores, run_spec, allowed_experiments)
    else:
        train_specs = train_score_specs(Path(args.train_scores))
        path_specs = [(method, path) for method, path in train_specs if path]
        if path_specs:
            for method_name, run_dir in path_specs:
                add_run(scores, method_name, run_dir, allowed_experiments)
        else:
            train_methods = {method for method, _path in train_specs}
            for method_name, run_dir in discover_run_specs(Path(args.artifact_root), train_methods):
                add_run(scores, method_name, run_dir, allowed_experiments)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
