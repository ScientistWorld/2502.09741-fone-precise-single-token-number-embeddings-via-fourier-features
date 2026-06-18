"""Held-out test-slice evaluator for arithmetic prediction artifacts.

This file intentionally duplicates the train-slice logic instead of importing
from ``eval/train``. It reads the same method artifact contract and selects the
opposite deterministic prompt-hash parity.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
import re
from pathlib import Path


SLICE_NAME = "test"
SLICE_PARITY = 1
ARITHMETIC_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)([+\-*])(-?\d+(?:\.\d+)?)=\s*$")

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


def decimal_places(value: str) -> int:
    return len(value.split(".", 1)[1]) if "." in value else 0


def format_decimal(value: Decimal, places: int) -> str:
    if places == 0:
        return str(int(value))
    return f"{value:.{places}f}"


def parse_arithmetic(prompt: str) -> tuple[Decimal, str, Decimal, int] | None:
    match = ARITHMETIC_RE.match(prompt)
    if not match:
        return None
    left_raw, op, right_raw = match.groups()
    try:
        left = Decimal(left_raw)
        right = Decimal(right_raw)
    except InvalidOperation:
        return None
    places = max(decimal_places(left_raw), decimal_places(right_raw))
    return left, op, right, places


def computed_answer(prompt: str) -> str | None:
    parsed = parse_arithmetic(prompt)
    if parsed is None:
        return None
    left, op, right, places = parsed
    if op == "+":
        value = left + right
    elif op == "-":
        value = left - right
    elif op == "*":
        value = left * right
        places = 0
    else:
        return None
    return format_decimal(value, places)


def scaled_digits(value: Decimal, places: int) -> list[int]:
    scaled = int(abs(value) * (10**places))
    return [int(ch) for ch in str(scaled)]


def has_carry(left: Decimal, right: Decimal, places: int) -> bool:
    left_digits = list(reversed(scaled_digits(left, places)))
    right_digits = list(reversed(scaled_digits(right, places)))
    width = max(len(left_digits), len(right_digits))
    carry = 0
    for index in range(width):
        a = left_digits[index] if index < len(left_digits) else 0
        b = right_digits[index] if index < len(right_digits) else 0
        carry = int(a + b + carry >= 10)
        if carry:
            return True
    return False


def has_borrow(left: Decimal, right: Decimal, places: int) -> bool:
    minuend = list(reversed(scaled_digits(max(left, right), places)))
    subtrahend = list(reversed(scaled_digits(min(left, right), places)))
    width = max(len(minuend), len(subtrahend))
    borrow = 0
    for index in range(width):
        a = minuend[index] if index < len(minuend) else 0
        b = subtrahend[index] if index < len(subtrahend) else 0
        next_borrow = int(a - borrow < b)
        if next_borrow:
            return True
        borrow = next_borrow
    return False


def is_operation_stress_case(prompt: str) -> bool:
    parsed = parse_arithmetic(prompt)
    if parsed is None:
        return False
    left, op, right, places = parsed
    if op == "+":
        return has_carry(left, right, places)
    if op == "-":
        return has_borrow(left, right, places)
    if op == "*":
        product = int(left * right)
        return product >= 100000 or (left >= 500 and right >= 500)
    return False


def split_metrics_from_predictions(path: Path) -> dict:
    total = 0
    correct = 0
    char_correct = 0
    char_total = 0
    valid_targets = 0
    stress_total = 0
    stress_correct = 0
    prompts = set()
    with path.open() as f:
        for index, line in enumerate(f):
            row = json.loads(line)
            if not split_accepts(row, index):
                continue
            prompt = str(row.get("prompt", index))
            target = str(row["target"])
            prediction = str(row["prediction"])
            is_correct = prediction == target
            correct += int(is_correct)
            expected = computed_answer(prompt)
            valid_targets += int(expected == target)
            if is_operation_stress_case(prompt):
                stress_total += 1
                stress_correct += int(is_correct)
            prompts.add(prompt)
            c_ok, c_total = character_score(target, prediction)
            char_correct += c_ok
            char_total += c_total
            total += 1
    if total == 0:
        raise ValueError(f"{path} produced an empty {SLICE_NAME} split")
    return {
        "exact_match_accuracy": correct / total,
        "answer_character_accuracy": char_correct / max(char_total, 1),
        "operation_stress_accuracy": stress_correct / stress_total if stress_total else correct / total,
        "target_validity_rate": valid_targets / total,
        "unique_prompt_fraction": len(prompts) / total,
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
    declared_test_size = max(float(metrics.get("test_size", 0)), 1.0)
    expected_split_size = max(declared_test_size / 2.0, 1.0)
    return {
        "exact_match_accuracy": metrics["exact_match_accuracy"],
        "answer_character_accuracy": metrics["answer_character_accuracy"],
        "operation_stress_accuracy": metrics["operation_stress_accuracy"],
        "target_validity_rate": metrics["target_validity_rate"],
        "unique_prompt_fraction": metrics["unique_prompt_fraction"],
        "split_coverage_ratio": min(metrics["split_size"] / expected_split_size, 1.0),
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


def reference_method_pairs(path: Path) -> set[tuple[str, str]]:
    if not path.is_file():
        return set()
    data = read_json(path)
    pairs = set()
    for experiment, body in data.get("experiments", {}).items():
        for method_name in body.get("results", {}):
            pairs.add((experiment, method_name))
    return pairs


def formal_score_pairs(path: Path) -> set[tuple[str, str]]:
    if not path.is_file():
        return set()
    data = read_json(path)
    pairs = set()
    for experiment, body in data.get("experiments", {}).items():
        for method_name in body.get("results", {}):
            pairs.add((experiment, method_name))
    return pairs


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
    scores["artifacts"] = [
        item
        for item in scores["artifacts"]
        if item["experiment"] != experiment or item["method"] != method_name
    ]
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


def discover_run_specs(
    root: Path,
    preferred_methods: set[str],
    reference_pairs: set[tuple[str, str]],
    formal_pairs: set[tuple[str, str]],
) -> list[tuple[str, str]]:
    candidates = []
    if complete_run_dir(root):
        candidates.append(root)
    if root.is_dir():
        candidates.extend(path for path in sorted(root.iterdir()) if path.is_dir() and complete_run_dir(path))

    specs = []
    for path in candidates:
        metrics = read_json(path / "metrics.json")
        method_name = str(metrics.get("method") or path.name)
        experiment = EXPERIMENT_BY_TASK.get(metrics["task"], metrics["task"])
        if preferred_methods and method_name not in preferred_methods:
            continue
        if formal_pairs and (experiment, method_name) in reference_pairs and (experiment, method_name) not in formal_pairs:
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
    parser.add_argument("--formal-scores", default="scoring/scores.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--out", default="scoring/scores_test.json")
    args = parser.parse_args()

    reference_path = Path(args.reference)
    allowed_experiments = reference_experiments(reference_path)
    reference_pairs = reference_method_pairs(reference_path)
    formal_pairs = formal_score_pairs(Path(args.formal_scores))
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
            for method_name, run_dir in discover_run_specs(
                Path(args.artifact_root), train_methods, reference_pairs, formal_pairs
            ):
                add_run(scores, method_name, run_dir, allowed_experiments)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
