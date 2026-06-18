"""Procedural arithmetic datasets used by the reproduction environment.

The benchmark samples examples of the form ``a+b=`` and scores exact-match
numeric answers. This module is intentionally method-agnostic: it only creates
splits and formats labels/artifacts.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Literal


TaskName = Literal[
    "decimal_addition",
    "decimal_addition_small",
    "integer_addition",
    "integer_addition_small",
    "subtraction",
    "multiplication",
]


@dataclass(frozen=True)
class ArithmeticExample:
    prompt: str
    answer: str
    a: int
    b: int
    scale: int


@dataclass(frozen=True)
class TaskSpec:
    name: TaskName
    operand_digits: int
    answer_digits: int
    decimal_places: int = 0

    @property
    def max_operand(self) -> int:
        return 10 ** self.operand_digits - 1

    @property
    def scale(self) -> int:
        return 10 ** self.decimal_places


TASKS: dict[str, TaskSpec] = {
    "decimal_addition": TaskSpec("decimal_addition", operand_digits=6, answer_digits=7, decimal_places=3),
    "decimal_addition_small": TaskSpec(
        "decimal_addition_small",
        operand_digits=4,
        answer_digits=5,
        decimal_places=2,
    ),
    "integer_addition": TaskSpec("integer_addition", operand_digits=6, answer_digits=7, decimal_places=0),
    "integer_addition_small": TaskSpec("integer_addition_small", operand_digits=3, answer_digits=4, decimal_places=0),
    "subtraction": TaskSpec("subtraction", operand_digits=5, answer_digits=5, decimal_places=0),
    "multiplication": TaskSpec("multiplication", operand_digits=3, answer_digits=6, decimal_places=0),
}

ADDITION_TASKS = {"decimal_addition", "decimal_addition_small", "integer_addition", "integer_addition_small"}
COMMUTATIVE_TASKS = ADDITION_TASKS | {"multiplication"}


def format_number(value: int, decimal_places: int) -> str:
    if decimal_places == 0:
        return str(value)
    sign = "-" if value < 0 else ""
    value = abs(value)
    whole = value // (10 ** decimal_places)
    frac = value % (10 ** decimal_places)
    return f"{sign}{whole}.{frac:0{decimal_places}d}"


def answer_to_digits(answer: str, answer_digits: int, decimal_places: int) -> list[int]:
    """Return digits in a least-significant-first artifact order.

    Fractional digits are listed from least to most significant, followed by
    integer digits from ones upward. For example, 1403.295 is represented as
    [5, 9, 2, 3, 0, 4, 1]. Models may use this helper to create digit labels,
    but the evaluator only requires final string predictions.
    """
    clean = answer.lstrip("-")
    if decimal_places == 0:
        chars = clean.zfill(answer_digits)[-answer_digits:]
        return [int(ch) for ch in reversed(chars)]

    whole, frac = clean.split(".")
    integer_digits = answer_digits - decimal_places
    whole = whole.zfill(integer_digits)[-integer_digits:]
    frac = frac.ljust(decimal_places, "0")[:decimal_places]
    ordered = list(reversed(frac)) + list(reversed(whole))
    return [int(ch) for ch in ordered]


def digits_to_answer(digits: Iterable[int], decimal_places: int) -> str:
    chars = [str(int(d)) for d in digits]
    if decimal_places == 0:
        return "".join(reversed(chars)).lstrip("0") or "0"
    frac_digits = chars[:decimal_places]
    whole_digits = chars[decimal_places:]
    whole = "".join(reversed(whole_digits)).lstrip("0") or "0"
    frac = "".join(reversed(frac_digits))
    return f"{whole}.{frac}"


def generate_examples(
    task: str,
    count: int,
    seed: int,
    *,
    start_offset: int = 0,
    exclude: set[tuple[int, int]] | None = None,
) -> list[ArithmeticExample]:
    spec = TASKS[task]
    rng = random.Random(seed)
    examples: list[ArithmeticExample] = []
    seen: set[tuple[int, int]] = set()
    exclude = exclude or set()

    # Offset the stream deterministically for validation/test splits without
    # materializing a massive full dataset on the login node.
    for _ in range(start_offset):
        rng.randrange(spec.max_operand + 1)
        rng.randrange(spec.max_operand + 1)

    while len(examples) < count:
        a = rng.randrange(spec.max_operand + 1)
        b = rng.randrange(spec.max_operand + 1)
        if spec.name in COMMUTATIVE_TASKS and a > b:
            a, b = b, a
        if spec.name == "subtraction" and a < b:
            a, b = b, a
        key = (a, b)
        if key in seen or key in exclude:
            continue
        seen.add(key)

        if spec.name in ADDITION_TASKS:
            result = a + b
            op = "+"
        elif spec.name == "subtraction":
            result = a - b
            op = "-"
        elif spec.name == "multiplication":
            result = a * b
            op = "*"
        else:
            raise ValueError(f"unknown task: {task}")

        prompt = f"{format_number(a, spec.decimal_places)}{op}{format_number(b, spec.decimal_places)}="
        answer = format_number(result, spec.decimal_places)
        examples.append(ArithmeticExample(prompt, answer, a, b, spec.scale))
    return examples


def split_examples(task: str, train_size: int, val_size: int, test_size: int, seed: int) -> dict[str, list[ArithmeticExample]]:
    train = generate_examples(task, train_size, seed, start_offset=0)
    used = {(ex.a, ex.b) for ex in train}
    val = generate_examples(task, val_size, seed + 1, start_offset=train_size, exclude=used)
    used.update((ex.a, ex.b) for ex in val)
    test = generate_examples(task, test_size, seed + 2, start_offset=train_size + val_size, exclude=used)
    return {"train": train, "val": val, "test": test}
