"""Procedural arithmetic datasets used by the FoNE reproduction.

The paper samples examples of the form ``a+b=`` and scores exact-match
numeric answers. This module is intentionally method-agnostic: it only
creates splits and formats labels.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Iterator, Literal


TaskName = Literal["decimal_addition", "integer_addition", "subtraction", "multiplication"]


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
    "integer_addition": TaskSpec("integer_addition", operand_digits=6, answer_digits=7, decimal_places=0),
    "subtraction": TaskSpec("subtraction", operand_digits=5, answer_digits=5, decimal_places=0),
    "multiplication": TaskSpec("multiplication", operand_digits=3, answer_digits=6, decimal_places=0),
}


def format_number(value: int, decimal_places: int) -> str:
    if decimal_places == 0:
        return str(value)
    sign = "-" if value < 0 else ""
    value = abs(value)
    whole = value // (10 ** decimal_places)
    frac = value % (10 ** decimal_places)
    return f"{sign}{whole}.{frac:0{decimal_places}d}"


def answer_to_digits(answer: str, answer_digits: int, decimal_places: int) -> list[int]:
    compact = answer.replace(".", "").lstrip("-")
    return [int(ch) for ch in compact.zfill(answer_digits)[-answer_digits:]]


def digits_to_answer(digits: Iterable[int], decimal_places: int) -> str:
    chars = "".join(str(int(d)) for d in digits).lstrip("0") or "0"
    if decimal_places == 0:
        return chars
    raw = "".join(str(int(d)) for d in digits)
    if len(raw) <= decimal_places:
        raw = raw.zfill(decimal_places + 1)
    whole = raw[:-decimal_places].lstrip("0") or "0"
    frac = raw[-decimal_places:]
    return f"{whole}.{frac}"


def generate_examples(
    task: str,
    count: int,
    seed: int,
    *,
    start_offset: int = 0,
) -> list[ArithmeticExample]:
    spec = TASKS[task]
    rng = random.Random(seed)
    examples: list[ArithmeticExample] = []
    seen: set[tuple[int, int]] = set()

    # Offset the stream deterministically for validation/test splits without
    # materializing a massive full dataset on the login node.
    for _ in range(start_offset):
        rng.randrange(spec.max_operand + 1)
        rng.randrange(spec.max_operand + 1)

    while len(examples) < count:
        a = rng.randrange(spec.max_operand + 1)
        b = rng.randrange(spec.max_operand + 1)
        if spec.name in {"decimal_addition", "integer_addition", "multiplication"} and a > b:
            a, b = b, a
        if spec.name == "subtraction" and a < b:
            a, b = b, a
        key = (a, b)
        if key in seen:
            continue
        seen.add(key)

        if spec.name in {"decimal_addition", "integer_addition"}:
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
    return {
        "train": generate_examples(task, train_size, seed, start_offset=0),
        "val": generate_examples(task, val_size, seed + 1, start_offset=train_size),
        "test": generate_examples(task, test_size, seed + 2, start_offset=train_size + val_size),
    }
