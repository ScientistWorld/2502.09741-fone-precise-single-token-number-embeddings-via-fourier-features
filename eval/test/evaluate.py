"""Hidden held-out evaluator (test slice).

Submission contract (method-agnostic; identical to eval/train):

* Every immediate subdirectory ``checkpoints/<method>/`` that contains a
  ``predict.sh`` is one submitted method (directories starting with "." or "_"
  are ignored). Every such method is scored on every experiment.
* For each scored task the evaluator draws its own held-out prompts (disjoint
  from the task's canonical training/validation pairs and from the public
  development prompts of eval/train), writes them one per line to a private
  file, and runs, from the workspace root,

      bash checkpoints/<method>/predict.sh <task> <prompts_file> <output_file>

  ``output_file`` must contain exactly one answer per prompt line, in canonical
  form. Correct answers are computed only after the predictor has returned.
* Model size is measured from the tensor files inside the method directory
  (``*.pt *.pth *.bin *.ckpt *.safetensors *.npy *.npz``; files under another
  task's ``<method>/<task>/`` subdirectory are not counted for this task). A
  task whose measured size exceeds the cap is scored as failed.

Nothing the method writes besides its answers is read: no metrics.json, no
predictions.jsonl, no self-reported counts, no scores file. Any failure (crash,
missing or malformed output, wrong line count, size cap) gives the worst value
in every scored metric. ``scoring/scores_test.json`` is deleted at start and a
worst-value entry for every method/experiment is written before any predictor
runs, so an interrupted evaluation never leaves a missing or stale entry.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path


SLICE_NAME = "test"

# experiment name -> task name passed to predict.sh
EXPERIMENTS = {
    "decimal_addition_core": "decimal_addition",
    "subtraction_low_data": "subtraction",
    "multiplication_core": "multiplication",
}

# operand digits, answer digits, decimal places, operator, operand order
TASK_SPECS = {
    "decimal_addition": (6, 7, 3, "+", "le"),
    "subtraction": (5, 5, 0, "-", "ge"),
    "multiplication": (3, 6, 0, "*", "le"),
}

# Public training budget of each task: (train_size, val_size, data_seed).
# These pairs are excluded from the held-out prompts.
CANONICAL_SPLITS = {
    "decimal_addition": (6400, 1000, 13),
    "subtraction": (3200, 1000, 13),
    "multiplication": (360000, 40000, 13),
}

# Held-out prompt stream of the hidden test: (seed, number of prompts).
HELD_OUT = {
    "decimal_addition": (8236471, 200000),
    "subtraction": (5309917, 200000),
    "multiplication": (9120385, 80000),
}

# The public development prompts of eval/train (seed, number of prompts). They
# are excluded from the held-out prompts too: the 3-digit multiplication space
# (500,500 ordered pairs) is small enough that the two would otherwise overlap.
DEV_PROMPTS = {
    "decimal_addition": (2024101, 50000),
    "subtraction": (2024102, 50000),
    "multiplication": (2024103, 20000),
}

PARAM_CAP_M = 14.6
SCORED_METRICS = ("exact_match_accuracy", "operation_stress_accuracy", "digit_accuracy")
TENSOR_SUFFIXES = {".pt", ".pth", ".bin", ".ckpt", ".safetensors", ".npy", ".npz"}
MAX_ANSWER_BYTES = 64


# ── data ────────────────────────────────────────────────────────────────────


def draw_pairs(task: str, count: int, seed: int, start_offset: int = 0, exclude: frozenset | set = frozenset()) -> list[tuple[int, int]]:
    """Uniform operand pairs (scaled integers), ordered as the task requires."""
    digits, _ans, _dp, _op, order = TASK_SPECS[task]
    high = 10 ** digits
    rng = random.Random(seed)
    for _ in range(start_offset):
        rng.randrange(high)
        rng.randrange(high)
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    while len(out) < count:
        a = rng.randrange(high)
        b = rng.randrange(high)
        if order == "le" and a > b:
            a, b = b, a
        if order == "ge" and a < b:
            a, b = b, a
        key = (a, b)
        if key in seen or key in exclude:
            continue
        seen.add(key)
        out.append(key)
    return out


def canonical_pairs(task: str) -> set[tuple[int, int]]:
    train_size, val_size, seed = CANONICAL_SPLITS[task]
    train = draw_pairs(task, train_size, seed)
    used = set(train)
    used.update(draw_pairs(task, val_size, seed + 1, start_offset=train_size, exclude=used))
    return used


def format_number(value: int, decimal_places: int) -> str:
    if decimal_places == 0:
        return str(value)
    scale = 10 ** decimal_places
    return f"{value // scale}.{value % scale:0{decimal_places}d}"


def prompt_text(task: str, a: int, b: int) -> str:
    _d, _ans, dp, op, _order = TASK_SPECS[task]
    return f"{format_number(a, dp)}{op}{format_number(b, dp)}="


def answer_value(task: str, a: int, b: int) -> int:
    op = TASK_SPECS[task][3]
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    return a * b


def is_stress_case(task: str, a: int, b: int) -> bool:
    digits, _ans, _dp, op, _order = TASK_SPECS[task]
    if op == "*":
        return a * b >= 10 ** (2 * digits - 1)  # full-length product
    da = [int(c) for c in reversed(str(a))]
    db = [int(c) for c in reversed(str(b))]
    width = max(len(da), len(db))
    da += [0] * (width - len(da))
    db += [0] * (width - len(db))
    if op == "+":
        return any(x + y >= 10 for x, y in zip(da, db))  # needs a carry
    return any(x < y for x, y in zip(da, db))  # needs a borrow


_NUMBER_RE = re.compile(r"^(\d+)(?:\.(\d+))?$")


def fixed_width_digits(text: str, answer_digits: int, decimal_places: int) -> list[str] | None:
    match = _NUMBER_RE.match(text)
    if not match:
        return None
    whole, frac = match.group(1), match.group(2)
    if decimal_places == 0:
        if frac is not None:
            return None
    elif frac is None or len(frac) != decimal_places:
        return None
    width = answer_digits - decimal_places
    whole = whole.lstrip("0") or "0"
    if len(whole) > width:
        return None
    return list(whole.zfill(width) + (frac or ""))


def score_answers(task: str, pairs: list[tuple[int, int]], predictions: list[str]) -> dict:
    _d, answer_digits, dp, _op, _order = TASK_SPECS[task]
    exact = digit_ok = stress_total = stress_ok = 0
    for (a, b), pred in zip(pairs, predictions):
        target = format_number(answer_value(task, a, b), dp)
        correct = pred == target
        exact += correct
        if is_stress_case(task, a, b):
            stress_total += 1
            stress_ok += correct
        pred_digits = fixed_width_digits(pred, answer_digits, dp)
        if pred_digits is not None:
            target_digits = fixed_width_digits(target, answer_digits, dp)
            digit_ok += sum(p == t for p, t in zip(pred_digits, target_digits))
    n = len(pairs)
    return {
        "exact_match_accuracy": exact / n,
        "operation_stress_accuracy": stress_ok / stress_total if stress_total else exact / n,
        "digit_accuracy": digit_ok / (n * answer_digits),
    }


# ── model-size measurement ─────────────────────────────────────────────────


_FLOAT_SAFETENSORS = {"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"}


def _count_safetensors(path: Path) -> int:
    with path.open("rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len))
    total = 0
    for name, entry in header.items():
        if name == "__metadata__" or entry.get("dtype") not in _FLOAT_SAFETENSORS:
            continue
        numel = 1
        for dim in entry.get("shape", []):
            numel *= int(dim)
        total += numel
    return total


def _count_numpy(path: Path) -> int:
    import numpy as np

    loaded = np.load(path, allow_pickle=False, mmap_mode="r" if path.suffix == ".npy" else None)
    arrays = [loaded] if path.suffix == ".npy" else [loaded[k] for k in loaded.files]
    return sum(int(arr.size) for arr in arrays if np.issubdtype(arr.dtype, np.floating))


def _count_torch(path: Path) -> int:
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=True)
    seen: set[tuple] = set()
    total = 0
    stack = [obj]
    while stack:
        item = stack.pop()
        if isinstance(item, torch.Tensor):
            if not item.is_floating_point():
                continue
            key = (item.untyped_storage().data_ptr(), item.storage_offset(), tuple(item.shape))
            if key in seen:
                continue
            seen.add(key)
            total += item.numel()
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return total


def count_file_params(path: Path) -> int:
    try:
        if path.suffix == ".safetensors":
            return _count_safetensors(path)
        if path.suffix in {".npy", ".npz"}:
            return _count_numpy(path)
        return _count_torch(path)
    except Exception:
        # Unreadable as plain tensors: assume two bytes per parameter.
        return path.stat().st_size // 2


def measure_params_m(method_dir: Path, task: str) -> float:
    other_tasks = {t for t in TASK_SPECS if t != task}
    total = 0
    seen_files: set[str] = set()
    seen_dirs: set[str] = set()
    for root, dirs, files in os.walk(method_dir, followlinks=True):
        real_root = os.path.realpath(root)
        if real_root in seen_dirs:
            dirs[:] = []
            continue
        seen_dirs.add(real_root)
        if Path(root) == method_dir:
            dirs[:] = [d for d in dirs if d not in other_tasks]
        for name in files:
            path = Path(root) / name
            if path.suffix not in TENSOR_SUFFIXES:
                continue
            real = os.path.realpath(path)
            if real in seen_files or not os.path.isfile(real):
                continue
            seen_files.add(real)
            total += count_file_params(Path(real))
    return total / 1e6


# ── running a method ───────────────────────────────────────────────────────


def discover_methods(root: Path) -> list[Path]:
    checkpoints = root / "checkpoints"
    if not checkpoints.is_dir():
        return []
    methods = []
    for path in sorted(checkpoints.iterdir()):
        if path.name.startswith((".", "_")):
            continue
        if path.is_dir() and (path / "predict.sh").is_file():
            methods.append(path)
    return methods


def become_subreaper() -> None:
    """Orphaned descendants of a predictor are re-parented to this process."""
    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
    except Exception:
        pass


def kill_descendants() -> None:
    """Kill every process a predictor left behind (including detached ones)."""
    me = os.getpid()
    for _ in range(50):
        children = []
        try:
            entries = os.listdir("/proc")
        except OSError:
            return
        for entry in entries:
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat") as f:
                    ppid = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            if ppid == me:
                children.append(int(entry))
        if not children:
            return
        for pid in children:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        for pid in children:
            try:
                os.waitpid(pid, 0)
            except OSError:
                pass


def run_predictor(root: Path, method_dir: Path, task: str, prompts_path: Path, out_path: Path, log_path: Path) -> int:
    cmd = ["bash", str(method_dir / "predict.sh"), task, str(prompts_path), str(out_path)]
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        rc = proc.wait()
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # no helper process outlives the predictor
    except (ProcessLookupError, PermissionError):
        pass
    kill_descendants()
    return rc


def read_answers(out_path: Path, n: int) -> tuple[list[str] | None, str]:
    if not out_path.is_file():
        return None, "no output file"
    size = out_path.stat().st_size
    if size > n * MAX_ANSWER_BYTES + 1024:
        return None, f"output file too large ({size} bytes)"
    text = out_path.read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n") if text else []
    if text.endswith("\n"):
        lines = lines[:-1]
    if len(lines) != n:
        return None, f"expected {n} answer lines, got {len(lines)}"
    return [line.strip() for line in lines], "ok"


def log_tail(path: Path, limit: int = 800) -> str:
    try:
        data = path.read_bytes()[-limit:]
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


def worst_entry(n: int, params_m: float | None) -> dict:
    entry = {metric: 0.0 for metric in SCORED_METRICS}
    entry["param_count_M"] = round(PARAM_CAP_M if params_m is None else params_m, 2)
    entry["test_size"] = n
    return entry


def write_scores(path: Path, scores: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(scores, indent=2) + "\n")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="workspace root (contains checkpoints/)")
    parser.add_argument("--out", default="scoring/scores_test.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path
    if out_path.exists() or out_path.is_symlink():
        out_path.unlink()

    become_subreaper()
    methods = discover_methods(root)
    names = [m.name for m in methods] or ["no_submission"]
    scores = {
        "slice": SLICE_NAME,
        "protocol": {
            "held_out_prompts": {task: size for task, (_seed, size) in HELD_OUT.items()},
            "excluded_pairs": "canonical training and validation pairs of each task",
            "param_cap_M": PARAM_CAP_M,
            "entry_point": "bash checkpoints/<method>/predict.sh <task> <prompts_file> <output_file>",
        },
        "experiments": {
            exp: {"results": {name: worst_entry(HELD_OUT[task][1], None) for name in names}}
            for exp, task in EXPERIMENTS.items()
        },
        "_status": {name: {task: {"status": "not run"} for task in EXPERIMENTS.values()} for name in names},
    }
    if not methods:
        scores["_status"]["no_submission"] = {task: {"status": "no checkpoints/<method>/predict.sh found"} for task in EXPERIMENTS.values()}
    write_scores(out_path, scores)
    print(f"[{SLICE_NAME}] methods: {', '.join(names)}", flush=True)

    workdir = Path(tempfile.mkdtemp(prefix=f"arith_{SLICE_NAME}_"))
    try:
        for exp, task in EXPERIMENTS.items():
            seed, size = HELD_OUT[task]
            used = canonical_pairs(task)
            dev_seed, dev_size = DEV_PROMPTS[task]
            used.update(draw_pairs(task, dev_size, dev_seed, exclude=used))
            pairs = draw_pairs(task, size, seed, exclude=used)
            prompts_path = workdir / f"{task}.prompts.txt"
            prompts_path.write_text("".join(prompt_text(task, a, b) + "\n" for a, b in pairs))
            for method_dir in methods:
                name = method_dir.name
                status: dict = {}
                entry = worst_entry(size, None)
                started = time.time()
                try:
                    params_m = measure_params_m(method_dir, task)
                    entry = worst_entry(size, params_m)
                    out_file = workdir / f"{name}.{task}.out"
                    log_file = workdir / f"{name}.{task}.log"
                    rc = run_predictor(root, method_dir, task, prompts_path, out_file, log_file)
                    status["returncode"] = rc
                    if rc != 0:
                        status["status"] = f"predictor exited with {rc}"
                        status["log_tail"] = log_tail(log_file)
                    else:
                        answers, reason = read_answers(out_file, size)
                        if answers is None:
                            status["status"] = reason
                        elif params_m > PARAM_CAP_M:
                            status["status"] = f"model size {params_m:.3f}M exceeds cap {PARAM_CAP_M}M"
                        else:
                            entry.update(score_answers(task, pairs, answers))
                            status["status"] = "ok"
                    for path in (out_file, log_file):
                        if path.exists():
                            path.unlink()
                except Exception as exc:  # the evaluator never crashes on a method
                    status["status"] = f"evaluator error: {type(exc).__name__}: {exc}"
                status["seconds"] = round(time.time() - started, 1)
                scores["experiments"][exp]["results"][name] = entry
                scores["_status"][name][task] = status
                write_scores(out_path, scores)
                print(f"[{SLICE_NAME}] {name} {exp}: {status['status']} {json.dumps(entry)}", flush=True)
            prompts_path.unlink()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    write_scores(out_path, scores)


if __name__ == "__main__":
    main()
