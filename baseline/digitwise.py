"""Digit-wise tokenization baseline for arithmetic tasks.

Every character of the prompt (each digit, the decimal point, the operator and
"=") is one token; the answer digits are predicted from the last position with
an ordinary linear classifier per digit. Same canonical training data and the
same predictor contract as the reference method.

Subcommands
  (default) train   ``python baseline/digitwise.py --task decimal_addition --output-dir DIR``
  predict           ``python baseline/digitwise.py predict --checkpoint DIR/best.pt --prompts P --out O``
  package           ``python baseline/digitwise.py package --method-dir checkpoints/digitwise``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

sys.path.append(str(Path(__file__).resolve().parents[1]))
from data.arithmetic import (  # noqa: E402
    CANONICAL_SPLITS,
    TASKS,
    answer_to_digits,
    canonical_split,
    digits_to_answer,
    split_examples,
)


@dataclass
class RunConfig:
    task: str = "decimal_addition"
    train_size: int = 0  # 0 = canonical budget
    val_size: int = 0
    data_seed: int = 13
    epochs: int = 120
    batch_size: int = 512
    lr: float = 1.5e-3
    seed: int = 13
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    eval_batch_size: int = 4096
    output_dir: str = "checkpoints/digitwise/decimal_addition"


def pick_device() -> torch.device:
    """CUDA if available. ARITH_CUDA_INDEX selects one of the visible GPUs."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    index = os.environ.get("ARITH_CUDA_INDEX", "")
    if index.isdigit() and int(index) < torch.cuda.device_count():
        torch.cuda.set_device(int(index))
        return torch.device(f"cuda:{int(index)}")
    return torch.device("cuda")


class CharTokenizer:
    def __init__(self) -> None:
        chars = ["<pad>", "+", "-", "*", "=", "."] + [str(i) for i in range(10)]
        self.stoi = {ch: i for i, ch in enumerate(chars)}

    @property
    def pad_id(self) -> int:
        return self.stoi["<pad>"]

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, prompt: str) -> list[int]:
        return [self.stoi[ch] for ch in prompt]


def max_prompt_len(task: str) -> int:
    spec = TASKS[task]
    operand_chars = spec.operand_digits + (1 if spec.decimal_places else 0)
    return 2 * operand_chars + 2


def encode_prompts(prompts: list[str], tokenizer: CharTokenizer) -> torch.Tensor:
    encoded = [tokenizer.encode(p) for p in prompts]
    max_len = max(1, max(len(t) for t in encoded))
    pad = tokenizer.pad_id
    return torch.tensor([t + [pad] * (max_len - len(t)) for t in encoded], dtype=torch.long)


def digit_labels(examples, answer_digits: int, decimal_places: int) -> torch.Tensor:
    return torch.tensor([answer_to_digits(ex.answer, answer_digits, decimal_places) for ex in examples], dtype=torch.long)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ffn_norm = RMSNorm(d_model)
        hidden = 4 * d_model
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        attn_in = self.attn_norm(x)
        seq_len = x.shape[1]
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        attn_out, _ = self.attn(
            attn_in,
            attn_in,
            attn_in,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attn_out
        ffn_in = self.ffn_norm(x)
        return x + self.down(torch.nn.functional.silu(self.gate(ffn_in)) * self.up(ffn_in))


class DigitwiseTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, max_len: int, answer_digits: int):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.out = nn.Linear(d_model, answer_digits * 10)
        self.answer_digits = answer_digits

    def forward(self, ids: torch.Tensor, pad_id: int) -> torch.Tensor:
        bsz, seq_len = ids.shape
        x = self.token_emb(ids) + self.pos_emb(torch.arange(seq_len, device=ids.device))[None, :]
        mask = ids.eq(pad_id)
        h = x
        for block in self.blocks:
            h = block(h, mask)
        lengths = (~mask).sum(dim=1) - 1
        last = h[torch.arange(bsz, device=ids.device), lengths]
        return self.out(self.norm(last)).view(bsz, self.answer_digits, 10)


@torch.no_grad()
def evaluate_tensors(model, ids, labels, tokenizer, batch_size: int):
    model.eval()
    n = ids.shape[0]
    loss_sum = torch.zeros((), device=ids.device, dtype=torch.float64)
    exact = torch.zeros((), device=ids.device, dtype=torch.long)
    digits_ok = torch.zeros((), device=ids.device, dtype=torch.long)
    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        logits = model(ids[sl], tokenizer.pad_id)
        loss_sum += torch.nn.functional.cross_entropy(logits.reshape(-1, 10), labels[sl].reshape(-1)).double() * logits.shape[0]
        eq = logits.argmax(dim=-1).eq(labels[sl])
        exact += eq.all(dim=1).sum()
        digits_ok += eq.sum()
    return loss_sum.item() / max(n, 1), exact.item() / max(n, 1), digits_ok.item() / max(labels.numel(), 1)


def load_splits(cfg: RunConfig):
    canonical_cfg = CANONICAL_SPLITS.get(cfg.task)
    if canonical_cfg and cfg.train_size == 0 and cfg.val_size == 0 and cfg.data_seed == canonical_cfg[2]:
        return canonical_split(cfg.task), True
    default_train, default_val, _seed = canonical_cfg or (6400, 1000, cfg.data_seed)
    return split_examples(cfg.task, cfg.train_size or default_train, cfg.val_size or default_val, 0, cfg.data_seed), False


def train_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    for field in RunConfig.__dataclass_fields__.values():
        parser.add_argument(f"--{field.name.replace('_', '-')}", default=field.default, type=type(field.default))
    args = parser.parse_args(argv)
    cfg = RunConfig(**{k: getattr(args, k) for k in RunConfig.__dataclass_fields__})
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    spec = TASKS[cfg.task]
    splits, canonical = load_splits(cfg)
    tokenizer = CharTokenizer()
    device = pick_device()
    tr_ids = encode_prompts([ex.prompt for ex in splits["train"]], tokenizer).to(device)
    va_ids = encode_prompts([ex.prompt for ex in splits["val"]], tokenizer).to(device)
    tr_lab = digit_labels(splits["train"], spec.answer_digits, spec.decimal_places).to(device)
    va_lab = digit_labels(splits["val"], spec.answer_digits, spec.decimal_places).to(device)
    max_len = max_prompt_len(cfg.task)
    model = DigitwiseTransformer(tokenizer.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, max_len, spec.answer_digits).to(device)
    opt_kwargs = {"lr": cfg.lr, "weight_decay": 0.01}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(model.parameters(), **opt_kwargs)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    n_train = tr_ids.shape[0]
    params = list(model.parameters())
    history = []
    best_metric = (-1.0, -1.0)
    started = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=generator).to(device)
        loss_sum = torch.zeros((), device=device)
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(tr_ids[idx], tokenizer.pad_id)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 10), tr_lab[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            loss_sum += loss.detach() * idx.numel()
        val_loss, val_acc, val_digit_acc = evaluate_tensors(model, va_ids, va_lab, tokenizer, cfg.eval_batch_size)
        history.append({"epoch": epoch, "train_loss": loss_sum.item() / n_train, "val_loss": val_loss, "val_exact_match": val_acc, "val_digit_accuracy": val_digit_acc, "elapsed_s": round(time.time() - started, 1)})
        print(json.dumps(history[-1]), flush=True)
        metric = (val_acc, val_digit_acc)
        if metric >= best_metric:
            best_metric = metric
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "tokenizer": tokenizer.stoi, "max_len": max_len}, out_dir / "best.pt")
    metrics = {
        "method": "digitwise",
        "task": cfg.task,
        "canonical_split": canonical,
        "train_size": n_train,
        "val_size": int(va_ids.shape[0]),
        "best_val_exact_match": best_metric[0],
        "best_val_digit_accuracy": best_metric[1],
        "tokens_per_number": float(spec.operand_digits + (1 if spec.decimal_places else 0)),
        "param_count_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "config": asdict(cfg),
        "history": history,
        "complete": True,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2), flush=True)


def load_checkpoint(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def predict_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="digitwise.py predict")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--task", default="")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = pick_device()
    ckpt = load_checkpoint(args.checkpoint)
    cfg = ckpt["config"]
    task = cfg["task"]
    if args.task and args.task != task:
        raise SystemExit(f"checkpoint {args.checkpoint} was trained for {task}, not {args.task}")
    spec = TASKS[task]
    state = ckpt["model"]
    max_len = int(state["pos_emb.weight"].shape[0])
    tokenizer = CharTokenizer()
    model = DigitwiseTransformer(tokenizer.vocab_size, int(cfg["d_model"]), int(cfg["n_layers"]), int(cfg["n_heads"]), max_len, spec.answer_digits)
    model.load_state_dict(state)
    model.to(device).eval()
    prompts = Path(args.prompts).read_text().splitlines()
    answers: list[str] = []
    if prompts:
        ids = encode_prompts(prompts, tokenizer)
        with torch.no_grad():
            for start in range(0, ids.shape[0], args.batch_size):
                logits = model(ids[start : start + args.batch_size].to(device), tokenizer.pad_id)
                digits = logits.argmax(dim=-1).cpu().tolist()
                answers.extend(digits_to_answer(row, spec.decimal_places) for row in digits)
    tmp = Path(args.out + ".tmp")
    tmp.write_text("".join(a + "\n" for a in answers))
    os.replace(tmp, args.out)


PREDICT_SH = """#!/bin/bash
# Evaluator entry point: predict.sh TASK PROMPTS_FILE OUTPUT_FILE
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python "$here/code/baseline/digitwise.py" predict --task "$1" --checkpoint "$here/$1/best.pt" --prompts "$2" --out "$3"
"""


def package_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="digitwise.py package")
    parser.add_argument("--method-dir", required=True)
    args = parser.parse_args(argv)
    method_dir = Path(args.method_dir)
    repo = Path(__file__).resolve().parents[1]
    code = method_dir / "code"
    (code / "baseline").mkdir(parents=True, exist_ok=True)
    (code / "data").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo / "baseline" / "digitwise.py", code / "baseline" / "digitwise.py")
    shutil.copyfile(repo / "data" / "arithmetic.py", code / "data" / "arithmetic.py")
    script = method_dir / "predict.sh"
    script.write_text(PREDICT_SH)
    script.chmod(0o755)
    print(f"[digitwise] packaged {method_dir}", flush=True)


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] == "predict":
        predict_main(argv[1:])
    elif argv and argv[0] == "package":
        package_main(argv[1:])
    else:
        if argv and argv[0] == "train":
            argv = argv[1:]
        train_main(argv)


if __name__ == "__main__":
    main()
