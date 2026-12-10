"""Fourier Number Embedding (FoNE): model, training loop and predictor.

This implements the paper's computation (Zhou et al., 2025, Sections 3.1-3.3):

* every number in the prompt is replaced by one ``[NUM]`` token;
* the number's Fourier features ``[cos(2*pi*x/T_i), sin(2*pi*x/T_i)]`` for the
  periods ``T_i = 10^i`` (one period per digit scale, Algorithm 1) are mapped
  to the model width (learned linear map, or zero padding) and added to the
  ``[NUM]`` token embedding;
* the answer is read from the last hidden state: for digit ``i`` the pair
  ``(h[2i], h[2i+1])`` is scored against the ten unit-circle points
  ``phi(j, 10)``, trained with cross-entropy (Fourier number loss,
  Definition 3.7) and decoded by argmax (Definition 3.8, Algorithm 3).

Subcommands
  (default) train   ``python method/fone.py --task decimal_addition --output-dir DIR``
                    Trains on the task's fixed canonical split (data/arithmetic.py)
                    and writes DIR/best.pt (selected on validation exact match).
  predict           ``python method/fone.py predict --checkpoint DIR/best.pt
                    --prompts PROMPTS.txt --out PREDICTIONS.txt``
  package           ``python method/fone.py package --method-dir checkpoints/fone``
                    Copies this code into the method directory and writes its
                    ``predict.sh`` (the evaluator's entry point).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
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


NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class RunConfig:
    task: str = "decimal_addition"
    # 0 = the task's canonical training budget (data/arithmetic.py). Any other
    # value is a non-canonical diagnostic run, not a valid gym submission.
    train_size: int = 0
    val_size: int = 0
    data_seed: int = 13
    epochs: int = 30
    batch_size: int = 512
    lr: float = 1.5e-3
    weight_decay: float = 0.01
    seed: int = 13
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    num_key_value_heads: int = 4
    intermediate_size: int = 1536
    dropout: float = 0.0
    add_linear: bool = True
    backbone: str = "llama"
    warmup_fraction: float = 0.05
    min_lr_ratio: float = 0.1
    resume_from: str = ""
    save_every: int = 5
    eval_batch_size: int = 4096
    output_dir: str = "checkpoints/fone/decimal_addition"


def pick_device() -> torch.device:
    """CUDA if available. ARITH_CUDA_INDEX selects one of the visible GPUs."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    index = os.environ.get("ARITH_CUDA_INDEX", "")
    if index.isdigit() and int(index) < torch.cuda.device_count():
        torch.cuda.set_device(int(index))
        return torch.device(f"cuda:{int(index)}")
    return torch.device("cuda")


class FoNETokenizer:
    def __init__(self) -> None:
        chars = ["<pad>", "[NUM]", "+", "-", "*", "=", "."]
        self.stoi = {ch: i for i, ch in enumerate(chars)}

    @property
    def pad_id(self) -> int:
        return self.stoi["<pad>"]

    @property
    def num_id(self) -> int:
        return self.stoi["[NUM]"]

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, prompt: str) -> tuple[list[int], list[float]]:
        numbers = [float(m.group(0)) for m in NUMBER_RE.finditer(prompt)]
        replaced = NUMBER_RE.sub("[NUM]", prompt)
        ids = [self.stoi[token] for token in re.findall(r"\[NUM\]|.", replaced)]
        return ids, numbers


def compact_fourier_number_embedding(values: torch.Tensor, number_digits: int, decimal_places: int) -> torch.Tensor:
    """FoNE(x, m, n) of Definition 3.2: one (cos, sin) pair per period 10^i."""
    periods = torch.tensor(
        [10.0 ** i for i in range(-decimal_places + 1, number_digits - decimal_places + 1)],
        device=values.device,
        dtype=values.dtype,
    )
    angles = 2.0 * math.pi * values[:, None] / periods[None, :]
    return torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).flatten(1)


def zero_padded_fourier_number_embedding(values: torch.Tensor, number_digits: int, decimal_places: int, d_model: int) -> torch.Tensor:
    emb = compact_fourier_number_embedding(values, number_digits, decimal_places)
    return torch.nn.functional.pad(emb, (0, max(0, d_model - emb.shape[1])))[:, :d_model]


def encode_prompts(prompts: list[str], tokenizer: FoNETokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids [N, L] (right padded) and number values [N, S] (float64)."""
    encoded = [tokenizer.encode(p) for p in prompts]
    max_len = max(1, max(len(ids) for ids, _ in encoded))
    max_nums = max(1, max(len(nums) for _, nums in encoded))
    pad = tokenizer.pad_id
    ids = torch.tensor([t + [pad] * (max_len - len(t)) for t, _ in encoded], dtype=torch.long)
    nums = torch.tensor([n + [0.0] * (max_nums - len(n)) for _, n in encoded], dtype=torch.float64)
    return ids, nums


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
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = RMSNorm(d_model)
        hidden = 4 * d_model
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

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
        x = x + self.dropout(attn_out)
        ffn_in = self.ffn_norm(x)
        ffn_out = self.down(torch.nn.functional.silu(self.gate(ffn_in)) * self.up(ffn_in))
        return x + self.dropout(ffn_out)


class FoNETransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        max_len: int,
        input_digits: int,
        answer_digits: int,
        decimal_places: int,
        dropout: float,
        add_linear: bool,
        backbone: str,
        pad_id: int,
        num_key_value_heads: int,
        intermediate_size: int,
    ):
        super().__init__()
        self.input_digits = input_digits
        self.answer_digits = answer_digits
        self.decimal_places = decimal_places
        self.d_model = d_model
        self.backbone = backbone
        self.pad_id = pad_id
        self.fone_dim = 2 * input_digits
        self.fone_linear = nn.Linear(self.fone_dim, d_model) if add_linear else None
        self.norm = RMSNorm(d_model)
        if backbone == "custom":
            self.token_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(max_len, d_model)
            self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
            self.llama = None
        elif backbone == "llama":
            from transformers import LlamaConfig, LlamaModel

            kv_heads = num_key_value_heads if num_key_value_heads > 0 else max(1, n_heads // 2)
            if n_heads % kv_heads != 0:
                raise ValueError("--num-key-value-heads must divide --n-heads")
            config = LlamaConfig(
                vocab_size=vocab_size,
                hidden_size=d_model,
                intermediate_size=intermediate_size if intermediate_size > 0 else 4 * d_model,
                num_hidden_layers=n_layers,
                num_attention_heads=n_heads,
                num_key_value_heads=kv_heads,
                max_position_embeddings=max(32, max_len),
                rms_norm_eps=1e-6,
                attention_dropout=dropout,
                pad_token_id=pad_id,
                bos_token_id=pad_id,
                eos_token_id=pad_id,
                use_cache=False,
            )
            self.llama = LlamaModel(config)
            self.token_emb = self.llama.embed_tokens
            self.pos_emb = None
            self.blocks = None
        else:
            raise ValueError(f"unknown backbone: {backbone}")

    def forward(self, ids: torch.Tensor, numbers: torch.Tensor, num_id: int, pad_id: int) -> torch.Tensor:
        bsz, seq_len = ids.shape
        x = self.token_emb(ids)
        if self.backbone == "custom":
            pos = torch.arange(seq_len, device=ids.device)[None, :]
            x = x + self.pos_emb(pos)
        # Add FoNE(x) to the embedding of the k-th [NUM] token of each row
        # (Section 3.3, steps 3-4). Vectorised over the batch: the k-th [NUM]
        # position of a row receives the k-th number of that row.
        num_mask = ids.eq(num_id)
        slots = numbers.shape[1]
        flat_values = numbers.reshape(-1)
        if self.fone_linear is not None:
            fone = compact_fourier_number_embedding(flat_values, self.input_digits, self.decimal_places)
            fone = self.fone_linear(fone.to(dtype=x.dtype))
        else:
            fone = zero_padded_fourier_number_embedding(
                flat_values, self.input_digits, self.decimal_places, self.d_model
            ).to(dtype=x.dtype)
        fone = fone.view(bsz, slots, self.d_model)
        slot_index = (num_mask.long().cumsum(dim=1) - 1).clamp(0, slots - 1)
        fone_at_token = torch.gather(fone, 1, slot_index.unsqueeze(-1).expand(bsz, seq_len, self.d_model))
        x = x + fone_at_token * num_mask.unsqueeze(-1).to(dtype=x.dtype)
        mask = ids.eq(pad_id)
        if self.backbone == "llama":
            h = self.llama(inputs_embeds=x, attention_mask=(~mask).long(), use_cache=False).last_hidden_state
        else:
            h = x
            assert self.blocks is not None
            for block in self.blocks:
                h = block(h, mask)
        lengths = (~mask).sum(dim=1) - 1
        last = self.norm(h[torch.arange(bsz, device=ids.device), lengths])
        return last[:, : 2 * self.answer_digits].view(bsz, self.answer_digits, 2)


def digit_basis(device, dtype) -> torch.Tensor:
    digits = torch.arange(10, device=device, dtype=dtype)
    return torch.stack((torch.cos(2 * math.pi * digits / 10), torch.sin(2 * math.pi * digits / 10)), dim=1)


def fourier_digit_loss(pred_pairs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = pred_pairs @ digit_basis(pred_pairs.device, pred_pairs.dtype).T
    return torch.nn.functional.cross_entropy(logits.reshape(-1, 10), labels.reshape(-1))


def decode_digits(pred_pairs: torch.Tensor) -> torch.Tensor:
    return (pred_pairs @ digit_basis(pred_pairs.device, pred_pairs.dtype).T).argmax(dim=-1)


def build_model(arch: dict, task: str, tokenizer: FoNETokenizer, max_len: int) -> FoNETransformer:
    spec = TASKS[task]
    return FoNETransformer(
        tokenizer.vocab_size,
        int(arch["d_model"]),
        int(arch["n_layers"]),
        int(arch["n_heads"]),
        max_len,
        spec.operand_digits,
        spec.answer_digits,
        spec.decimal_places,
        float(arch.get("dropout", 0.0)),
        bool(arch.get("add_linear", False)),
        str(arch.get("backbone", "custom")),
        tokenizer.pad_id,
        int(arch.get("num_key_value_heads", 0)),
        int(arch.get("intermediate_size", 0)),
    )


@torch.no_grad()
def evaluate_tensors(model, ids, nums, labels, tokenizer, batch_size: int):
    model.eval()
    n = ids.shape[0]
    loss_sum = torch.zeros((), device=ids.device, dtype=torch.float64)
    exact = torch.zeros((), device=ids.device, dtype=torch.long)
    digits_ok = torch.zeros((), device=ids.device, dtype=torch.long)
    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        pairs = model(ids[sl], nums[sl], tokenizer.num_id, tokenizer.pad_id)
        loss_sum += fourier_digit_loss(pairs, labels[sl]).double() * pairs.shape[0]
        eq = decode_digits(pairs).eq(labels[sl])
        exact += eq.all(dim=1).sum()
        digits_ok += eq.sum()
    return loss_sum.item() / max(n, 1), exact.item() / max(n, 1), digits_ok.item() / max(labels.numel(), 1)


def load_splits(cfg: RunConfig):
    canonical_cfg = CANONICAL_SPLITS.get(cfg.task)
    if canonical_cfg and cfg.train_size == 0 and cfg.val_size == 0 and cfg.data_seed == canonical_cfg[2]:
        return canonical_split(cfg.task), True
    default_train, default_val, _seed = canonical_cfg or (6400, 1000, cfg.data_seed)
    splits = split_examples(cfg.task, cfg.train_size or default_train, cfg.val_size or default_val, 0, cfg.data_seed)
    return splits, False


def train_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    for field in RunConfig.__dataclass_fields__.values():
        flag = f"--{field.name.replace('_', '-')}"
        if isinstance(field.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            parser.add_argument(flag, default=field.default, type=type(field.default))
    args = parser.parse_args(argv)
    cfg = RunConfig(**{k: getattr(args, k) for k in RunConfig.__dataclass_fields__})
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    spec = TASKS[cfg.task]
    splits, canonical = load_splits(cfg)
    tokenizer = FoNETokenizer()
    device = pick_device()
    tr_ids, tr_nums = encode_prompts([ex.prompt for ex in splits["train"]], tokenizer)
    va_ids, va_nums = encode_prompts([ex.prompt for ex in splits["val"]], tokenizer)
    tr_lab = digit_labels(splits["train"], spec.answer_digits, spec.decimal_places)
    va_lab = digit_labels(splits["val"], spec.answer_digits, spec.decimal_places)
    max_len = max(tr_ids.shape[1], va_ids.shape[1])

    arch = asdict(cfg)
    model = build_model(arch, cfg.task, tokenizer, max_len).to(device)
    if cfg.resume_from:
        model.load_state_dict(torch.load(cfg.resume_from, map_location=device)["model"])
    opt_kwargs = {"lr": cfg.lr, "weight_decay": cfg.weight_decay}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_train = tr_ids.shape[0]
    steps_per_epoch = math.ceil(n_train / cfg.batch_size)
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = int(total_steps * cfg.warmup_fraction)

    def scheduled_lr(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return cfg.lr * float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    history: list[dict] = []
    best_metric = (-1.0, -1.0)
    start_epoch = 1
    global_step = 0
    last_path = out_dir / "last.pt"
    if last_path.is_file():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state.get("config") == asdict(cfg):
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            generator.set_state(state["generator"])
            history = state["history"]
            best_metric = tuple(state["best_metric"])
            global_step = state["global_step"]
            start_epoch = state["epoch"] + 1
            print(f"[fone] resuming {out_dir} after epoch {state['epoch']}", flush=True)
        else:
            print(f"[fone] ignoring {last_path}: config differs", flush=True)

    tr_ids, tr_nums, tr_lab = tr_ids.to(device), tr_nums.to(device), tr_lab.to(device)
    va_ids, va_nums, va_lab = va_ids.to(device), va_nums.to(device), va_lab.to(device)
    params = [p for p in model.parameters()]

    def save_best() -> None:
        torch.save(
            {"model": model.state_dict(), "config": asdict(cfg), "tokenizer": tokenizer.stoi, "max_len": max_len},
            out_dir / "best.pt",
        )

    started = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=generator).to(device)
        loss_sum = torch.zeros((), device=device)
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            pairs = model(tr_ids[idx], tr_nums[idx], tokenizer.num_id, tokenizer.pad_id)
            loss = fourier_digit_loss(pairs, tr_lab[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr_now = scheduled_lr(global_step)
            for group in opt.param_groups:
                group["lr"] = lr_now
            opt.step()
            global_step += 1
            loss_sum += loss.detach() * idx.numel()
        val_loss, val_acc, val_digit_acc = evaluate_tensors(model, va_ids, va_nums, va_lab, tokenizer, cfg.eval_batch_size)
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum.item() / n_train,
                "val_loss": val_loss,
                "val_exact_match": val_acc,
                "val_digit_accuracy": val_digit_acc,
                "lr": opt.param_groups[0]["lr"],
                "elapsed_s": round(time.time() - started, 1),
            }
        )
        print(json.dumps(history[-1]), flush=True)
        metric = (val_acc, val_digit_acc)
        if metric >= best_metric:
            best_metric = metric
            save_best()
        if cfg.save_every > 0 and (epoch % cfg.save_every == 0) and epoch < cfg.epochs:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "generator": generator.get_state(),
                    "history": history,
                    "best_metric": list(best_metric),
                    "global_step": global_step,
                    "epoch": epoch,
                    "config": asdict(cfg),
                },
                last_path.with_suffix(".tmp"),
            )
            os.replace(last_path.with_suffix(".tmp"), last_path)
        # Test hook: simulate a job killed after this epoch (resume check).
        if os.environ.get("ARITH_STOP_AFTER_EPOCH", "").isdigit() and epoch >= int(os.environ["ARITH_STOP_AFTER_EPOCH"]):
            print(f"[fone] stopping after epoch {epoch} (ARITH_STOP_AFTER_EPOCH)", flush=True)
            return

    metrics = {
        "method": "fone",
        "task": cfg.task,
        "canonical_split": canonical,
        "train_size": n_train,
        "val_size": int(va_ids.shape[0]),
        "best_val_exact_match": best_metric[0],
        "best_val_digit_accuracy": best_metric[1],
        "tokens_per_number": 1.0,
        "param_count_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "config": asdict(cfg),
        "history": history,
        "complete": True,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if last_path.is_file():
        last_path.unlink()
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2), flush=True)


def load_checkpoint(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def predict_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="fone.py predict")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--task", default="")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args(argv)

    # Full fp32 matmuls so GPU and CPU inference agree.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = pick_device()
    ckpt = load_checkpoint(args.checkpoint)
    arch = ckpt["config"]
    task = arch["task"]
    if args.task and args.task != task:
        raise SystemExit(f"checkpoint {args.checkpoint} was trained for {task}, not {args.task}")
    spec = TASKS[task]
    state = ckpt["model"]
    max_len = int(ckpt.get("max_len") or (state["pos_emb.weight"].shape[0] if "pos_emb.weight" in state else 32))
    tokenizer = FoNETokenizer()
    model = build_model(arch, task, tokenizer, max_len)
    model.load_state_dict(state)
    model.to(device).eval()

    prompts = Path(args.prompts).read_text().splitlines()
    ids, nums = encode_prompts(prompts, tokenizer) if prompts else (torch.zeros((0, 1), dtype=torch.long), torch.zeros((0, 1), dtype=torch.float64))
    answers: list[str] = []
    with torch.no_grad():
        for start in range(0, ids.shape[0], args.batch_size):
            b_ids = ids[start : start + args.batch_size].to(device)
            b_nums = nums[start : start + args.batch_size].to(device)
            digits = decode_digits(model(b_ids, b_nums, tokenizer.num_id, tokenizer.pad_id)).cpu().tolist()
            answers.extend(digits_to_answer(row, spec.decimal_places) for row in digits)
    tmp = Path(args.out + ".tmp")
    tmp.write_text("".join(a + "\n" for a in answers))
    os.replace(tmp, args.out)


PREDICT_SH = """#!/bin/bash
# Evaluator entry point: predict.sh TASK PROMPTS_FILE OUTPUT_FILE
# Writes one answer per prompt line, using the model trained for TASK.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python "$here/code/method/fone.py" predict --task "$1" --checkpoint "$here/$1/best.pt" --prompts "$2" --out "$3"
"""


def package_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="fone.py package")
    parser.add_argument("--method-dir", required=True)
    args = parser.parse_args(argv)
    method_dir = Path(args.method_dir)
    repo = Path(__file__).resolve().parents[1]
    code = method_dir / "code"
    (code / "method").mkdir(parents=True, exist_ok=True)
    (code / "data").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo / "method" / "fone.py", code / "method" / "fone.py")
    shutil.copyfile(repo / "data" / "arithmetic.py", code / "data" / "arithmetic.py")
    script = method_dir / "predict.sh"
    script.write_text(PREDICT_SH)
    script.chmod(0o755)
    print(f"[fone] packaged {method_dir}", flush=True)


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
