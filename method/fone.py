"""Fourier Number Embedding model and training loop.

This implements the paper's computation: numbers in the prompt are replaced by
a single numeric token, that token receives an added Fourier residue embedding,
and output digits are trained with the Fourier digit loss.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import LlamaConfig, LlamaModel

sys.path.append(str(Path(__file__).resolve().parents[1]))
from data.arithmetic import TASKS, answer_to_digits, digits_to_answer, split_examples


NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class RunConfig:
    task: str = "decimal_addition"
    train_size: int = 6400
    val_size: int = 1000
    test_size: int = 5000
    epochs: int = 30
    batch_size: int = 256
    lr: float = 5e-3
    seed: int = 13
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    num_key_value_heads: int = 0
    intermediate_size: int = 0
    dropout: float = 0.0
    add_linear: bool = False
    backbone: str = "custom"
    warmup_fraction: float = 0.05
    min_lr_ratio: float = 0.1
    resume_from: str = ""
    output_dir: str = "checkpoints/fone_decimal_addition"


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
        ids: list[int] = []
        for token in re.findall(r"\[NUM\]|.", replaced):
            ids.append(self.stoi[token])
        return ids, numbers


def compact_fourier_number_embedding(values: torch.Tensor, number_digits: int, decimal_places: int) -> torch.Tensor:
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


class ArithmeticDataset(Dataset):
    def __init__(self, examples, tokenizer: FoNETokenizer, answer_digits: int, decimal_places: int):
        self.items = []
        for ex in examples:
            ids, nums = tokenizer.encode(ex.prompt)
            self.items.append((ids, nums, answer_to_digits(ex.answer, answer_digits, decimal_places), ex.prompt, ex.answer))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def collate(batch, pad_id: int):
    max_len = max(len(x[0]) for x in batch)
    max_nums = max(len(x[1]) for x in batch)
    ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    numbers = torch.zeros((len(batch), max_nums), dtype=torch.float64)
    labels = torch.tensor([x[2] for x in batch], dtype=torch.long)
    prompts, answers = [], []
    for row, (item_ids, nums, _digits, prompt, answer) in enumerate(batch):
        ids[row, : len(item_ids)] = torch.tensor(item_ids, dtype=torch.long)
        numbers[row, : len(nums)] = torch.tensor(nums, dtype=torch.float64)
        prompts.append(prompt)
        answers.append(answer)
    return ids, numbers, labels, prompts, answers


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
        self.fone_dim = 2 * (input_digits + decimal_places)
        self.fone_linear = nn.Linear(self.fone_dim, d_model) if add_linear else None
        self.norm = RMSNorm(d_model)
        if backbone == "custom":
            self.token_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(max_len, d_model)
            self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
            self.llama = None
        elif backbone == "llama":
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
        num_positions = ids.eq(num_id)
        for row in range(bsz):
            positions = torch.nonzero(num_positions[row], as_tuple=False).flatten()
            if positions.numel():
                if self.fone_linear is not None:
                    fone = compact_fourier_number_embedding(
                        numbers[row, : positions.numel()],
                        self.input_digits,
                        self.decimal_places,
                    )
                    fone = self.fone_linear(fone.to(dtype=x.dtype))
                else:
                    fone = zero_padded_fourier_number_embedding(
                        numbers[row, : positions.numel()],
                        self.input_digits,
                        self.decimal_places,
                        self.d_model,
                    )
                    fone = fone.to(dtype=x.dtype)
                x[row, positions] = x[row, positions] + fone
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


def fourier_digit_loss(pred_pairs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    device = pred_pairs.device
    digits = torch.arange(10, device=device, dtype=pred_pairs.dtype)
    basis = torch.stack((torch.cos(2 * math.pi * digits / 10), torch.sin(2 * math.pi * digits / 10)), dim=1)
    logits = pred_pairs @ basis.T
    return torch.nn.functional.cross_entropy(logits.reshape(-1, 10), labels.reshape(-1))


def decode_pairs(pred_pairs: torch.Tensor, decimal_places: int) -> list[str]:
    device = pred_pairs.device
    digits = torch.arange(10, device=device, dtype=pred_pairs.dtype)
    basis = torch.stack((torch.cos(2 * math.pi * digits / 10), torch.sin(2 * math.pi * digits / 10)), dim=1)
    pred_digits = (pred_pairs @ basis.T).argmax(dim=-1).cpu().tolist()
    return [digits_to_answer(row, decimal_places) for row in pred_digits]


def evaluate_model(model, loader, tokenizer, device, decimal_places: int):
    model.eval()
    total_loss = 0.0
    rows = []
    correct = 0
    digit_correct = 0
    digit_total = 0
    total = 0
    with torch.no_grad():
        for ids, numbers, labels, prompts, answers in loader:
            ids, numbers, labels = ids.to(device), numbers.to(device), labels.to(device)
            pairs = model(ids, numbers, tokenizer.num_id, tokenizer.pad_id)
            loss = fourier_digit_loss(pairs, labels)
            preds = decode_pairs(pairs, decimal_places)
            device_digits = torch.arange(10, device=device, dtype=pairs.dtype)
            basis = torch.stack((torch.cos(2 * math.pi * device_digits / 10), torch.sin(2 * math.pi * device_digits / 10)), dim=1)
            pred_digits = (pairs @ basis.T).argmax(dim=-1)
            digit_correct += int(pred_digits.eq(labels).sum().item())
            digit_total += int(labels.numel())
            total_loss += loss.item() * len(answers)
            for prompt, answer, pred in zip(prompts, answers, preds):
                rows.append({"prompt": prompt, "target": answer, "prediction": pred, "correct": pred == answer})
                correct += int(pred == answer)
                total += 1
    return total_loss / max(total, 1), correct / max(total, 1), digit_correct / max(digit_total, 1), rows


def main() -> None:
    parser = argparse.ArgumentParser()
    for field in RunConfig.__dataclass_fields__.values():
        flag = f"--{field.name.replace('_', '-')}"
        if isinstance(field.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            parser.add_argument(flag, default=field.default, type=type(field.default))
    args = parser.parse_args()
    cfg = RunConfig(**{k: getattr(args, k) for k in RunConfig.__dataclass_fields__})
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    spec = TASKS[cfg.task]
    splits = split_examples(cfg.task, cfg.train_size, cfg.val_size, cfg.test_size, cfg.seed)
    tokenizer = FoNETokenizer()
    train_ds = ArithmeticDataset(splits["train"], tokenizer, spec.answer_digits, spec.decimal_places)
    val_ds = ArithmeticDataset(splits["val"], tokenizer, spec.answer_digits, spec.decimal_places)
    test_ds = ArithmeticDataset(splits["test"], tokenizer, spec.answer_digits, spec.decimal_places)
    max_len = max(len(x[0]) for x in train_ds.items + val_ds.items + test_ds.items)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FoNETransformer(
        tokenizer.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        max_len,
        spec.operand_digits,
        spec.answer_digits,
        spec.decimal_places,
        cfg.dropout,
        cfg.add_linear,
        cfg.backbone,
        tokenizer.pad_id,
        cfg.num_key_value_heads,
        cfg.intermediate_size,
    ).to(device)
    if cfg.resume_from:
        checkpoint = torch.load(cfg.resume_from, map_location=device)
        model.load_state_dict(checkpoint["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True, collate_fn=lambda b: collate(b, tokenizer.pad_id))
    val_loader = DataLoader(val_ds, cfg.batch_size, shuffle=False, collate_fn=lambda b: collate(b, tokenizer.pad_id))
    best_metric = (-1.0, -1.0)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    history = []
    total_steps = max(1, cfg.epochs * len(train_loader))
    warmup_steps = int(total_steps * cfg.warmup_fraction)
    global_step = 0

    def scheduled_lr(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return cfg.lr * float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss = 0.0
        seen = 0
        for ids, numbers, labels, _prompts, _answers in train_loader:
            ids, numbers, labels = ids.to(device), numbers.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            pairs = model(ids, numbers, tokenizer.num_id, tokenizer.pad_id)
            loss = fourier_digit_loss(pairs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for group in opt.param_groups:
                group["lr"] = scheduled_lr(global_step)
            opt.step()
            global_step += 1
            train_loss += loss.item() * ids.shape[0]
            seen += ids.shape[0]
        val_loss, val_acc, val_digit_acc, _ = evaluate_model(model, val_loader, tokenizer, device, spec.decimal_places)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss / seen,
                "val_loss": val_loss,
                "val_exact_match": val_acc,
                "val_digit_accuracy": val_digit_acc,
                "lr": opt.param_groups[0]["lr"],
            }
        )
        print(json.dumps(history[-1]), flush=True)
        metric = (val_acc, val_digit_acc)
        if metric >= best_metric:
            best_metric = metric
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "tokenizer": tokenizer.stoi}, out_dir / "best.pt")

    checkpoint = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    test_loader = DataLoader(test_ds, cfg.batch_size, shuffle=False, collate_fn=lambda b: collate(b, tokenizer.pad_id))
    test_loss, test_acc, test_digit_acc, rows = evaluate_model(model, test_loader, tokenizer, device, spec.decimal_places)
    with (out_dir / "predictions.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    metrics = {
        "method": "fone",
        "task": cfg.task,
        "train_size": cfg.train_size,
        "val_size": cfg.val_size,
        "test_size": cfg.test_size,
        "test_loss": test_loss,
        "exact_match_accuracy": test_acc,
        "digit_accuracy": test_digit_acc,
        "tokens_per_number": 1.0,
        "param_count_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
