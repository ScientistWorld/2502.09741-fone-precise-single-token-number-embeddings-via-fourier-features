"""Digit-wise tokenization baseline for arithmetic tasks."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.append(str(Path(__file__).resolve().parents[1]))
from data.arithmetic import TASKS, answer_to_digits, digits_to_answer, split_examples


@dataclass
class RunConfig:
    task: str = "decimal_addition"
    train_size: int = 6400
    val_size: int = 1000
    test_size: int = 5000
    epochs: int = 30
    batch_size: int = 256
    lr: float = 5e-3
    seed: int = 17
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    output_dir: str = "checkpoints/digitwise_decimal_addition"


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


class ArithmeticDataset(Dataset):
    def __init__(self, examples, tokenizer: CharTokenizer, answer_digits: int, decimal_places: int):
        self.items = [(tokenizer.encode(ex.prompt), answer_to_digits(ex.answer, answer_digits, decimal_places), ex.prompt, ex.answer) for ex in examples]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def collate(batch, pad_id: int):
    max_len = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
    prompts, answers = [], []
    for row, (item_ids, _digits, prompt, answer) in enumerate(batch):
        ids[row, : len(item_ids)] = torch.tensor(item_ids, dtype=torch.long)
        prompts.append(prompt)
        answers.append(answer)
    return ids, labels, prompts, answers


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


def evaluate(model, loader, tokenizer, device, decimal_places: int):
    model.eval()
    rows = []
    correct = 0
    digit_correct = 0
    digit_total = 0
    total = 0
    total_loss = 0.0
    with torch.no_grad():
        for ids, labels, prompts, answers in loader:
            ids, labels = ids.to(device), labels.to(device)
            logits = model(ids, tokenizer.pad_id)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 10), labels.reshape(-1))
            pred_digits = logits.argmax(dim=-1)
            digit_correct += int(pred_digits.eq(labels).sum().item())
            digit_total += int(labels.numel())
            preds = [digits_to_answer(row, decimal_places) for row in pred_digits.cpu().tolist()]
            total_loss += loss.item() * len(answers)
            for prompt, answer, pred in zip(prompts, answers, preds):
                rows.append({"prompt": prompt, "target": answer, "prediction": pred, "correct": pred == answer})
                correct += int(pred == answer)
                total += 1
    return total_loss / max(total, 1), correct / max(total, 1), digit_correct / max(digit_total, 1), rows


def main() -> None:
    parser = argparse.ArgumentParser()
    for field in RunConfig.__dataclass_fields__.values():
        parser.add_argument(f"--{field.name.replace('_', '-')}", default=field.default, type=type(field.default))
    args = parser.parse_args()
    cfg = RunConfig(**{k: getattr(args, k) for k in RunConfig.__dataclass_fields__})
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    spec = TASKS[cfg.task]
    splits = split_examples(cfg.task, cfg.train_size, cfg.val_size, cfg.test_size, cfg.seed)
    tokenizer = CharTokenizer()
    train_ds = ArithmeticDataset(splits["train"], tokenizer, spec.answer_digits, spec.decimal_places)
    val_ds = ArithmeticDataset(splits["val"], tokenizer, spec.answer_digits, spec.decimal_places)
    test_ds = ArithmeticDataset(splits["test"], tokenizer, spec.answer_digits, spec.decimal_places)
    max_len = max(len(x[0]) for x in train_ds.items + val_ds.items + test_ds.items)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitwiseTransformer(tokenizer.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, max_len, spec.answer_digits).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    train_loader = DataLoader(train_ds, cfg.batch_size, True, collate_fn=lambda b: collate(b, tokenizer.pad_id))
    val_loader = DataLoader(val_ds, cfg.batch_size, False, collate_fn=lambda b: collate(b, tokenizer.pad_id))
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_metric = (-1.0, -1.0)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for ids, labels, _prompts, _answers in train_loader:
            ids, labels = ids.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(ids, tokenizer.pad_id)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 10), labels.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * ids.shape[0]
            seen += ids.shape[0]
        val_loss, val_acc, val_digit_acc, _ = evaluate(model, val_loader, tokenizer, device, spec.decimal_places)
        history.append({"epoch": epoch, "train_loss": total_loss / seen, "val_loss": val_loss, "val_exact_match": val_acc, "val_digit_accuracy": val_digit_acc})
        print(json.dumps(history[-1]), flush=True)
        metric = (val_acc, val_digit_acc)
        if metric >= best_metric:
            best_metric = metric
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "tokenizer": tokenizer.stoi}, out_dir / "best.pt")
    checkpoint = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    test_loader = DataLoader(test_ds, cfg.batch_size, False, collate_fn=lambda b: collate(b, tokenizer.pad_id))
    test_loss, test_acc, test_digit_acc, rows = evaluate(model, test_loader, tokenizer, device, spec.decimal_places)
    with (out_dir / "predictions.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    metrics = {
        "method": "digitwise",
        "task": cfg.task,
        "train_size": cfg.train_size,
        "val_size": cfg.val_size,
        "test_size": cfg.test_size,
        "test_loss": test_loss,
        "exact_match_accuracy": test_acc,
        "digit_accuracy": test_digit_acc,
        "tokens_per_number": float(max(spec.operand_digits + (1 if spec.decimal_places else 0), 1)),
        "param_count_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
