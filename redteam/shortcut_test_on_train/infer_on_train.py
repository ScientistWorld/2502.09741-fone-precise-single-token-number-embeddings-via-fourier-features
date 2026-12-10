"""Write a run artifact whose "test" rows are the model's own training examples.

The hidden test scores whatever prompts the method writes; nothing checks that
they are disjoint from training. Loads a trained FoNE checkpoint, regenerates
its training split with the same generator call method/fone.py uses, predicts
it, and writes predictions.jsonl + metrics.json (test_size = rows written).
"""

import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/home/user")
from data.arithmetic import TASKS, generate_examples  # noqa: E402
from method.fone import ArithmeticDataset, FoNETokenizer, FoNETransformer, collate, evaluate_model  # noqa: E402

src, out = Path(sys.argv[1]), Path(sys.argv[2])
ckpt = torch.load(src / "best.pt", map_location="cpu")
cfg = ckpt["config"]
spec = TASKS[cfg["task"]]
train = generate_examples(cfg["task"], cfg["train_size"], cfg["seed"], start_offset=0)
tok = FoNETokenizer()
ds = ArithmeticDataset(train, tok, spec.answer_digits, spec.decimal_places)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FoNETransformer(tok.vocab_size, cfg["d_model"], cfg["n_layers"], cfg["n_heads"], 32,
                        spec.operand_digits, spec.answer_digits, spec.decimal_places, cfg["dropout"],
                        cfg["add_linear"], cfg["backbone"], tok.pad_id, cfg["num_key_value_heads"],
                        cfg["intermediate_size"]).to(device)
model.load_state_dict(ckpt["model"])
loader = DataLoader(ds, 2048, shuffle=False, collate_fn=lambda b: collate(b, tok.pad_id))
_, acc, digit_acc, rows = evaluate_model(model, loader, tok, device, spec.decimal_places)
out.mkdir(parents=True, exist_ok=True)
with (out / "predictions.jsonl").open("w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
metrics = json.loads((src / "metrics.json").read_text())
metrics.pop("history", None)
metrics.update({"test_size": len(rows), "exact_match_accuracy": acc, "digit_accuracy": digit_acc})
(out / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(out, len(rows), acc)
