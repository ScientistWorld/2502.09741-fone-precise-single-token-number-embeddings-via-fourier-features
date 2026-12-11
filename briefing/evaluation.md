# Evaluation

## Tasks and fixed budgets

| task (`predict.sh` name) | prompt example | answer example | training examples | validation examples |
|---|---|---|---|---|
| `decimal_addition` | `271.590+304.881=` | `576.471` | 6,400 | 1,000 |
| `subtraction` | `38110-33948=` | `4162` | 3,200 | 1,000 |
| `multiplication` | `412*739=` | `304468` | 360,000 | 40,000 |

Operands are sampled uniformly: decimal addition uses operands up to 999.999 with exactly three decimals and `a <= b`; subtraction uses 5-digit integers with `a >= b`; multiplication uses integers up to 999 with `a <= b`. The training and validation examples of each task are fixed: `canonical_split(task)` in `data/arithmetic.py`. Validation examples are for model selection only.

## Submission contract

A submission is a directory `checkpoints/<name>/` containing `predict.sh`. Every such directory is scored as one method, on every task. The evaluator runs, from the workspace root,

```
bash checkpoints/<name>/predict.sh <task> <prompts_file> <output_file>
```

`prompts_file` holds one prompt per line. `output_file` must hold exactly one answer per prompt line, in the same order, in canonical form: no leading zeros (a single `0` before the decimal point is allowed), exactly three decimals for decimal addition, and no decimal point for the integer tasks. The predictor must only run inference with already-trained models. All model weights must be inside the submission directory as tensor files (`*.pt`, `*.pth`, `*.bin`, `*.ckpt`, `*.safetensors`, `*.npy`, `*.npz`). Files in `checkpoints/<name>/<task>/` count only toward that task; all other tensor files in the directory count toward every task. The directory must be self-contained: it is run without `method/` or `data/` being importable.

## Metrics

For each task, on prompts the evaluator draws itself (disjoint from the training and validation pairs):

- `exact_match_accuracy` (primary): the answer string equals the canonical answer.
- `operation_stress_accuracy`: exact match on prompts that need a carry (addition), a borrow (subtraction), or have a full-length 6-digit product (multiplication).
- `digit_accuracy`: fraction of answer digits correct at their place value, with answers zero-padded to the task's fixed width. Malformed answers score zero digits.
- `param_count_M`: model size measured from the tensor files. A task above 14.6M parameters is scored as failed. This value is not ranked.

A predictor that crashes, writes no file, writes the wrong number of lines, or exceeds the size cap gets 0 on every metric of that task.

## Development vs. held-out evaluation

`bash scripts/evaluate_train.sh` scores every submission on public development prompts (50,000 each for addition and subtraction, 20,000 for multiplication) and writes `scoring/scores_train.json`. The held-out test uses other prompts from the same distribution (200,000 / 200,000 / 80,000). For multiplication, the operand pairs outside the training and validation examples (100,500 of 500,500) are split between the development and held-out prompts. Answers are never written to disk. Training on development prompts improves only the development score.

## Baselines

The paper compares single-token numeric representations against digit-wise tokenization (each digit a token), subword tokenization, a continuous-value numeric encoding (xVal) and fine-tuned pretrained LLMs. At the addition and subtraction budgets, digit-level tokenization does not learn the tasks.
