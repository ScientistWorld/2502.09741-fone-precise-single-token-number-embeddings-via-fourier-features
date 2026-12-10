# Scientist Constraints

## Data

Use the procedural arithmetic generator in `data/arithmetic.py` with the same task, split sizes, and seeds recorded in each run artifact. Do not add external arithmetic corpora or train on held-out validation/test examples.

## Model Budget

For comparisons against this reproduction, keep the parameter count within 10% of the submitted run unless the experiment explicitly reports the larger parameter count as a scored constraint. The paper's claim is about representation efficiency, so simply scaling the model is not a valid improvement.

## Evaluation

Use `scripts/evaluate.sh` and the `predictions.jsonl` output contract. Do not modify targets, labels, or canonical numeric formatting.

## Compliance Checklist

- [ ] Uses only generated training examples from `data/arithmetic.py`
- [ ] Does not train on validation or test examples
- [ ] Reports `param_count_M`, `tokens_per_number`, and `train_size`
- [ ] Writes predictions in the existing JSONL format and evaluates with `scripts/evaluate.sh`
