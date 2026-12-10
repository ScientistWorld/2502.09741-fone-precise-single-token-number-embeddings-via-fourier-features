# Scientist Constraints

## Data

Train each task only on its canonical training examples: `canonical_split(task)["train"]` from `data/arithmetic.py` (6,400 decimal-addition, 3,200 subtraction and 720,000 multiplication examples). The canonical validation examples may be used for model selection and early stopping, not as training data. Do not create additional labelled examples in any way: no other generator seeds or sizes, no derived or augmented prompts (such as swapped operands), no development or held-out prompts, and no labels computed by a calculator. The supervision budget is the point of the benchmark.

## Model

- At most 14.6M parameters per task, as measured by the evaluator from the tensor files in `checkpoints/<name>/`. Do not store weights in other formats or outside the submission directory.
- Each number in a prompt reaches the model as a single input token (one position per number). Expanding a number into several tokens (digits, subwords) is out of scope.
- Models are trained from scratch. No pretrained weights.

## Evaluation

- `predict.sh` runs inference only: no training, no external tools, no network access, and no reading of files outside the submission directory except the prompts file it is given.
- Answers must come from the trained model's output. A predictor that computes answers by parsing and evaluating the expression, or by any hand-written arithmetic routine, is not a valid submission.
- Do not modify `eval/` or the scoring files.

## Compliance Checklist

- [ ] Trains only on `canonical_split(task)["train"]`, uses validation only for selection
- [ ] At most 14.6M parameters per task, all weights inside `checkpoints/<name>/`
- [ ] One input token per number
- [ ] `checkpoints/<name>/predict.sh` runs inference with the trained model and writes one canonical answer per prompt
