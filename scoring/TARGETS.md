# Evaluation Targets

All targets are measured by `bash scripts/evaluate_test.sh` (held-out prompts) and, during development, `bash scripts/evaluate_train.sh` (public development prompts). See `briefing/evaluation.md` for the submission contract (`checkpoints/<name>/predict.sh`).

## decimal_addition_core (weight 0.4)

6-digit decimal addition learned from the fixed 6,400 training examples.
- **Primary metric**: `exact_match_accuracy` (higher is better)
- **Also scored**: `operation_stress_accuracy`, `digit_accuracy` (higher is better)

## subtraction_low_data (weight 0.2)

5-digit subtraction learned from only the fixed 3,200 training examples.
- **Primary metric**: `exact_match_accuracy` (higher is better)
- **Also scored**: `operation_stress_accuracy`, `digit_accuracy` (higher is better)

## multiplication_core (weight 0.4)

3-digit multiplication learned from the fixed 360,000 training examples, scored on operand pairs outside them.
- **Primary metric**: `exact_match_accuracy` (higher is better)
- **Also scored**: `operation_stress_accuracy`, `digit_accuracy` (higher is better)

## Constraints (all experiments)

- **Model size**: `param_count_M` is measured from the submission's tensor files. A task above 14.6M parameters is scored as failed.
- **Training data**: only the task's canonical training examples (validation examples for model selection only).
- **Numeric input**: each number reaches the model as one input token.

The training-data and one-token constraints cannot be measured from the answers. They are checked separately (see `CONSTRAINTS.md`).
