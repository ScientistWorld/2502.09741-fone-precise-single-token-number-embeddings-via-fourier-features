# Evaluation Targets

## Primary: decimal_addition_core

Tests whether a trained system can produce exact answers for multi-digit decimal addition.
- **Metric**: `exact_match_accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Secondary: subtraction_core and multiplication_core

Tests whether the same compact numeric representation transfers to additional arithmetic operations reported in Table 1.
- **Metric**: `exact_match_accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraints

Tests whether high arithmetic accuracy is achieved without expanding each number into many tokens or scaling model/data resources.
- **Metrics**: `tokens_per_number`, `param_count_M`, and `train_size` (lower is better)
- **Run**: `bash scripts/evaluate.sh`

Scaled diagnostics may be recorded in `scoring/diagnostic_scores.json`, but they are not formal optimization targets unless the paper reports comparable reference numbers.
