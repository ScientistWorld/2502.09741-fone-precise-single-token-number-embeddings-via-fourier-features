# Evaluation Targets

## Primary: decimal_addition_core

Tests whether a trained system can produce exact answers for multi-digit decimal addition.
- **Metric**: `exact_match_accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: decimal_addition_core

Tests whether high arithmetic accuracy is achieved without expanding each number into many tokens or scaling model/data resources.
- **Metrics**: `tokens_per_number`, `param_count_M`, and `train_size` (lower is better)
- **Run**: `bash scripts/evaluate.sh`

Scaled diagnostics may be recorded in `scoring/diagnostic_scores.json`, but they are not formal optimization targets unless the paper reports comparable reference numbers.
