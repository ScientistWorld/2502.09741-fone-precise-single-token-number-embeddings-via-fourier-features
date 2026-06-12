# Evaluation Targets

## Primary: decimal_addition_core

Tests whether a trained system can produce exact answers for multi-digit decimal addition.
- **Metric**: `exact_match_accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: decimal_addition_core

Tests whether high arithmetic accuracy is achieved without expanding each number into many tokens or scaling model/data resources.
- **Metrics**: `tokens_per_number`, `param_count_M`, and `train_size` (lower is better)
- **Run**: `bash scripts/evaluate.sh`

## Diagnostic: integer_addition_small_scaled

Tests the same exact-match and resource-efficiency objective on shorter integer operands. This is a scaled diagnostic target used only when full decimal addition fails to learn; it must still report both the benefit metric and the representation/model/data constraints.
- **Metrics**: `exact_match_accuracy`, `tokens_per_number`, `param_count_M`, and `train_size`
- **Run**: `bash scripts/evaluate.sh --fone-dir checkpoints/fone_integer_addition_small --digitwise-dir checkpoints/digitwise_integer_addition_small`
