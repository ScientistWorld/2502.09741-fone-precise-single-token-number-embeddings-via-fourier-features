# Evaluation

## Metrics

Primary metric: exact-match accuracy of the final numeric answer on held-out examples. A prediction is correct only if every digit and the decimal point placement match the target after canonical formatting.

Constraint metrics: tokens per number, model parameter count, and training set size. Lower token count and fewer parameters/training examples indicate better efficiency when accuracy is comparable.

## Baselines and Targets

The paper compares against digit-wise tokenization, subword tokenization, xVal, and fine-tuned pretrained LLMs. The headline 6-digit decimal addition result reports 99% exact-match accuracy with 6,400 training examples using one token per number; digit-wise and subword baselines require substantially more examples and more tokens per number to reach similar accuracy.

## Evaluation Protocol

Generate arithmetic expressions with uniformly sampled operands under the same task constraints as the paper: addition uses ordered operands to remove duplicates, subtraction is non-negative, and decimal addition uses three digits after the decimal point. Train on the training split, choose checkpoints using validation exact match, and report held-out test exact match. The standard reusable evaluator reads prediction artifacts from `checkpoints/*/predictions.jsonl` and writes `scoring/scores.json`.
