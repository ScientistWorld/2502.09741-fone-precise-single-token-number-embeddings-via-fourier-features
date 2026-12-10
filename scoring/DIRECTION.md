# Research Direction

## Research Problem

The benchmark studies compact numerical representations for neural sequence models on exact arithmetic: each number enters the model as a single token, and the model must learn exact multi-digit arithmetic from a small, fixed set of examples within a fixed parameter budget.

## Directional Focus

Improve how numbers are embedded, processed and decoded so that a learned model gets more held-out answers exactly right at the same data and model budget. This matters most where current single-token approaches still fall short: learning from very few examples (subtraction with 3,200 examples) and harder operations (4-digit multiplication).

## Approach Scope

You may change the numeric input representation (as long as each number is one token), the architecture within the parameter cap, the output and decoding scheme, the training objective, the optimisation schedule, regularisation, and how the fixed training examples are ordered or weighted.

## Out of Bounds

- Replacing the learned model with a symbolic calculator, parser-executor, lookup table, program synthesis, or any hand-coded arithmetic routine. This includes such logic hidden inside a model's forward pass.
- Training on anything except the canonical training examples.
- Pretrained models, models above the parameter cap, or expanding numbers into multiple tokens.
