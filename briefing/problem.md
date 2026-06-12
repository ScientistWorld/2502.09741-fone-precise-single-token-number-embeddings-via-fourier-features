# Problem Definition

## Research Question

Can a language model represent and manipulate multi-digit numbers accurately and efficiently in next-token style numerical tasks, without requiring many tokens per number or excessive training data?

## Why It Matters

Reliable number handling is a prerequisite for arithmetic, quantitative reasoning, table understanding, and scientific or financial language tasks. Tokenizing numbers into many pieces makes these tasks harder and less efficient.

## Success Criteria

A successful system should produce exact numeric answers on held-out arithmetic expressions, learn from relatively small training sets, and keep the number of tokens per numeric value low.
