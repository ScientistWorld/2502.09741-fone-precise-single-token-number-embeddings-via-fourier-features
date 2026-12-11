# Problem Definition

## Research Question

Can a sequence model represent and manipulate multi-digit numbers accurately and efficiently, receiving each number as a single input token, learning exact arithmetic from a small fixed amount of training data and a fixed model budget?

## Why It Matters

Reliable number handling is a prerequisite for arithmetic, quantitative reasoning, table understanding, and scientific or financial language tasks. Tokenizing numbers into many pieces makes these tasks harder and less efficient, and models that need very large amounts of data to learn exact arithmetic are expensive to train.

## Success Criteria

A successful system produces exact numeric answers on held-out arithmetic expressions it has never seen, for three operations (6-digit decimal addition, 5-digit subtraction, 3-digit multiplication), while training only on the fixed training examples of each task, keeping each model at most 14.6M parameters, and presenting each number to the model as one input token.
