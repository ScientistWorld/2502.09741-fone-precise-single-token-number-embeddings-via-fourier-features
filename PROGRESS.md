# Progress

## What Works

- Paper analysis completed for the main FoNE algorithm and experiment settings.
- Implemented procedural arithmetic data generation for decimal addition and related tasks.
- Implemented the FoNE computation: single `[NUM]` token replacement, Fourier number embedding added to token embeddings, and Fourier digit loss/decoding.
- Implemented a digit-wise Transformer baseline and a method-agnostic evaluator.
- First compute-node smoke job ran successfully through training, prediction writing, and scoring.

## Results

- Smoke job on 2,048 training examples and 1,000 test examples: FoNE exact-match accuracy 0.0; digit-wise exact-match accuracy 0.0. This establishes execution only, not the core claim.

## Remaining

- Scale training data/epochs/model size toward the core 6-digit decimal addition claim.
- Add more tasks, especially integer addition/subtraction/multiplication, if budget remains.

## Issues

- The first run was too small to produce exact matches. Added digit-level diagnostics and prepared a larger run.

## Deviations from Paper

- The first job used a smaller Transformer and fewer training/test examples than the paper's 37.55M-parameter, 720k/80k/200k split. This was a smoke test to verify the actual algorithm before scaling.
- The next job keeps the paper's 6,400-example data-efficiency setting for FoNE but still uses a reduced 5,000-example test set for turnaround.
