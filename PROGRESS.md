# Progress

## What Works

- Paper analysis completed for the main FoNE algorithm and experiment settings.
- Implemented procedural arithmetic data generation for decimal addition and related tasks.
- Implemented the FoNE computation: single `[NUM]` token replacement, Fourier number embedding added to token embeddings, and Fourier digit loss/decoding.
- Implemented a digit-wise Transformer baseline and a method-agnostic evaluator.
- First compute-node smoke job ran successfully through training, prediction writing, and scoring.

## Results

- Smoke job on 2,048 training examples and 1,000 test examples: FoNE exact-match accuracy 0.0; digit-wise exact-match accuracy 0.0. This establishes execution only, not the core claim.
- Larger 6-digit decimal-addition job on 6,400 training examples and 5,000 test examples completed successfully but did not establish the core claim: FoNE exact-match accuracy 0.0, digit accuracy 0.327; digit-wise baseline exact-match accuracy 0.0, digit accuracy 0.315.
- FoNE retry with paper-order output digits and 260 epochs completed successfully but still did not establish the core claim: exact-match accuracy 0.0 and digit accuracy 0.368 on 5,000 test examples.

## Remaining

- Retry the 6-digit decimal addition setting with FoNE digit loss applied directly to the first hidden-state coordinate pairs, matching Algorithm 2 in the paper.
- Add more tasks, especially integer addition/subtraction/multiplication, if budget remains.

## Issues

- The first run was too small to produce exact matches. Added digit-level diagnostics and prepared a larger run.
- The second run learned partial digit structure but no full answers. Inspection showed the reproduction was training answer digits in normal reading order, while FoNE's Fourier decoding in the paper enumerates fractional low-order digits first and integer digits from ones upward. This is now fixed in `data/arithmetic.py`.
- The third run improved digit accuracy but still produced no test exact matches. Re-reading Section 3.2 showed the paper computes FoNE digit loss on pairs of dimensions from the model's last hidden state, not through a learned output projection. The method implementation now decodes directly from hidden-state coordinate pairs.

## Deviations from Paper

- The first job used a smaller Transformer and fewer training/test examples than the paper's 37.55M-parameter, 720k/80k/200k split. This was a smoke test to verify the actual algorithm before scaling.
- The active job keeps the paper's 6,400-example data-efficiency setting for FoNE but still uses a reduced 5,000-example test set for turnaround.
