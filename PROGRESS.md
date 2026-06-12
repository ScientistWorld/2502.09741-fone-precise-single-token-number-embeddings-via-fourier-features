# Progress

## What Works

- Paper analysis completed for the main FoNE algorithm and experiment settings.
- Implemented procedural arithmetic data generation for decimal addition and related tasks.
- Implemented the FoNE computation: single `[NUM]` token replacement, Fourier number embedding added to token embeddings, and Fourier digit loss/decoding.
- Implemented a digit-wise Transformer baseline and a method-agnostic evaluator.

## Results

- No completed compute-node results yet. The first submitted job is a small decimal-addition smoke experiment comparing FoNE and digit-wise tokenization.

## Remaining

- Run the smoke experiment on a compute node and inspect `scoring/scores.json`.
- If the method runs, scale training data/epochs toward the core 6-digit decimal addition claim.
- Add more tasks, especially integer addition/subtraction/multiplication, if budget remains.

## Issues

- The login node does not have PyTorch installed; execution testing is deferred to the container job.

## Deviations from Paper

- The first job uses a smaller Transformer and fewer training/test examples than the paper's 37.55M-parameter, 720k/80k/200k split. This is a smoke test to verify the actual algorithm before scaling.
