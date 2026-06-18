# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-13 00:08] - secondary_claims
- Audited the packaged FoNE reproduction with subagents and local validation.
- Patched `scripts/run.sh` so the submitted job is self-contained instead of resuming from a gitignored checkpoint.
- Patched the evaluator to fail on missing required artifacts rather than silently omitting formal targets.
- Patched the optional FoNE linear map to project from the compact Fourier vector `2(m+n)` to the model dimension, matching the paper's described alignment option.
- Submitting a regeneration job so the saved scores are produced by the corrected packaged code.

### [2026-06-18 19:30] - secondary_claims
- Re-audited the existing packaged reproduction with parallel subagents.
- Confirmed the saved scores support the core decimal-addition claim plus subtraction and multiplication secondary claims.
- Fixed the fresh-run FoNE linear-map input dimension for decimal operands and fixed `scripts/baseline.sh` scoring when no FoNE artifact is requested.
- Submitting a fresh packaged regeneration job from `scripts/reproduce.sh`.

### [2026-06-18 20:05] - secondary_claims
- Continuation audit confirmed `method/fone.py` implements the actual FoNE embedding and Fourier digit loss rather than a surrogate.
- Identified remaining experiment-scope gaps: reduced held-out sizes and no reproduced baseline rows in the formal regeneration script.
- Updated `scripts/reproduce.sh` to use paper-scale held-out sizes for formal FoNE targets and to train/evaluate a digit-wise decimal-addition baseline.

## Stop Justification
- Completed at milestone `secondary_claims`.
