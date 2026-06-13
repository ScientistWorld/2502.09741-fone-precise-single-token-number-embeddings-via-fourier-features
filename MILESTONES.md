# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-13 00:08] - secondary_claims
- Audited the packaged FoNE reproduction with subagents and local validation.
- Patched `scripts/run.sh` so the submitted job is self-contained instead of resuming from a gitignored checkpoint.
- Patched the evaluator to fail on missing required artifacts rather than silently omitting formal targets.
- Patched the optional FoNE linear map to project from the compact Fourier vector `2(m+n)` to the model dimension, matching the paper's described alignment option.
- Submitting a regeneration job so the saved scores are produced by the corrected packaged code.

## Stop Justification
- Not stopped. A regeneration job is pending for the corrected packaged code.
