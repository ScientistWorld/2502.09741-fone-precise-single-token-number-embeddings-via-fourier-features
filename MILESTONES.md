# Reproduction Milestones

**Current: majority**

## Progress Log

### [2026-06-18 22:07] - majority
- Final verification pass completed.
- Confirmed `python validate.py --compare`, standalone formal evaluation, and train/test slice evaluation all pass from saved artifacts.
- Reviewed method-agnostic documents, scoring coefficients, reference values, download portability, and generated-file hygiene.
- No critical issues found; the remaining limitation is breadth of paper coverage rather than gym correctness.

### [2026-06-18 22:05] - majority
- Ran a continuation audit with two parallel subagents plus local validation.
- Confirmed the implementation still passes `python validate.py --compare`, and `eval/` remains method-agnostic.
- Confirmed `method/fone.py` implements the FoNE computation used for the scored arithmetic experiments: `[NUM]` replacement, decimal-period Fourier features, embedding addition, and Fourier digit loss/decoding.
- Scope note: `majority` is claimed for the central FoNE arithmetic result groups now scored on paper-scale held-out slices, not for the full paper baseline matrix or appendix ablations.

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

### [2026-06-18 21:11] - secondary_claims
- The paper-scale regeneration job timed out during multiplication continuation, but completed decimal addition on 200,000 held-out examples, subtraction on 200,000 held-out examples, multiplication on 100,000 held-out examples, and a same-data digit-wise decimal-addition baseline.
- Refreshed `scoring/scores.json` from complete artifacts so it no longer reports stale 5,000-example results.
- Patched `scripts/reproduce.sh` to preserve complete artifacts, verify prediction counts before skipping, pre-score completed artifacts, and resume the interrupted multiplication continuation from its partial checkpoint.

### [2026-06-18 21:29] - majority
- Completed the interrupted multiplication continuation and refreshed `scoring/scores.json`.
- Final formal scores reproduce FoNE on all three scored paper experiment groups: decimal addition, subtraction, and multiplication, with 200,000/200,000/100,000 held-out examples respectively.
- Validation passed with clean method/eval separation and artifact-based scoring. The small digit-wise baseline artifact is diagnostic only and is excluded from formal `scores.json` because it does not match the paper baseline's training budget.

## Stop Justification
- Completed at milestone `majority`: the packaged gym reproduces the core FoNE claim and the main additional arithmetic FoNE claims with constraint metrics. Remaining paper coverage would require broader baseline and ablation runs rather than fixes to the implemented method or evaluator.
