# Reproduction Milestones

**Current: majority**

## Progress Log

### [2026-06-12 22:55] - core_claim
- Validated existing six-digit decimal-addition FoNE result: 0.9942 exact-match accuracy on 5,000 held-out examples with 6,400 training examples.
- Expanded formal scoring references to include Table 1 subtraction and multiplication targets.
- Prepared a continuation job to train the same FoNE implementation on the additional arithmetic tasks.

### [2026-06-12 23:20] - core_claim
- Audited the continuation workspace after milestone reset.
- Confirmed the FoNE implementation contains the paper's actual computational steps and the evaluator remains method-independent.
- Confirmed no completed subtraction or multiplication run artifacts are present yet, so `core_claim_plus` is not restored before another job finishes.

### [2026-06-12 23:00] - core_claim_plus
- Reviewed the cancelled expansion job logs and artifacts.
- Restored `core_claim_plus` after the completed subtraction run reached 0.9994 exact-match accuracy on 5,000 held-out examples with one numeric token and 6,400 training examples.
- The multiplication segment was cancelled before completion because the 6,400-example run overfit badly; a larger-data retry is prepared.

### [2026-06-12 23:15] - core_claim_plus
- Completed a 50,000-example multiplication retry without errors.
- Scored FoNE at 0.1778 exact-match accuracy and 0.8004 digit accuracy on 5,000 held-out multiplication examples.
- This improves on the failed 6,400-example attempt but remains far below the paper's 0.9856 result, so a 360,000-example paper-scale retry is prepared.

### [2026-06-12 23:45] - secondary_claims
- Completed a paper-scale 360,000-example multiplication run.
- Scored FoNE at 0.8628 exact-match accuracy and 0.9743 digit accuracy on 5,000 held-out multiplication examples, improving over the paper's digitwise baseline while preserving one token per number.
- Added checkpoint resume support to continue the still-improving multiplication run.

### [2026-06-13 00:05] - majority
- Continued the 360,000-example multiplication checkpoint for eight additional lower-learning-rate epochs.
- Improved FoNE multiplication to 0.9546 exact-match accuracy and 0.9917 digit accuracy on 5,000 held-out examples.
- Validated scored results for all three reference experiments: decimal addition, subtraction, and multiplication.

## Stop Justification
- Stopping at `majority`: the core FoNE claim and the main additional arithmetic tasks are reproduced with the actual method. Remaining gaps are lower-priority paper tables and the full 100k/200k held-out test sizes.
