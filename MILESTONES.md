# Reproduction Milestones

**Current: core_claim_plus**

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

## Stop Justification
- Not stopped; continuing from the validated `core_claim_plus` result toward the multiplication Table 1 setting.
