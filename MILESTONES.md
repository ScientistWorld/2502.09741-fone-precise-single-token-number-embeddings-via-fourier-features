# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 22:55] - core_claim
- Validated existing six-digit decimal-addition FoNE result: 0.9942 exact-match accuracy on 5,000 held-out examples with 6,400 training examples.
- Expanded formal scoring references to include Table 1 subtraction and multiplication targets.
- Prepared a continuation job to train the same FoNE implementation on the additional arithmetic tasks.

### [2026-06-12 23:20] - core_claim
- Audited the continuation workspace after milestone reset.
- Confirmed the FoNE implementation contains the paper's actual computational steps and the evaluator remains method-independent.
- Confirmed no completed subtraction or multiplication run artifacts are present yet, so `core_claim_plus` is not restored before another job finishes.

## Stop Justification
- Not stopped; continuing from the validated `core_claim` result toward additional arithmetic tasks.
