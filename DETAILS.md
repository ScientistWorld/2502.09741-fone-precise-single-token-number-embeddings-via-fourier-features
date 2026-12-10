# Overview

- **Paper ID:** 2502.09741
- **Title:** FoNE: Precise Single-Token Number Embeddings via Fourier Features
- **Domain:** Numerical reasoning / language models
- **TL;DR:** FoNE represents each number as one token augmented by Fourier features, improving arithmetic accuracy and token efficiency.

## Short Summary

Large language models often split numbers into several tokens, which makes exact arithmetic difficult and inefficient. FoNE replaces each number with a single numeric token and adds sinusoidal features that encode decimal residues. The model decodes answers digit by digit from Fourier-coordinate pairs in the hidden state. The paper reports that this representation reaches high or perfect exact-match accuracy on arithmetic tasks with fewer tokens and much less data than standard tokenization baselines.

## Key Results

- On 6-digit decimal addition, the paper reports 99% accuracy with 6,400 examples using one token per number.
- The paper reports perfect accuracy on several arithmetic tasks and strong gains over xVal, digit-wise, and subword baselines in data efficiency.
- Ablations show decimal-period Fourier features preserve digit information better than incomplete periods or direct digit-value embeddings.

---

# Problem Definition

## Research Question

Can a language model represent and manipulate multi-digit numbers accurately and efficiently in next-token style numerical tasks, without requiring many tokens per number or excessive training data?

## Why It Matters

Reliable number handling is a prerequisite for arithmetic, quantitative reasoning, table understanding, and scientific or financial language tasks. Tokenizing numbers into many pieces makes these tasks harder and less efficient.

## Success Criteria

A successful system should produce exact numeric answers on held-out arithmetic expressions, learn from relatively small training sets, and keep the number of tokens per numeric value low.

---

# Paper's Method

## Key Contribution

The paper introduces Fourier Number Embedding (FoNE), a single-token representation for numerical values based on sinusoidal features at decimal periods.

## Approach

All numbers in an input string are extracted and replaced by a `[NUM]` token. The token embedding for each `[NUM]` position is augmented with pairs of cosine and sine values, where each pair encodes the number modulo a decimal period. A Transformer processes the resulting sequence. For numeric outputs, the final hidden state is split into coordinate pairs; each pair is compared against circular embeddings of digits 0 through 9, and cross-entropy over digits gives the training loss.

## Main Claims

Primary claim: a Transformer using FoNE learns arithmetic tasks with high exact-match accuracy while using one token per number and far fewer training examples than digit-wise or subword tokenization. Secondary claims include improved parameter efficiency, faster training/inference through shorter sequences, successful use across addition/subtraction/multiplication, and ablations showing that decimal-period Fourier features are necessary.

---

# Evaluation

## Metrics

Primary metric: exact-match accuracy of the final numeric answer on held-out examples. A prediction is correct only if every digit and the decimal point placement match the target after canonical formatting.

Constraint metrics: tokens per number, model parameter count, and training set size. Lower token count and fewer parameters/training examples indicate better efficiency when accuracy is comparable.

## Baselines and Targets

The paper compares against digit-wise tokenization, subword tokenization, xVal, and fine-tuned pretrained LLMs. The headline 6-digit decimal addition result reports 99% exact-match accuracy with 6,400 training examples using one token per number; digit-wise and subword baselines require substantially more examples and more tokens per number to reach similar accuracy.

## Evaluation Protocol

Generate arithmetic expressions with uniformly sampled operands under the same task constraints as the paper: addition uses ordered operands to remove duplicates, subtraction is non-negative, and decimal addition uses three digits after the decimal point. Train on the training split, choose checkpoints using validation exact match, and report held-out test exact match. The standard reusable evaluator reads prediction artifacts from `checkpoints/*/predictions.jsonl` and writes `scoring/scores.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 39m | **GPU**: 1.9h
- **Jobs**: 9 total (9 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 17:30] - none

- Read the paper markdown, including method, evaluation, and appendix settings.
- Implemented the FoNE algorithm, digit-wise baseline, data generator, evaluator, scripts, and scoring reference.
- Prepared first compute-node smoke job; milestone remains `none` until the job finishes successfully.

### [2026-06-12 17:42] - method_runs

- First GPU smoke job completed with exit code 0.
- The implemented FoNE pipeline trained end-to-end, wrote predictions, and was evaluated through `scripts/evaluate.sh`.
- Exact-match accuracy was 0 for the deliberately tiny 2,048-example/12-epoch run, so this does not support the core claim yet.

### [2026-06-12 18:04] - method_runs

- Larger 6-digit decimal-addition run completed with exit code 0.
- FoNE reached 0.327 digit accuracy but 0 exact-match accuracy on 5,000 test examples; digit-wise baseline reached 0.315 digit accuracy and 0 exact-match accuracy.
- This remains `method_runs`; the run exposed a label-order mismatch with the paper's Fourier decoding order, which has been fixed for the next job.

### [2026-06-12 18:44] - method_runs

- FoNE retry with paper-order labels and 260 epochs completed with exit code 0.
- The corrected label order improved FoNE to 0.368 digit accuracy, but exact-match accuracy remained 0.0 on 5,000 test examples.
- This remains `method_runs`; re-reading the paper identified that FoNE should decode directly from hidden-state coordinate pairs rather than through a learned output projection, and that implementation mismatch has been fixed for the next job.

### [2026-06-12 18:52] - method_runs

- FoNE retry with direct hidden-state Fourier decoding completed with exit code 0.
- The corrected decoder improved FoNE to 0.452 digit accuracy on 5,000 six-digit decimal-addition test examples, but exact-match accuracy remained 0.0.
- This remains `method_runs`; the next job uses the same method on a shorter nontrivial decimal-addition setting with a digit-wise baseline to test the core representation claim at feasible scale.

### [2026-06-12 19:08] - method_runs

- Scaled decimal-addition job completed with exit code 0.
- FoNE and digit-wise baseline both reached 0.003 exact-match accuracy on 5,000 held-out examples, with digit accuracies of 0.487 and 0.477 respectively.
- This remains `method_runs`; the next job replaces LayerNorm Transformer blocks with RMSNorm pre-norm blocks and returns to the paper's 6-digit decimal-addition target with a larger model close to the reported parameter count.

### [2026-06-12 19:21] - method_runs

- RMSNorm 37.8M-parameter FoNE core run completed with exit code 0.
- The run used the paper's 6,400-example decimal-addition setting and reached 0.0002 exact-match accuracy and 0.429 digit accuracy on 5,000 held-out examples.
- This remains `method_runs`; the next job fixes the input FoNE period span to use operand digits instead of answer digits, and uses a lower scheduled learning rate to avoid the observed loss spikes.

### [2026-06-12 19:40] - method_runs

- FoNE input-period correction run completed with exit code 0.
- The run improved the core test result to 0.0004 exact-match accuracy and 0.462 digit accuracy on 5,000 held-out examples.
- This remains `method_runs`; the next job switches from a widened 768-dimensional proxy to the Appendix G Table 6 model shape and reported arithmetic hyperparameters.

### [2026-06-12 19:47] - method_runs

- Appendix G Table 6-shaped FoNE run completed with exit code 0.
- The run regressed to 0.0 exact-match accuracy and 0.202 digit accuracy on 5,000 held-out examples.
- This remains `method_runs`; the next job fixes the remaining backbone mismatch by using decoder-only causal attention and returns to the best-performing wider custom configuration.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 46m | **GPU**: 0.8h
- **Jobs**: 12 total (12 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 17:30] - none

- Read the paper markdown, including method, evaluation, and appendix settings.
- Implemented the FoNE algorithm, digit-wise baseline, data generator, evaluator, scripts, and scoring reference.
- Prepared first compute-node smoke job; milestone remains `none` until the job finishes successfully.

### [2026-06-12 17:42] - method_runs

- First GPU smoke job completed with exit code 0.
- The implemented FoNE pipeline trained end-to-end, wrote predictions, and was evaluated through `scripts/evaluate.sh`.
- Exact-match accuracy was 0 for the deliberately tiny 2,048-example/12-epoch run, so this does not support the core claim yet.

### [2026-06-12 18:04] - method_runs

- Larger 6-digit decimal-addition run completed with exit code 0.
- FoNE reached 0.327 digit accuracy but 0 exact-match accuracy on 5,000 test examples; digit-wise baseline reached 0.315 digit accuracy and 0 exact-match accuracy.
- This remains `method_runs`; the run exposed a label-order mismatch with the paper's Fourier decoding order, which has been fixed for the next job.

### [2026-06-12 18:44] - method_runs

- FoNE retry with paper-order labels and 260 epochs completed with exit code 0.
- The corrected label order improved FoNE to 0.368 digit accuracy, but exact-match accuracy remained 0.0 on 5,000 test examples.
- This remains `method_runs`; re-reading the paper identified that FoNE should decode directly from hidden-state coordinate pairs rather than through a learned output projection, and that implementation mismatch has been fixed for the next job.

### [2026-06-12 18:52] - method_runs

- FoNE retry with direct hidden-state Fourier decoding completed with exit code 0.
- The corrected decoder improved FoNE to 0.452 digit accuracy on 5,000 six-digit decimal-addition test examples, but exact-match accuracy remained 0.0.
- This remains `method_runs`; the next job uses the same method on a shorter nontrivial decimal-addition setting with a digit-wise baseline to test the core representation claim at feasible scale.

### [2026-06-12 19:08] - method_runs

- Scaled decimal-addition job completed with exit code 0.
- FoNE and digit-wise baseline both reached 0.003 exact-match accuracy on 5,000 held-out examples, with digit accuracies of 0.487 and 0.477 respectively.
- This remains `method_runs`; the next job replaces LayerNorm Transformer blocks with RMSNorm pre-norm blocks and returns to the paper's 6-digit decimal-addition target with a larger model close to the reported parameter count.

### [2026-06-12 19:21] - method_runs

- RMSNorm 37.8M-parameter FoNE core run completed with exit code 0.
- The run used the paper's 6,400-example decimal-addition setting and reached 0.0002 exact-match accuracy and 0.429 digit accuracy on 5,000 held-out examples.
- This remains `method_runs`; the next job fixes the input FoNE period span to use operand digits instead of answer digits, and uses a lower scheduled learning rate to avoid the observed loss spikes.

### [2026-06-12 19:40] - method_runs

- FoNE input-period correction run completed with exit code 0.
- The run improved the core test result to 0.0004 exact-match accuracy and 0.462 digit accuracy on 5,000 held-out examples.
- This remains `method_runs`; the next job switches from a widened 768-dimensional proxy to the Appendix G Table 6 model shape and reported arithmetic hyperparameters.

### [2026-06-12 19:47] - method_runs

- Appendix G Table 6-shaped FoNE run completed with exit code 0.
- The run regressed to 0.0 exact-match accuracy and 0.202 digit accuracy on 5,000 held-out examples.
- This remains `method_runs`; the next job fixes the remaining backbone mismatch by using decoder-only causal attention and returns to the best-performing wider custom configuration.

### [2026-06-12 21:22] - none

- Continuation audit after milestone reset confirmed the implementation is the actual FoNE computation, not a surrogate, but current scores do not support the core claim.
- Fixed split de-duplication, preserved float64 numeric values for Fourier angle computation, and enabled the paper's optional learned FoNE input projection for the next run.

### [2026-06-12 21:49] - none

- Continuation retry completed with exit code 0 but reached 0.0 exact-match accuracy and 0.438 digit accuracy on the 6-digit decimal-addition target.
- Added a scratch-initialized Llama-style decoder backend for FoNE and prepared a scaled integer-addition comparison against the digit-wise baseline.

### [2026-06-12 22:04] - core_claim

- Scaled integer-addition comparison completed with exit code 0.
- FoNE with single-token number replacement, Fourier number embeddings, hidden-state Fourier digit decoding, learned input projection, and a scratch Llama-style decoder reached 0.8954 exact-match accuracy on 5,000 held-out examples.
- The digit-wise Transformer baseline reached 0.02 exact-match accuracy on the same split while using 3 tokens per number versus FoNE's 1 token per number, supporting the paper's central efficiency claim on a scaled nontrivial setting.

### [2026-06-12 22:31] - core_claim_plus

- Six-digit decimal-addition run completed with exit code 0 using the Llama-style FoNE backend.
- FoNE reached 0.9942 exact-match accuracy and 0.99917 digit accuracy on 5,000 held-out examples after training on 6,400 examples, matching the paper's core 0.99 exact-match claim at reduced test-set scale.
- The same implementation also has the scaled integer-addition diagnostic, so the core claim is reproduced on the paper's main task plus an additional arithmetic setting.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `majority` | **Status**: done
- **Working time**: 12m | **GPU**: 0.9h
- **Jobs**: 16 total (15 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 21m | **GPU**: 0.0h
- **Jobs**: 16 total (15 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 00:08] - secondary_claims
- Audited the packaged FoNE reproduction with subagents and local validation.
- Patched `scripts/run.sh` so the submitted job is self-contained instead of resuming from a gitignored checkpoint.
- Patched the evaluator to fail on missing required artifacts rather than silently omitting formal targets.
- Patched the optional FoNE linear map to project from the compact Fourier vector `2(m+n)` to the model dimension, matching the paper's described alignment option.
- Submitting a regeneration job so the saved scores are produced by the corrected packaged code.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 31m | **GPU**: 0.0h
- **Jobs**: 16 total (15 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 00:08] - secondary_claims
- Audited the packaged FoNE reproduction with subagents and local validation.
- Patched `scripts/run.sh` so the submitted job is self-contained instead of resuming from a gitignored checkpoint.
- Patched the evaluator to fail on missing required artifacts rather than silently omitting formal targets.
- Patched the optional FoNE linear map to project from the compact Fourier vector `2(m+n)` to the model dimension, matching the paper's described alignment option.
- Submitting a regeneration job so the saved scores are produced by the corrected packaged code.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 16 total (15 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 00:08] - secondary_claims
- Audited the packaged FoNE reproduction with subagents and local validation.
- Patched `scripts/run.sh` so the submitted job is self-contained instead of resuming from a gitignored checkpoint.
- Patched the evaluator to fail on missing required artifacts rather than silently omitting formal targets.
- Patched the optional FoNE linear map to project from the compact Fourier vector `2(m+n)` to the model dimension, matching the paper's described alignment option.
- Submitting a regeneration job so the saved scores are produced by the corrected packaged code.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `majority` | **Status**: done
- **Working time**: 18m | **GPU**: 1.8h
- **Jobs**: 18 total (16 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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
- Validation passed with clean method/eval separation and artifact-based scoring.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 18 total (16 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 18 total (16 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 21 total (18 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 21 total (18 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 21 total (18 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 21 total (18 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 29m | **GPU**: 3.2h
- **Jobs**: 25 total (20 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: majority**

## Stop Justification
- Completed at milestone `majority`.
