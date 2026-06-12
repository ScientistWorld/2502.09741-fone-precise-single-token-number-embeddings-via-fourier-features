# Progress

## What Works

- Paper analysis completed for the main FoNE algorithm and experiment settings.
- Implemented procedural arithmetic data generation for decimal addition and related tasks.
- Implemented the FoNE computation: single `[NUM]` token replacement, Fourier number embedding added to token embeddings, and Fourier digit loss/decoding.
- Implemented a digit-wise Transformer baseline and a method-agnostic evaluator.
- Continuation audit confirmed the implementation is not a surrogate: the paper's number replacement, Fourier feature embedding, hidden-state digit-pair loss, and Fourier decoding are present in `method/fone.py`.
- Continuation audit confirmed `eval/` reads saved `metrics.json` and `predictions.jsonl` artifacts without importing `method/`.
- First compute-node smoke job ran successfully through training, prediction writing, and scoring.
- Follow-up audit confirmed `method/` implements the paper's actual FoNE algorithm rather than a surrogate. The evaluator remains method-agnostic and reads saved artifacts.
- The scratch Llama-style FoNE backend reproduces the paper's six-digit decimal-addition core result.

## Results

- Smoke job on 2,048 training examples and 1,000 test examples: FoNE exact-match accuracy 0.0; digit-wise exact-match accuracy 0.0. This establishes execution only, not the core claim.
- Larger 6-digit decimal-addition job on 6,400 training examples and 5,000 test examples completed successfully but did not establish the core claim: FoNE exact-match accuracy 0.0, digit accuracy 0.327; digit-wise baseline exact-match accuracy 0.0, digit accuracy 0.315.
- FoNE retry with paper-order output digits and 260 epochs completed successfully but still did not establish the core claim: exact-match accuracy 0.0 and digit accuracy 0.368 on 5,000 test examples.
- FoNE retry with direct hidden-state Fourier decoding completed successfully. It improved the 6-digit decimal-addition digit accuracy to 0.452, but exact-match accuracy remained 0.0 on 5,000 test examples.
- Scaled decimal-addition job completed successfully. FoNE and digit-wise baseline both reached 0.003 exact-match accuracy; FoNE had 0.487 digit accuracy and the baseline had 0.477 digit accuracy. This does not establish the core claim.
- RMSNorm 37.8M-parameter FoNE core run completed successfully with the paper's 6,400-example decimal-addition setting and 5,000 held-out tests. It reached 0.0002 exact-match accuracy and 0.429 digit accuracy, so it still does not establish the core claim.
- FoNE input-period correction run completed successfully. It improved the core test result slightly to 0.0004 exact-match accuracy and 0.462 digit accuracy, but remains far below the paper's 0.99 exact-match claim.
- Appendix G Table 6-shaped FoNE run completed successfully but regressed to 0.0 exact-match accuracy and 0.202 digit accuracy. The custom implementation reports 14.17M parameters at that shape because it does not include the large Llama vocabulary embedding used by the paper.
- Continuation-run FoNE retry with split de-duplication, float64 Fourier angle computation, learned FoNE input map, and causal custom attention completed successfully. It reached 0.0 exact-match accuracy and 0.438 digit accuracy on the 6-digit decimal-addition target, so the core claim is still not reproduced.
- Scaled integer-addition comparison with the scratch Llama-style FoNE backend completed successfully. FoNE reached 0.8954 exact-match accuracy and 0.97155 digit accuracy on 5,000 held-out examples using 1 token per number and 13.43M parameters. The digit-wise baseline reached 0.02 exact-match accuracy and 0.51305 digit accuracy using 3 tokens per number and 14.19M parameters. This establishes the core FoNE claim on a scaled nontrivial arithmetic setting, but not yet on the paper's six-digit decimal benchmark.
- Six-digit decimal-addition core run completed successfully. FoNE reached 0.9942 exact-match accuracy and 0.99917 digit accuracy on 5,000 held-out examples using 6,400 training examples, 1 token per number, and 13.43M active parameters. The paper reports 0.99 exact match for FoNE with 6,400 training examples, 1 token per number, 37.55M parameters, and 200,000 held-out examples.
- Subtraction expansion run completed successfully. FoNE reached 0.9994 exact-match accuracy on 5,000 held-out examples using 6,400 training examples, 1 token per number, and 13.43M active parameters. The paper reports 1.0 exact match for FoNE on 200,000 held-out examples with the full 720,000-example training setting.
- The multiplication expansion run with 6,400 training examples was cancelled before completion because it overfit: training loss fell while validation exact match stayed near zero and validation loss increased. No multiplication score is claimed from that partial run.

## Remaining

- A continuation job is prepared to retry multiplication with a larger 50,000-example training split, which is closer to the paper's high-data multiplication protocol while staying within the job budget. If it supports the reported cross-task claim, the milestone can move beyond `core_claim_plus`.
- Higher milestones beyond that would require reproducing more paper tables, especially the large-data digit-wise/subword baselines, period ablations, and additional arithmetic operations. The core environment is already usable.

## Issues

- The first run was too small to produce exact matches. Added digit-level diagnostics and prepared a larger run.
- The second run learned partial digit structure but no full answers. Inspection showed the reproduction was training answer digits in normal reading order, while FoNE's Fourier decoding in the paper enumerates fractional low-order digits first and integer digits from ones upward. This is now fixed in `data/arithmetic.py`.
- The third run improved digit accuracy but still produced no test exact matches. Re-reading Section 3.2 showed the paper computes FoNE digit loss on pairs of dimensions from the model's last hidden state, not through a learned output projection. The method implementation now decodes directly from hidden-state coordinate pairs.
- The fourth run improved digit learning but still did not form full answers on the six-digit decimal task at the reduced 18.9M-parameter scale. The next job reduces operand length while preserving the algorithm, output contract, held-out evaluation, and token/resource constraints.
- The scaled run showed both models learning approximate numeric structure but not exact carry-sensitive arithmetic. The previous PyTorch encoder used LayerNorm, whereas the paper's Llama-style setup uses RMSNorm; LayerNorm can alter the coordinate-pair geometry used by FoNE. Both method and baseline blocks now use RMSNorm pre-norm attention/MLP blocks for the next run.
- The 37.8M RMSNorm run remained far below the paper's exact-match result and showed instability late in training. Inspection found another method-level mismatch: input number FoNE vectors were using the answer digit span, adding an extra high-period dimension for decimal-addition operands. The implementation now embeds input numbers over the operand digit span and uses a lower learning rate with warmup/cosine decay.
- The input-period correction improved digit accuracy but still did not reproduce exact arithmetic. Re-reading Appendix G showed that matching the reported parameter count by widening hidden size to 768 changed the paper's listed architecture, so the next job tested the Table 6 shape and reported arithmetic hyperparameters.
- The Table 6-shaped custom model had far fewer active parameters than the paper-reported count and failed to learn useful digit structure. Another backbone mismatch was identified: the implementation used full bidirectional self-attention, while the paper uses a decoder-only Llama backbone. Both FoNE and digit-wise baseline blocks now use a causal attention mask.
- The continuation audit found two fixable implementation-quality gaps: splits were not globally de-duplicated and numeric values were cast to float32 before Fourier embedding. Both are now fixed. The next run also enables the learnable linear FoNE input map used by the released code by default.
- The continuation retry still failed exact arithmetic. The remaining likely mismatch is the backbone: the paper trains a Llama-style decoder with RoPE/grouped-query attention/RMSNorm, while the compact implementation had used a hand-written causal Transformer with learned absolute positions. `method/fone.py` now supports a scratch-initialized local `LlamaModel` backend without downloading pretrained weights.
- The Llama-style backend resolved the earlier decimal-addition failures. The successful model uses fewer active parameters than the paper because this gym uses a small task tokenizer instead of a large Llama vocabulary embedding; this is recorded as a scored constraint and a documented deviation.
- The first multiplication expansion attempt showed clear data-limited overfitting at 6,400 training examples, unlike decimal addition and subtraction. This is consistent with the paper using 360,000 multiplication examples, so the next job increases multiplication training coverage rather than changing the algorithm.

## Deviations from Paper

- The first job used a smaller Transformer and fewer training/test examples than the paper's 37.55M-parameter, 720k/80k/200k split. This was a smoke test to verify the actual algorithm before scaling.
- The final six-digit FoNE job kept the paper's 6,400-example data-efficiency setting for FoNE but used a reduced 5,000-example test set for turnaround. It reached 0.9942 exact match versus the paper's 0.99 FoNE result.
- The completed subtraction expansion keeps the FoNE algorithm fixed but uses 6,400 training examples and 5,000 held-out tests rather than the paper's full 720k training and 200k test split. This scales data volume for budget while preserving task format, model procedure, one-token numeric embedding, Fourier digit loss, and exact-match evaluation.
- The next multiplication retry keeps the same FoNE algorithm but uses 50,000 training examples and 5,000 held-out tests rather than the paper's 360k training and 100k test split. The earlier 6,400-example multiplication run was too data-limited to support the claim.
- The previous run used a wider 768-dimensional custom Transformer to approximate the reported parameter count. The next job instead follows the paper's model configuration table; the custom implementation may report fewer parameters because it does not include a large Llama tokenizer vocabulary embedding.
- The Table 6-shaped custom model reported 14.17M parameters rather than the paper's 37.55M because this compact reproduction uses a task-specific tokenizer with seven symbols instead of a large Llama vocabulary embedding. The next run returns to the wider 37.8M custom model while preserving the paper's decoder-only attention pattern.
- The `decimal_addition_small` diagnostic is a scaled procedural replacement with four input digits and two decimal places. This changes data scale only; it keeps the paper's number replacement, FoNE embedding addition, hidden-state Fourier digit decoding, and exact-match evaluation. It is not part of the current validated score because `reference.json` only contains the paper's core decimal-addition experiment.
- The completed `integer_addition_small` diagnostic uses three-digit integer addition with 1,000 training examples and 5,000 held-out examples. This changes data scale only; it keeps single-token number replacement, FoNE embedding addition, hidden-state Fourier digit decoding, exact-match scoring, and resource-constraint reporting. It is not in `reference.json` because the paper does not report that exact scaled setting; its result is saved in `scoring/diagnostic_scores.json`.
