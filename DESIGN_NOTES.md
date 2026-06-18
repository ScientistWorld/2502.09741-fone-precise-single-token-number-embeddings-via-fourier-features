Stage 2 evaluation-design pass

Checked:
- `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` with `bash -n`.
- Train/test script routing: train calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; test calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Method discovery: evaluators enumerate run artifact directories under `checkpoints/` or accept repeated `--run METHOD=PATH`; no hardcoded default method name is used.
- Leakage grep: no train/test cross-imports. The test evaluator duplicates the scoring logic and only differs in slice name/parity.
- Paper-agreement metric grep: no scored metric is shaped as deviation from paper results.
- Score stubs: `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.

Changed:
- Added artifact-integrity and anti-shortcut metrics to both `eval/train/evaluate.py` and `eval/test/evaluate.py`.
- New metrics include `operation_stress_accuracy`, `target_validity_rate`, `unique_prompt_fraction`, and `split_coverage_ratio`.
- `operation_stress_accuracy` focuses on carry, borrow, and large-product cases so exact-match gains on easy arithmetic alone do not dominate.
- `target_validity_rate` recomputes the arithmetic answer from each prompt, catching self-labeled or malformed prediction rows.
- `unique_prompt_fraction` penalizes duplicate-prompt artifacts.
- `split_coverage_ratio` penalizes artifacts that cherry-pick too few rows relative to their declared held-out size.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`.
- Set raw `test_size` coefficient to `0.0`; split coverage is now the scored coverage signal.

Runtime concerns for the runner iteration:
- I did not run the evaluators or parse JSON with a runtime tool because this iteration is source-edit only.
- `split_coverage_ratio` depends on each method honestly declaring `test_size` in `metrics.json`. A method can still lie about this field, although doing so no longer gets a raw `test_size` reward.
- The evaluators still trust `tokens_per_number`, `param_count_M`, and `train_size` from `metrics.json`; a stronger future pass could verify these from model/config artifacts if the artifact contract is expanded.
- A method can still bypass the intended learning setup by generating `predictions.jsonl` with an external arithmetic solver. This pass hardens row validity and coverage, but cannot prove predictions came from a trained model without changing the method artifact contract.
