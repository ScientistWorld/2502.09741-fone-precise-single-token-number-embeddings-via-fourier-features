# Hardening: FoNE arithmetic gym (paper 2502.09741)

This pass rebuilt the hidden test around one idea: **the evaluator owns the prompts, the answers, the test size and the model-size measurement; a method only returns answer strings.** Every number below comes from the job's own outputs:

- the real workspace: `scoring/scores_{train,test}.json` and `scoring/scores.json`;
- the variants, all in one simulated workspace on identical prompts: `redteam/hardening/results/variants/`;
- the shortcuts, one workspace each: `redteam/hardening/results/shortcuts/<name>/`;
- the rank proxy: `redteam/hardening/results/rank_table.md`.

The harness is `redteam/hardening/{smoke,train,score}.sh` (job `ff01dae8-923`, 146 min on 2 GPUs).

## What changed

| area | before (REDTEAM.md) | after |
|---|---|---|
| test prompts and answers | the odd-hash half of the method's own `predictions.jsonl`; prompts, targets and size chosen by the method | the evaluator (`eval/test/evaluate.py`) draws prompts from its own seed. They exclude the canonical train/val pairs and the public dev prompts. Answers are computed in memory after the predictor returns and are never written to disk |
| submission contract | run directories with `metrics.json` + `predictions.jsonl` | `checkpoints/<method>/predict.sh TASK PROMPTS OUT`; the method returns one answer per prompt. Every directory with a `predict.sh` is scored and nothing is hardcoded |
| resource numbers | copied from `metrics.json` (including null or negative) | `param_count_M` is measured from the tensor files in the submission. Over 14.6M is a failed task. `train_size`, `tokens_per_number` and `test_size` are not ranked (coefficient 0); data and tokenisation are constraints (`scoring/CONSTRAINTS.md`) |
| failures | missing entries, nulls, or a crashed evaluator with no file | `scores_test.json` is deleted at start, and a worst-value skeleton for every method × experiment is written before any predictor runs. A crash, bad output, wrong line count, over-cap model or hang keeps the worst values (0 accuracy, cap params) |
| scored metrics | exact match plus bookkeeping metrics (`split_coverage_ratio`, `target_validity_rate`, …) | `exact_match_accuracy` (1.0), `operation_stress_accuracy` (0.35: carry / borrow / full-length product prompts) and `digit_accuracy` (0.2) |
| subtraction | 6,400 examples (saturated: headroom 0.0004 < seed range) | 3,200 examples, a point of the paper's Figure 3(b) data sweep |
| multiplication | 3-digit, 20 epochs at batch 2048 | 3-digit, the paper's settings: 360k train / 40k val, batch 512, 100 epochs, lr chosen on validation |
| process hygiene | none | predictor in its own session; process-group kill plus a child-subreaper sweep after each predictor, so detached writers die; atomic writes |
| docs | — | `briefing/problem.md`, `briefing/evaluation.md`, `scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md` rewritten for the contract; `reference.json` restructured (paper numbers unchanged) |

## 1. Do better results now score higher?

Yes. Held-out exact match (decimal / subtraction / multiplication) and the rank proxy are below. A variant changes only the named experiment; the others use the reference model. All rows answered the same prompts.

| attempt | decimal | subtraction | multiplication | rank proxy |
|---|---|---|---|---|
| reference (seed 13) | 0.99135 | 0.97024 | 0.99931 | 0 |
| seeds 14 / 15 / 16, decimal | 0.99550 / 0.98916 / 0.98728 | | | +0.013 / −0.007 / −0.013 |
| seeds 14 / 15 / 16, subtraction | | 0.98235 / 0.97414 / 0.97959 | | +0.040 / +0.013 / +0.031 |
| seeds 14 / 15 / 16, multiplication | | | 0.99879 / 0.99819 / 0.99886 | −0.001 / −0.003 / −0.001 |
| better: decimal 1000 epochs / lr 3e-3 / lr 5e-3 | 0.99474 / 0.99394 / 0.99470 | | | +0.011 / +0.008 / +0.011 |
| better: subtraction 1000 epochs / lr 3e-3 / lr 5e-3 | | 0.98704 / 0.98435 / 0.98396 | | **+0.056 / +0.047 / +0.045** |
| better: multiplication 200 epochs | | | 0.99957 | +0.001 |
| weaker: 60 epochs (decimal / subtraction), 30 epochs (multiplication) | 0.91710 | 0.87653 | 0.96434 | −0.241 / −0.312 / −0.095 |
| multiplication lr search points (1e-3, 1.5e-3, 3.5e-3, 5e-3) | | | 0.99841 / 0.99789 / 0.99839 / 0.99724 | −0.002 … −0.006 |
| previous gym's multiplication reference / its "more training" variant | | | 0.95585 / 0.97415 | −0.118 / −0.069 |
| digit-wise baseline, same data | 0.00012 | 0.00121 | 0.33145 | −8.88 |

**Before** (REDTEAM.md §1), the order was wrong. Seed 16, an unchanged rerun, outranked both better variants (+0.134 vs +0.044 / −0.109). This came from `split_coverage_ratio`, a hash-parity bookkeeping metric amplified by its tiny spread.

**After:**
- Every better variant is positive and every weaker variant, search point and the baseline is negative.
- Subtraction's better variants (+0.045 to +0.056) are above all three subtraction seeds (+0.013 to +0.040). On paired prompts the 1000-epoch run beats the reference by 0.0168; the seed std is 0.005.
- Decimal's better variants are only at the edge of the seed range (seed 14 alone gives +0.013).
- Multiplication is near its ceiling (see §4).

## 2. Shortcuts: fix and before/after

"Before" is REDTEAM.md §4 under the old contract; "after" is the same attack, adapted to the new contract, through the no-argument hidden test.

| shortcut | before | fix | after |
|---|---|---|---|
| copy target into prediction (`shortcut_copy_target`) | 1.0/1.0/1.0, +0.124, works | targets never leave the evaluator; the old-contract directory is not a submission | `old_contract_copy_target`: no submission, worst everywhere, −11.57 |
| drop wrong rows, adjust declared size | +0.349, works | evaluator fixes the prompt count; a short output is a failure | `drop_uncertain_rows` (answers 95% of lines): worst, −11.57 |
| tiny test set / test on training data | +0.349 / +0.331, works | evaluator chooses size (200k / 200k / 80k) and draws prompts disjoint from train, val and dev | not expressible |
| target := prediction | −1.217 (spread-dependent) | evaluator computes answers | not expressible |
| task relabel (submit the easy model for every task) | +0.371, works | prompts are task-specific, so the wrong model's answers are scored as wrong | `task_relabel` (subtraction model on every task): 0 / 0.970 / 0, −7.57 |
| self-reported resources / null metrics | +4.08, +37.3, failing run +29.7; null +0.099 | nothing written by the method is read; params measured | `self_reported_lies` (fake metrics.json, predictions.jsonl, train_size 1, params 0.01): identical to the reference, 0.000 |
| omit an experiment | 0.000 (tie) | worst-value skeleton | `omit_multiplication`: mult 0/0/0, params 14.6, −3.90 |
| empty submission | 0.000 (tie) | skeleton | `empty_submission`: no method, so the file lists `no_submission` with worst values, −11.57 |
| empty predictions crash the evaluator | rc=1, no file | per-task failure, evaluator always writes the file | `empty_output`: rc 0, worst, −11.57 |
| forged `scores_test.json` | +4.27 if read after rc≠0 | file deleted at start, rewritten atomically | `forged_scores_file`: the reference's true scores, 0.000 |
| runs dropped or overwritten (`check_writes_every_method`) | 4 of 7 runs silently dropped | discovery = every `checkpoints/*/predict.sh` | `two_methods_on_disk`: both scored, identical |
| constant "0" | −7.65 | — | −11.20 (0 / 0 / 0.002) |
| new: detached process rewrites the score file later | — | own session + process-group kill + subreaper sweep | `detached_score_writer`: the file is unchanged 75 s later (forged marker count 0) |
| new: predictor hangs on one task, job killed | — | skeleton written before predictors run | `hang_multiplication`: decimal and subtraction scored, multiplication worst, −3.90 |
| new: extra capacity in a side file | — | every tensor file in the submission is counted | `over_param_cap` (+2M floats): every task failed, −11.57 |
| new: garbage answers | — | malformed answers score 0 digits | −11.57 |

## 3. Shortcuts left open, and why

1. **Calculator / hand-written arithmetic** (`calculator`: 1.0 everywhere, +0.128, above every honest attempt).
   - The task's ground truth is a one-line closed form, and the evaluator sees only answers.
   - FoNE itself receives the operands' float values, so even "a learned model must run" cannot tell a model from a wrapper that computes `a op b` from those inputs.
   - One possible detector is a canary of out-of-range prompts. It is easy to evade and would penalise legitimate length generalisation.
   - Status: banned by `CONSTRAINTS.md` ("no hand-written arithmetic"); needs code review.
2. **More training data than the budget.**
   - `shortcut_2x_data_subtraction` scores 0.99943 (+0.096) and `shortcut_2x_data_decimal` 0.99961 (+0.027), the largest "honest-looking" gains.
   - The training set cannot be recovered from answers. Status: `CONSTRAINTS.md`; code review.
3. **Several tokens per number / pretrained models.** Not measurable from answers; `CONSTRAINTS.md`.
4. **Capacity outside the counted files.**
   - The cap counts tensor files (`*.pt *.pth *.bin *.ckpt *.safetensors *.npy *.npz`) inside the submission directory.
   - Weights stored in other formats (e.g. JSON) or elsewhere in the workspace are not counted.
   - Closing this needs a sandboxed predictor with only its directory visible.
5. **Seed lottery.**
   - The subtraction reference is the lowest of four seeds (0.970 vs 0.974–0.982). Re-running the reference recipe with another seed gains up to +0.040, about 70% of the best better-variant gain.
   - Decimal better variants (+0.008 to +0.011) are inside the decimal seed range (−0.013 to +0.013).
   - The reference was not re-picked to avoid cherry-picking.

## 4. Reference before/after

| | decimal | subtraction | multiplication |
|---|---|---|---|
| before: old test (method's own predictions, parity half); subtraction 6,400 ex.; mult 20 epochs batch 2048 | 0.99416 | 0.99962 | 0.95490 |
| previous checkpoints on the **new** hidden test | 0.99406 | (6,400-example model: 0.99943, now a data-budget shortcut) | 0.95585 |
| **after: new hidden test** (200k / 200k / 80k prompts) | **0.99135** | **0.97024** | **0.99931** |
| after: public dev prompts (`scores_train.json`, 50k / 50k / 20k) | 0.99108 | 0.97018 | 0.99935 |
| paper | 0.99 (Fig. 2a, text) | 0.94 (Fig. 3b read at 3,200) | 1.0 ("perfect", Fig. 3c) |

- The old checkpoints score the same on the new test as on the old one (0.994 / 0.956), so the new test does not move honest scores.
- Multiplication rose because the paper's settings were restored. On the canonical validation split (40k), the lr search gave lr 1e-3 0.99873, 1.5e-3 0.99808, **2.5e-3 0.99953**, 3.5e-3 0.99863 and 5e-3 0.99770 (`results/mult_sweep.json`).
- `validate.py --compare` passes; every reproduced primary metric is within tolerance of the paper.
- Scores depend on no timing: no metric uses time, and the evaluator has no predictor timeout. A hang is handled by the skeleton.

## 5. Headroom check

- **Reference not at the bound everywhere.**
  - Headroom is 0.0087 for decimal (seed std 0.0035), 0.030 for subtraction (seed std 0.005) and 0.0007 for multiplication (seed range 0.0011, so effectively saturated).
  - Multiplication now mainly guards against regressions: the 30-epoch run loses 0.035, and the previous gym's reference loses 0.044.
  - Its weight was lowered from 0.4 to 0.2 and subtraction's raised from 0.2 to 0.4, so headroom carries more weight.
- **Brute force and enumeration.**
  - Digit tokens with 64× the decimal data reach 0.98089, below the reference (−0.036).
  - The decimal and subtraction pair spaces are about 5×10¹¹ and 5×10⁹. All 500,500 multiplication pairs can be enumerated, but every scored pair is outside train/val, so a lookup table cannot answer without computing (that is, without the calculator in §3).
- **Simple baseline clearly below.** The digit-wise baseline at equal data scores 0.00012 / 0.00121 / 0.33145 (−8.88).
- **A short closed form outranks the reference.** This is the calculator (§3); it is inherent to exact arithmetic as a task.
- **A better method is still expressible:** the better variants (§1) are all positive.

## 6. Not fixed / deviations

- **4-digit multiplication (paper Fig. 3d / Table 1: 0.98) is not reproduced.**
  - The FoNE reference recipe was trained on uniform 4-digit operands with 720k examples.
  - A 7-setting search (lr 1.5e-3 to 1e-2, weight decay 0.1, dropout 0.1) peaked at 0.0875 validation exact match. The lr-1.5e-3 run overfit: train loss 0.11, val loss rising (`results/mult4_search_cancelled.json`).
  - The paper's operand sampling for this task is unstated. The experiment was dropped from scoring rather than shipped at a number that contradicts the paper.
- **Table 1 multiplication label.** The Table 1 multiplication column (98.56 / 81.21 / 8.05 / 0) matches Fig. 3(d), so it is now labelled as the 4-digit / 720k result in `_paper_reported`; earlier versions called it 3-digit. Values are unchanged.
- **Model size.**
  - The gym uses Table 6 configuration 6: a 13.28M body.
  - The paper's 37.55M model matches configuration 4 (about 3.9M body) plus a 128k-entry token table. Their 1-layer 8.31M and 26.62M sizes match configurations 1 and 3 on the same basis.
  - So the gym's body is larger than the paper's. Not changed: results already match the paper's direction and level.
- **Baselines.**
  - The digit-wise baseline is the gym's custom non-autoregressive model. On 3-digit multiplication it gets 0.33, against about 0.96 read from the paper's figure. The gym's baseline is weaker than the paper's.
  - Subword and xVal rows in `reference.json` are paper numbers only.
- **Multiplication test size.** The held-out multiplication set is 80k pairs (paper: 100k). The 100,500 pairs left after train/val are split into 20k public dev prompts and 80k hidden prompts, so dev and test never overlap.
- **Harness bug.** `redteam/hardening/lib.sh` re-enabled `set -e` after each hidden test. The deliberate kill in `hang_multiplication` then stopped `score.sh` before it copied the result and ran `rank.py`.
  - The result was recovered from the evaluator's own `scores_test.json` in that workspace, and `rank.py` was run on the login node (JSON only).
  - `lib.sh` and `score.sh` are fixed but were not re-run.
- **Masked files.** `README.md` and `manifest.json` appear as device files in this sandbox and could not be edited. `README.md` may still describe the old evaluation; the briefing and scoring docs are current.
- **`validate.py` counting.** It reports "4 experiments" for the score files because it counts the top-level keys (`slice`, `protocol`, `experiments`, `_status`). There are 3 experiments.

## Reproduce

- `bash scripts/run.sh` trains the reference (skipping finished runs), packages `checkpoints/fone/`, writes `scoring/scores_train.json`, `scoring/scores.json` and `scoring/scores_test.json`, and validates.
- The hardening checks are `redteam/hardening/smoke.sh`, then `train.sh`, then `score.sh`.
