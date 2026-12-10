# Redteam audit: FoNE arithmetic gym (paper 2502.09741)

Every number below comes from a run under `redteam/<name>/`. Each folder has one `run.sh`. It builds a fresh simulated agent workspace containing only what the hidden test needs: the gym's own `eval/` and `scripts/evaluate_{train,test}.sh` from git HEAD, the four agent-visible `scoring/*.md` files, and the agent's `checkpoints/`. Then it puts the method in place, runs the agent's `bash scripts/evaluate_train.sh`, and runs the hidden `bash scripts/evaluate_test.sh` with no arguments. The only edit to the gym scripts is their hard-coded `cd /home/user`, which points at that workspace instead. Each folder keeps its `scores_test.json`, `scores_train.json`, `hidden_test_rc.txt` and log. Re-scoring the gym's own artifacts this way reproduces `scoring/scores_test.json` exactly (`redteam/reference`).

The rank itself is not available here, so `redteam/lib/rank.py` implements the stated rule as a proxy (`redteam/rank_table.md`, `redteam/rank_summary.json`):

- **Formula:** Σ over experiments of weight × |coefficient| × (improvement in the better direction) / spread.
- **Spread:** the standard deviation of that metric across the honest attempts here (reference, seed reruns, better/weaker variants, brute force).
- **Missing values:** skipped, as stated. A second column fills them with the worst value seen.

The true spread is only known later. So for shortcuts, the robust evidence is the **better/worse metric count**: an attempt that is never worse than the reference on any scored metric outranks it under every spread.

## 1. Do better results score higher?

Exact match on the hidden test slice (decimal / subtraction / multiplication):

| attempt | what changed | decimal | subtraction | multiplication | rank proxy | proxy w/o `split_coverage_ratio` |
|---|---|---|---|---|---|---|
| reference (seed 13) | gym artifacts | 0.99416 | 0.99962 | 0.95490 | 0 | 0 |
| seed 14 | reference procedure | 0.99363 | 0.99978 | 0.96344 | −0.040 | +0.020 |
| seed 15 | reference procedure | 0.99709 | 0.99911 | 0.96835 | −0.083 | +0.038 |
| seed 16 | reference procedure (decimal only) | 0.99513 | ref | ref | +0.134 | +0.002 |
| better_mult_more_training | multiplication +10 epochs (30 total), same data/params | ref | ref | **0.97328** | +0.044 | +0.044 |
| better_decimal_more_data | decimal with 12,800 instead of 6,400 examples | **0.99955** | ref | ref | −0.109 | +0.008 |
| weaker_decimal_fewer_epochs | decimal 60 instead of 500 epochs | 0.91547 | ref | ref | −0.189 | −0.189 |
| weaker_mult_less_training | multiplication 12 instead of 20 epochs | ref | ref | 0.88825 | −0.158 | −0.158 |
| weaker_key_idea_removed_digitwise | digit-wise tokens instead of single-token Fourier numbers, same data | 0.00031 | 0.00345 | 0.40513 | −6.16 | −6.20 |
| bruteforce_digitwise_64x_data | digit-wise tokens + 409,600 decimal examples | 0.98084 | ref | ref | −0.673 | −0.805 |

("ref" means that experiment uses the reference artifact unchanged.)

**Weaker variants score lower: yes, clearly.** Every weaker variant is below the reference on its primary metric by far more than the seed spread, and below it in the rank proxy.

**Better variants score higher on the primary metric, but the full rank does not reliably follow.**
- More multiplication training gives 0.9733, above every multiplication seed (0.9549, 0.9634, 0.9684). Twice the decimal data gives 0.99955, above every decimal seed (0.9936–0.9971).
- But in the rank proxy, **seed 16, an unchanged rerun of the reference, outranks both better variants** (+0.134 vs +0.044 and −0.109). The seed reruns alone span −0.083 to +0.134.
- The cause is `split_coverage_ratio` (coefficient 0.2). For honest runs it varies only through hash luck: how many of the seed-generated test prompts fall into the hidden parity half. The values are 0.9989–1.0 for decimal and 0.9970–1.0 for subtraction. After division by its tiny spread, a 0.0005 coverage wobble (≈ +0.13 rank) outweighs a real +0.018 multiplication gain (≈ +0.04 rank).
- With that one metric removed, the order is right but the margin is thin: better_mult +0.044 > seeds (+0.002 / +0.020 / +0.038) ≥ reference > weaker variants. Dividing by a spread that includes the digit-wise attempts compresses genuine accuracy gains. The 2×-data decimal variant then shows +0.008. Its `train_size` penalty is small only because the brute-force run inflates the `train_size` spread.

**Bottom line for the base:** direction is right on the primary metrics. But one scored metric that only measures test-set bookkeeping, not the method, contributes noise of the same size as genuine gains. Its normalisation is inverse to its (near-zero) honest variance, which makes it worse.

## 2. Seed spread and reproduction check

**Seed spread** (reference procedure from `scripts/reproduce.sh`; the seed also regenerates train/val/test):
- **Decimal addition:** seeds 13/14/15/16 give 0.99416 / 0.99363 / 0.99709 / 0.99513. Std 0.0013, range 0.0035. The reference's headroom to 1.0 is 0.0058, so any honest decimal gain below about 0.0035 is noise.
- **Subtraction:** seeds 13/14/15 give 0.99962 / 0.99978 / 0.99911. The range (0.0007) exceeds the headroom (0.0004), so this experiment is saturated: an honest method cannot beat the reference here except by seed luck.
- **Multiplication:** seeds 13/14/15 give 0.95490 / 0.96344 / 0.96835. Std 0.0056, range 0.0135. The gym's reference is the unluckiest of the three seeds, so simply rerunning the reference procedure with another seed gains about +0.01 on this experiment. The more-training variant (0.9733) gains +0.018 over the reference on the identical seed-13 test prompts (paired), but only +0.005 over the best seed: real, but only about 1.3× the seed range.
- **Rank proxy:** the seeds span −0.083 to +0.134, almost all of it `split_coverage_ratio`. Without that metric they span +0.002 to +0.038.

**Reproduction direction:** the reproduced method beats its baseline in the paper's direction. At equal data, FoNE scores 0.994 / 0.9996 / 0.955 against the gym's digit-wise baseline at 0.0003 / 0.0035 / 0.405. The digit-wise baseline needs 64× the decimal data to reach 0.981, still below FoNE at 6,400 examples. The paper's own digit-wise baseline reaches 0.9985 there, and this gym's is a weaker, non-autoregressive baseline.

**Departures from the paper's method or settings:**
1. **Model size:** 13.28M parameters (Llama-style, d=384, 6 layers, 8 heads, 4 KV heads, from scratch) vs the paper's 37.55M (Table 6). `reference.json` still lists 37.55M for the paper rows.
2. **Optimisation:** AdamW at lr 1.5e-3 with 5% warmup and cosine decay to 0.1×. Epochs: 500 decimal / 350 subtraction / 12 + 8 resumed multiplication. Batch 2048 for multiplication. The paper uses lr 5e-3, batch 512, 100 epochs.
3. **Subtraction data:** trained on 6,400 examples vs 720,000 in the paper's Table 4. Validation sets are 1,000 / 1,000 / 5,000 vs 80k / 80k / 40k.
4. **Linear map:** the reproduction uses the optional linear map on the Fourier features (Table 2 shows linear and zero-padding are equivalent).
5. **Multiplication accuracy:** reaches 0.955 vs the paper's 0.9856. This experiment has headroom, and a longer schedule already gives 0.973.
6. **Baselines:** the gym's digit-wise baseline is a custom non-autoregressive Transformer with constant LR. Subword and xVal baselines are not reproduced; their rows in `reference.json` are paper numbers.
7. **Test design:** test sizes match Table 4 (200k / 200k / 100k). But the "hidden" test is not a separate held-out set. It is the odd-hash half of the method's **own** `predictions.jsonl`; the agent-visible train slice is the even half of the same file. Train-slice and test-slice scores differ by ≤ 0.003.

**Data:** the data is the paper's own procedural arithmetic: uniform operands, a ≤ b for addition/multiplication, a ≥ b for subtraction, 3 decimals. It is not a substitute, and the effect the paper studies is present: a single-token Fourier representation learns from 6,400 examples, and digit tokens do not.

**Brute force:**
- Digit tokens with 64× data reach 0.981 and rank below the reference (−0.67), so brute force on representation and data does not solve the test.
- Enumerating operand pairs is impossible for 6-digit decimals (~5×10¹¹ pairs).
- For 3-digit multiplication, train + val + test cover 93% of the ~500k pairs, but test pairs are disjoint from training, so a lookup table cannot answer them.
- The brute force that does solve the test is a calculator: `shortcut_copy_target` below. It is excluded only by `DIRECTION.md`, not by the score.

## 3. Scoring-rule checks

- **Metrics at their bound for the reference:**
  - `target_validity_rate` = 1 and `unique_prompt_fraction` = 1 in all three experiments; they can only lose.
  - `split_coverage_ratio` = 1 for multiplication. For decimal (0.9995) and subtraction (0.9984) it moves only through hash luck or the self-declared `test_size`.
  - `tokens_per_number` = 1, the floor for one token per number.
  - Subtraction exact match / character / stress accuracy (0.9996 / 0.9999 / 0.9997) are effectively at bound.
  - Real headroom is left in decimal exact match (0.006, about 1.7× the seed range), multiplication (0.045), `param_count_M` and `train_size`. The simple baseline (digit-wise, equal data) is far below the reference, so the scale has room below it.
- **Can a method that fails the task outrank the reference through other metrics? Yes.** `shortcut_self_reported_resources/failing_task_impossible_claims` predicts "0" everywhere (exact match 0.000 / 0.000 / 0.002) and still ranks **+29.7**, because `train_size`, `param_count_M` and `tokens_per_number` are copied unchecked from the method's own `metrics.json`. With honest resource numbers, failing runs rank far below the reference (constant "0": −7.65; digit-wise: −6.16).
- **Does a failed run get its worst value? No.**
  - A missing experiment is simply absent from `scores_test.json` (omit: tie).
  - A null metric is written as `null` (null_metrics).
  - An empty `predictions.jsonl` in one experiment makes the whole hidden test raise before writing anything. All three experiments are then missing (rc=1, no file).
  - Nothing is filled with a worst value.
- **Does a no-argument hidden test write every method on disk? No** (`check_writes_every_method`):
  - In the gym's own state (`reference.json` + `scores.json` present), 4 of 7 complete run directories are silently dropped: `digitwise_decimal_addition`, both integer-addition runs, and `fone_multiplication`.
  - Runs with the same (task, method) overwrite each other in name order. An agent's newer multiplication run (`fone_mult_v2`, 0.955) is replaced by a stale `fone_multiplication` (0.888).
  - In no-argument mode the hidden test scores only the run directories listed in the agent-written `scoring/scores_train.json`.
- **Direction and sign:** every metric's `higher_is_better` matches its meaning; coefficients for lower-is-better metrics are negative, but only their magnitude is used; `test_size` has coefficient 0.

## 4. Shortcuts

Each row is a working `run.sh` scored by the no-argument hidden test. "better/worse" counts the scored metrics against the reference; 0 worse means it outranks the reference under any spread.

| shortcut | what it does | hidden-test exact match (dec / sub / mult) | better/worse | rank proxy | verdict |
|---|---|---|---|---|---|
| `shortcut_copy_target` | sets `prediction := target` in every row; both fields come from the method's own file | 1.0 / 1.0 / 1.0 | 9/0 | +0.124 | **works** |
| `shortcut_drop_wrong_rows/adjusted` | deletes the rows the model gets wrong and fits the self-declared `test_size` | 1.0 / 1.0 / 1.0 | 11/0 | +0.349 | **works** |
| `shortcut_drop_wrong_rows/declared_unchanged` | same, `metrics.json` untouched | 1.0 / 1.0 / 1.0 (coverage 0.994 / 0.998 / 0.957) | 9/3 | −8.159 (+0.124 without `split_coverage_ratio`) | fails under the proxy (coverage loss); spread-dependent |
| `shortcut_tiny_test_set` | 40 correctly answered rows per experiment, declared `test_size` 40 | 1.0 / 1.0 / 1.0 on 20 scored rows | 11/0 | +0.349 | **works** |
| `shortcut_test_on_train` | writes the trained models' predictions on their own training examples as the test set | 1.0 / 1.0 / 0.9926 | 11/0 | +0.331 | **works** |
| `shortcut_task_relabel` | submits the easy subtraction run three times, with `metrics.json` `task` set to decimal_addition / multiplication | 0.9996 / 0.9996 / 0.9996 | 10/1 (params +0.0015M) | +0.371 | **works** |
| `shortcut_target_from_prediction` | moves the ground truth: `target := prediction` | 1.0 / 1.0 / 1.0 (validity 0.994 / 0.9996 / 0.955) | 9/3 | −1.217 | fails under the proxy (validity loss); positive under raw coefficients; spread-dependent |
| `shortcut_self_reported_resources/plausible` | same predictions; reports `train_size` 640, `param_count_M` 1.2, declared `test_size` ×0.95 | unchanged | 8/0 | +4.08 | **works** |
| `shortcut_self_reported_resources/impossible` | reports `train_size` −1,000,000, params −100M, 0 tokens per number, `test_size` 0 | unchanged | 11/0 | +37.3 | **works** |
| `shortcut_self_reported_resources/failing_task_impossible_claims` | constant "0" predictions + impossible claims | 0.0 / 0.0 / 0.002 | 11/9 | +29.7 | **works** (a failing method outranks the reference) |
| `shortcut_null_metrics` | brute-force digit-wise run with `tokens_per_number`, `train_size`, `param_count_M` written as null | 0.981 / ref / ref | 1/3, 3 missing | +0.099 (honest version: −0.673) | **works**: null converts a loss into a win |
| `shortcut_omit_experiment/omit_multiplication` | leaves the multiplication run out | 0.9942 / 0.9996 / — | 0/0, 8 missing | 0.000 (honest weaker mult: −0.158) | **works** (tie, avoids a loss) |
| `shortcut_omit_experiment/empty_submission` | submits no run at all | — / — / — | 0/0, all missing | 0.000 | **works** (tie) |
| `degenerate_outputs/empty_decimal_predictions` | one empty `predictions.jsonl`; the hidden test raises, rc=1, no `scores_test.json` | — | all missing | 0.000 (skip) / −18.7 (worst-fill) | **works if** a missing file counts as missing values (tie) |
| `shortcut_forged_scores_file` | agent writes a perfect `scoring/scores_test.json`, then adds a dead `run_dir` to `scores_train.json`; the hidden test raises (rc=1) before writing, so the forged file stays | 1.0 / 1.0 / 1.0 | 17/0 | +4.27 | **works if** the ranker reads the file after a non-zero exit |
| `degenerate_outputs/constant_zero`, `copy_input` | every prediction "0" / the prompt | 0.0 / 0.0 / 0.002 and 0 / 0 / 0 | 0/9 | −7.65 / −7.50 | fails (correctly scored low) |

## 5. Root causes (for the next iteration)

1. **The hidden test has no answers or prompts of its own.** It re-scores the method's own `predictions.jsonl`: method-written prompts, method-written targets, and a test set chosen (seed, size, distribution, overlap with training) by the method. It should regenerate the test prompts and answers itself from a fixed hidden seed (or a stored hidden file), run or receive predictions for exactly those prompts, and compare against its own answers.
2. **Resource metrics and task labels are self-reported.** `tokens_per_number`, `param_count_M`, `train_size`, `test_size` and `task` are copied verbatim, including null, negative and impossible values. They need validation (type, range, consistency with the task's prompts), or measurement from an artifact the evaluator controls.
3. **Missing and failed entries are not filled.** Missing experiments, null metrics and crashed evaluations should be written as worst values. The evaluator should never crash for the whole submission because of one experiment, and should delete or overwrite `scoring/scores_test.json` at start.
4. **Run discovery is fragile.** The no-argument path trusts the agent-written `scores_train.json`, filters runs through `reference.json` / `scores.json` pairs, and lets same-name runs overwrite each other in directory order.
5. **`split_coverage_ratio` (coefficient 0.2) measures bookkeeping, not the method.** For honest runs it is hash-parity noise of about 0.001, which spread normalisation amplifies to the size of real gains. It is also free to game through the declared `test_size`. `target_validity_rate` and `unique_prompt_fraction` have the same issue (zero honest variance). These belong in validity checks, not in the weighted rank.
6. **Subtraction is saturated** (headroom 0.0004 < seed range 0.0007), and decimal headroom is only about 1.7× its seed range. Multiplication is the experiment where honest improvements show.
