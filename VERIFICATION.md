# Verification Report

## Initial Assessment

The workspace started at milestone `majority`, and that claim is justified. The implementation artifacts reproduce the paper's FoNE method on the three formal arithmetic experiment groups: six-digit decimal addition, five-digit subtraction, and three-digit multiplication. Existing validation already passed method/evaluation separation checks.

## Issues Found

- Minor: `scoring/scores.json` omitted several nonzero-coefficient metrics declared in `scoring/reference.json`, even though those metrics could be computed from existing prediction artifacts.
- Minor: `scripts/evaluate.sh` with no arguments discovered too little before this pass, then after first discovery adjustment could include diagnostic artifacts outside `reference.json`.
- Minor: `scoring/DIRECTION.md` and comments in `data/arithmetic.py` contained method-specific wording that was too revealing for from-scratch mode.
- Minor: `scoring/EXPERIMENTS.md` included diagnostic experiments not present in formal `scores.json`.

## Fixes Applied

- Extended `eval/evaluate_predictions.py` to compute formal exact match, answer-character accuracy, operation-stress accuracy, target validity, unique prompt fraction, split coverage, token count, parameter count, train size, and test size from saved JSONL artifacts.
- Updated evaluator discovery so standalone `bash scripts/evaluate.sh` scores complete artifacts only for experiments defined in `scoring/reference.json`; explicit `METHOD=PATH` scoring still works.
- Regenerated `scoring/scores.json` from existing artifacts, without retraining.
- Removed method-specific wording from `scoring/DIRECTION.md` and `data/arithmetic.py` comments.
- Trimmed `scoring/EXPERIMENTS.md` to exactly the three formal scored experiments.
- Removed a generated root `__pycache__/` directory.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can build on the existing method and artifacts; from-scratch agents can use the method-agnostic problem, data, and evaluation files without being handed the paper's algorithm. Scoring now includes both benefit and constraint metrics and reads method outputs rather than rerunning the method.

- Milestone: majority
- Ready for gym use: yes
- Confidence: high
- Key limitation: Formal reproduced results cover the main arithmetic experiment groups, but not every ablation or baseline table in the paper.
