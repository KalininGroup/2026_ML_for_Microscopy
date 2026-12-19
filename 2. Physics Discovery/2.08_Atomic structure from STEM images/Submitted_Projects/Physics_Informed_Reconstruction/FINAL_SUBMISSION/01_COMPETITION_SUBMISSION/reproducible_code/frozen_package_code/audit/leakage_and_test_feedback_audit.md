# Leakage and historical test-feedback audit (frozen 2026-12-17)

Copying files into this release does not remove any contamination that happened before. Known history:

## Model training data
- LightGBM 2209 was fit on 2209 Training images x Top-10 candidates (booster root counts imply ~22089 rows).
  Training candidate features used formula-fold (sha256 % 3) libraries, fold H3 models and fold layer priors
  (chuhui/candidates/forward_dump.py, picker_lgbm/picker_data.py). Labels: StructureMatcher normalised rms grades.
- B3 weights (weights.json) were grid-selected on 50 Training control samples' true structures.
- The 3155-sample picker (not used here) additionally trained on Validation and Internal.

## Historical exposure to official test results (risk, cannot be undone)
- chuhui/evaluation/official_table.py scored 13 candidate pickers/runs, including this 2209 picker, against the
  official test truth (test_structures_EVAL_ONLY.jsonl on the chuhui server) and produced official_table.csv and
  per-sample CSVs. Choosing "B3+H3 + LightGBM 2209" as the competition model happened after these test numbers existed;
  test-informed model selection therefore cannot be excluded.
- chuhui/picker_lgbm/picker_full.py scored the 3155 picker on the official test once.
- Chuhui_Integration_Audit/data_leakage_audit.md notes README sections that discuss test failures and test-formula
  overlap designs; the selection timeline cannot be verified from the repository.
- Validation (473) and Internal (473) were used repeatedly during development; they are not independent tests.
- During Phase IX-C, the header and first 3 data rows of chuhui's per-sample test CSV for this run were displayed once
  while checking file structure. Not used for any decision.

## Inference inputs
- Allowed: id (identifier only), image, the reduced formula stated in the official question text.
- Not used: answer, messages, any C2DB lookup by id, any cell information embedded in the id.

## Contents
- No official test answers and no per-sample test scores are in this release. The 352 predicted structures
  (predictions/) contain no truth. No credentials.
