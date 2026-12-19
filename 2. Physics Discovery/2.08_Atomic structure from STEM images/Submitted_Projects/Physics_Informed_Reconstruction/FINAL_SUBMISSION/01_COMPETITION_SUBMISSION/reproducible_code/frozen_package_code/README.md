# Final_Competition_Frozen — Task 2.8 frozen competition model

Model: B3 physical candidates + H3 thickness/vacuum heights + LightGBM 2209 picker (55 features, Top-10, argmax).
Frozen: 2026-12-17T09:29:52-0600 (local machine time; see FROZEN_AT.txt), before any official test answer was read by this team member's pipeline.
Nothing in this directory may be changed by later experiments. Weights and core configuration are read-only.

Run (Python 3.13, environment.yml / requirements.txt; lightgbm 4.7.0 and xgboost 2.1.4 are vendored in deps/):
    python inference/infer_2209.py MANIFEST.json OUT_DIR [WORKER NWORKERS]
    python inference/make_submission.py OUT_DIR IDS.json OUT.csv.zip
MANIFEST.json rows: {"id", "question", "image"} only. The reduced formula is parsed from the official question text.

Contents: runtime/ (B3 generator, template library lib.json and models f0-f3/priors, H3 regressor, ranking code),
runtime/16_learned_picker/ (picker_lgbm.joblib = LightGBM 2209, features.json, forward_check.py, picker.py reference),
inference/ (infer_2209.py, make_submission.py, submission tools/validator), deps/, predictions/ (existing 352
structures from the chuhui server run of the same booster), audit/, SOURCE_VERSION.json, SHA256SUMS.
No test answers, no per-sample test scores, no credentials.

Correction log: timezone label in SOURCE_VERSION.json/README.md corrected from +08:00 to the machine time zone (-06:00) at 2026-12-17 09:33 local, before any use of this release; no code, weight or prediction changed.
