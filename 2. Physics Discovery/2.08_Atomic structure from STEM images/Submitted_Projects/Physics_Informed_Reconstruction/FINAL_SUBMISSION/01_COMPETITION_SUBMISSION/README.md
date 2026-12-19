# 01 — Competition submission (Task 2.8, frozen model)

**Model.** B3 physics-guided candidate generation → H3 out-of-plane heights (ExtraTrees) → LightGBM 2209 LambdaRank picker on the Top-10 candidates (55 physical/crystallographic features; the pick is the arg-max).
**Frozen.** 2026-12-17T09:29:52-0600 (machine time zone −06:00), before the single local test evaluation.
**Inputs used per sample.** The 256×256 image and the reduced formula stated in the official `question` text. The `answer` and `messages` fields are never read.

## Contents
| Folder | What it holds |
|---|---|
| `predictions/` | **Primary frozen prediction** `independent_run_352.jsonl`; the submission file `submission_independent_run.csv.zip`; the official test id order; SHA256SUMS |
| `reproducible_code/frozen_package_code/` | All code and small configs of the frozen package (B3 generator, H3, the 55-feature extractor `inference/infer_2209.py`, picker, submission tools). Binary weights are excluded (see `model_weights/`) |
| `reproducible_code/training/` | Code that produced the resources: LightGBM picker training data and training (`chuhui_branch/picker_lgbm/*`, `candidates/*`, copied verbatim from branch `chuhui` @ b36f23f), plus the independent Phase IX reproduction of the 55 features, fold resources and strict OOF experiments |
| `model_weights/` | Download location and sha256 of every weight and library file (GitHub Release `physstem-recon-final-v1`) |
| `environment/` | `environment.yml`, `requirements.txt` and the environment the run was actually checked in |
| `run_inference/` | `prepare_inputs.py` (HF parquet → blind inputs) and `run_inference.sh` (download → verify → infer → submission) |
| `manifest/` | Archive sha256, the 143-file SHA256SUMS of the frozen package, SOURCE_VERSION.json (main 30cf30b, chuhui b36f23f, booster sha256), FROZEN_AT |
| `audit/` | Leakage and test-feedback audit, isolation audit, pre-registration and aggregate result of the single local test evaluation |

Also see `official_requirements.md` (official requirements vs. recommended items vs. team extras) and `submission_checklist.md`.

## Quick start (judges)
```bash
# Python 3.13 environment from environment/environment.yml (LightGBM 4.7.0 and xgboost 2.1.4 are vendored for macOS x86_64)
# plus any interpreter with pyarrow >= 20 for reading the HF parquet
bash run_inference/run_inference.sh /path/to/test-00000-of-00001.parquet
```
The script:
1. downloads `Final_Competition_Frozen.zip` from the Release and checks its sha256 (`6170c6c7…7e607`) and all 143 file hashes;
2. extracts `id`, `question` and `image` only;
3. runs `infer_2209.py` with 2 processes;
4. writes `submission.csv.zip` and validates it.

Manual equivalent:
```bash
python prepare_inputs.py test-00000-of-00001.parquet inputs
python -I Final_Competition_Frozen/inference/infer_2209.py inputs/MANIFEST.json out [WORKER NWORKERS]
python -I Final_Competition_Frozen/inference/make_submission.py out inputs/IDS.json submission.csv.zip
python -I Final_Competition_Frozen/inference/submission_format_validator.py submission.csv.zip
```

## Reproduction checks (done 2026-12-17, macOS 26.6 x86_64, Python 3.13.5)
- The Release archive was extracted into a clean directory and `shasum -c SHA256SUMS` passed for all 143 files.
- `infer_2209.py` from the extracted copy, run with `python -I` (no external PYTHONPATH), reproduced 3 of 3 test-input samples bit-identically: lattice, frac, elements, Top-10 candidate ids and all 10 LightGBM scores.
- The same chain on 3 Training inputs, built by `prepare_inputs.py` from the HF train parquet, ran without error and passed the format validator.
- `make_submission.py` on `independent_run_352.jsonl` re-created a CSV byte-identical to the one inside `submission_independent_run.csv.zip` (inner CSV sha256 `7395c355…750b`). Only the zip wrapper differs, because of the file name and timestamp. The validator passed with 352 rows.
- The full 352-sample run took 11.5 s/sample/process with 0 errors (Phase IX-D). Peak memory per process is about 0.7 GB.

## Platform notes
- `deps/` contains macOS x86_64 builds of LightGBM 4.7.0 and xgboost 2.1.4, and `infer_2209.py` puts `deps/` first on `sys.path`.
  - **On Linux or Windows (not tested by us):** remove or rename `deps/` and `pip install lightgbm==4.7.0 xgboost==2.1.4`.
- `environment.yml` pins pyarrow 19, which cannot read the HF parquet ("Repetition level histogram size mismatch"). `prepare_inputs.py` needs pyarrow ≥ 20 (we used 26.0.1 in a separate venv). Inference itself never reads parquet.

## What the predictions are and are not
- `independent_run_352.jsonl` was produced by this frozen package on this machine. It was chosen as the primary prediction because it is fully reproducible, not because of its test score.
- An earlier run of the same booster on a team-mate's server (`test352_LightGBM2209_chuhui_run.jsonl`, sha256 3837ad49…) agrees on 337/352 samples (335 identical, 2 identical up to atom order). It is kept only as a historical control (inside the Release archive) and is not the submission.
