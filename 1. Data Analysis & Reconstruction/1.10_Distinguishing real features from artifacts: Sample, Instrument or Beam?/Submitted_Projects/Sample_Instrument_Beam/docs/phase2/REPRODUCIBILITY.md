# Phase 2 reproducibility guide

## Scope and safeguards

All commands run from the workspace root and write only to `results/phase2/` and `figures/phase2/`. The official
checkout under `official/` and every Phase 1 artifact are read-only inputs. The 60 test cases are used only for
label-free feature extraction; this phase does not create test predictions.

## Environment

Create the same Python environment described in `docs/ENVIRONMENT.md`, then install the Phase 2 requirement file:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-phase2.txt
```

The pinned core stack is NumPy 2.3.1, SciPy 1.16.0, pandas 2.3.1, Matplotlib 3.10.3,
scikit-learn 1.7.1, and seaborn 0.13.2. No GPU or deep-learning dependency is used.

## Reproduce the analysis

Run the modules in this order:

```powershell
.\.venv\Scripts\python.exe -m src.phase2.validate_registration
.\.venv\Scripts\python.exe -m src.phase2.validate_detector
.\.venv\Scripts\python.exe -m src.phase2.features
.\.venv\Scripts\python.exe -m src.phase2.modeling
.\.venv\Scripts\python.exe -m src.phase2.ablation
.\.venv\Scripts\python.exe -m src.phase2.visualize_phase2
.\.venv\Scripts\python.exe -m src.phase2.verify_phase2
```

Feature extraction is the slowest step because each of 90 five-frame sequences is registered at subpixel
resolution. Model evaluation uses fixed random seeds. Repeated stratified validation uses five folds and five
repeats; probabilities for each case are averaged across its five held-out predictions before metrics are
calculated. Leave-one-specimen-out validation holds out every case of one specimen and tunes only on the remaining
specimens.

## Outputs

- `results/phase2/features_v2_all_cases.csv`: 90 rows, 20 model features, labels populated only for development cases.
- `results/phase2/oof_predictions.csv`: development-only out-of-fold predictions.
- `results/phase2/model_performance.csv`: fitted and cross-validated performance, kept explicitly separate.
- `results/phase2/run_manifest.json`: integrity checks, file hashes, and the official commit.
- `figures/phase2/`: registration, detector, and publication figures in PNG, SVG, and PDF.

The verifier fails if a test label is present, if an out-of-fold prediction refers to a test case, if the expected
feature/count structure changes, or if the official checkout has tracked modifications.
