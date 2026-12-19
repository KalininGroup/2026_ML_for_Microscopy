# training/ — how the FastStep-Fusion models were produced

Nothing in this folder is needed to **run** the detector: inference lives entirely in
[`../submission_v7/`](../submission_v7/) and is NumPy/SciPy-only (no PyTorch, no scikit-learn,
no joblib at inference time), using only the Python standard library beyond NumPy and SciPy.
These scripts document how the trained artifacts shipped in `submission_v7/` (`*.npz`) were
produced, and are provided for transparency and reproducibility.

**Not redistributed here:** the organizers' Challenge 3.10 participant package (digital-twin
simulator, evaluation harness, gated/public scan releases). Several scripts need it; point
`--package-root` (or the environment variable `CHALLENGE_PKG`) at your extracted copy.

## Pipeline overview

```
official simulator (participant package)
        │
        ├─ synth_gen.py ──────────────► 1024-line synthetic scans + per-line features
        │      (idx 0..1999, balanced 5 classes)      │
        │                                             ▼
        │                              train_synth_det3.py  (158 features = 105 + 53)
        │                                             │  sklearn HistGradientBoostingClassifier
        │                                             ▼
        │                              submission_v7/export_gbdt.py → det_synth_v2/v3_model.npz
        │
        ├─ make_synth_holdout.py ─────► fresh-seed synthetic holdout (idx 2000..2079):
        │                               raw scans + manifest + truth, never used for training
        │
        ├─ synthseq/make_floors.py ───► per-feature normalisation floors from the 150 public
        │                               train scans' first 100 rows (always clean)
        ├─ synthseq/generator.py ─────► 1,200 + 100 synthetic 384-line strips (60% analytic
        │                               surfaces, 40% procedural look-alikes) + features
        ├─ synthseq/prepare_real.py ──► causal row-sequence feature matrices for train / val
        │                               / synthetic holdout scans
        ├─ synthseq/train.py ─────────► 5-class row-sequence MLP (477→96→48→5), 5-fold
        │                               scan-grouped OOF on real train + full model
        │                               → synthseq/models/synthseq_mlp.npz
        │
        └─ ghost_strip_generator.py ──► 240 simulated double-tip / clean strips + ghost
                                        features (used to train ghost_model_synth0.npz,
                                        a HistGBDT over ghost_features; the exported numpy
                                        model is in submission_v7/)
```

`examples/demo_scan_fracture.npz` in the repository root was generated with the same
`synth_gen.py` recipe (synthetic scan index 5087, seeds recorded in the npz metadata).

The **v6** detector/classifier/radius training scripts are preserved under
[`../legacy_v6/code_v6/training_v6/`](../legacy_v6/code_v6/training_v6/) (they need
scikit-learn, pandas, joblib and per-line feature caches; they produced the models that were
later exported to `det_synth_v1/v2/v3_model.npz`, `radius_v1/v2_model.npz` and
`classifier_v6_synth.npz`).

## What is runnable here

| script | needs | status |
|---|---|---|
| `synth_gen.py` | participant package (`--package-root`) | runnable end to end (1024-line simulator scans; ~40–60 s per scan per core) |
| `make_synth_holdout.py` | `synth_gen.py` + participant package | runnable end to end |
| `train_synth_det3.py` | numpy, scikit-learn, joblib; `synth_gen.py` output; optional feature caches for public train/val | runnable end to end on synthetic scans; real-val evaluation needs the caches below |
| `synthseq/generator.py` | participant package, `synthseq/features.py`, `cache/floors.npz` | runnable once `make_floors.py` has produced the floors |
| `synthseq/make_floors.py` | participant package + raw-row caches | runnable with the raw-row caches |
| `synthseq/prepare_real.py` | participant package + raw-row caches + `floors.npz` + `synth_holdout/` | runnable with the caches |
| `synthseq/train.py` | strips + real feature matrices + `synth_holdout/` | runnable once the previous two steps ran (CPU numpy MLP, no torch) |
| `ghost_strip_generator.py` | participant package, `synthseq/generator.py`, `submission_v7/ghost_feats.py`, `floors.npz` | runnable once `floors.npz` exists |

Environment variables used by the `synthseq/` and ghost scripts:

| variable | meaning | default |
|---|---|---|
| `CHALLENGE_PKG` | extracted participant package root (contains `code/simulator`, `code/evaluation`, `data/release/...`) | `../participant_package` next to the repository |
| `CHALLENGE_WS` | training workspace root containing `cache/raw/{split}_{scan_id}.npz` (keys `trace`, `retrace`) and `synth_holdout/` (from `make_synth_holdout.py`) | `../work_cache` next to the repository |
| `CHALLENGE_CACHE` | directory for synthseq strips / feature matrices / floors | `training/synthseq/cache` |

The raw-row caches `cache/raw/{split}_{scan_id}.npz` are the trace/retrace rows of the public
train/validation scans, extracted from the participant release with its own data loader. They
are organizers' data and are not shipped in this repository.

## Feature caches for real-scan evaluation of `train_synth_det3.py`

`train_synth_det3.py --cache-dir <dir>` optionally scores the public train/val scans. It
expects, per scan, the same per-line features that `synth_gen.py` extracts for synthetic
scans:

```
<cache-dir>/{split}_{scan_id}.npz             keys: sharp, trdiff, zstd  (and lr/levels/sigma unused)
<cache-dir>/rich_{split}/{split}_{scan_id}.npz keys: lr, levels, sigma
```

If either file is missing for a scan, that scan is skipped; synthetic-holdout metrics are
always computed.

## Not included

- The **Fusion2 parameter search** (guards `q_seq`, `k_seq`, `q_gsolo`, `b0_gsolo`, `tau_E`,
  `scale`, `tau_p`) ran on cached per-line evidence arrays from the development workspace
  (candidate grid ranked on train-only keys; final constants fixed from train
  clean/pre-onset statistics plus the official pooled-40 clean calibration rule). Those
  scripts and caches are omitted; the constants are shipped in
  [`../submission_v7/fusion2_calib.json`](../submission_v7/fusion2_calib.json) and documented
  in [`../reports/v7_2_official.md`](../reports/v7_2_official.md).
- The **classifier2 feature builder / trainer** (`530 → 64 → 32 → 4` MLP + `0.15 ×`
  frozen v6-synthetic HGB) also operated on cached per-scan feature matrices; the feature
  definitions are shipped as `submission_v7/classifier_features.py` and
  `submission_v7/online_expert.py`, and the trained weights as
  `submission_v7/classifier2_model.npz`. The classifier seed was frozen on train
  cross-validation.
- Intermediate experiments and abandoned variants (classifier v3, blunt expert, ghost
  ensemble, real-source ghost model) are omitted.

## Published commands

```bash
# 1) synthetic scans + per-line features (example: 2,000 balanced scans)
python training/synth_gen.py --package-root /path/to/participant_package \
    --out work/synth --n 2000 --workers 4

# 2) fresh-seed synthetic holdout (80 scans, raw + truth)
python training/make_synth_holdout.py --package-root /path/to/participant_package \
    --out work/synth_holdout --n 80 --start 2000 --workers 4

# 3) train the detector HistGBDT on the generated features (needs scikit-learn + joblib)
python training/train_synth_det3.py --synth-dir work/synth \
    --package-root /path/to/participant_package --cache-dir work/cache \
    --out work/synth/det_synth_v3_model.joblib

# 4) export the trained HistGBDT models to NumPy arrays for submission_v7/
#    (run with submission_v7/ on PYTHONPATH; inference stays NumPy/SciPy-only)
python - <<'PY'
import sys, joblib
sys.path.insert(0, "submission_v7")
from export_gbdt import export_hgb, save
d = joblib.load("work/synth/det_synth_v3_model.joblib")
save(export_hgb(d["model"]), "submission_v7/det_synth_v3_model.npz")
PY

# 5) sequence expert (set CHALLENGE_PKG / CHALLENGE_WS as described above)
python training/synthseq/make_floors.py
python training/synthseq/generator.py --train 1500 --hold 100 --workers 4
python training/synthseq/prepare_real.py
python training/synthseq/train.py --epochs 14 --hidden 96,48
#    -> copy training/synthseq/models/synthseq_mlp.npz to submission_v7/synthseq/models/

# 6) double-tip ghost strips
python training/ghost_strip_generator.py --n 240 --workers 4
```

Runtimes and exact hyper-parameters in these scripts are the ones used for the reported
models; the scripts are provided as-is for transparency and were lightly adapted (path
arguments and environment variables) when moved into this repository.
