# 3.10 — SPM Tip Degradation Detection (superseded v6 submission, detector_v6)

> **Status: superseded.** Kept for history; numbers and instructions refer to the v6 build.
> Current detector and results: [`../README.md`](../README.md) and
> [`../submission_v7/`](../submission_v7/).

Streaming, strictly causal detector for Challenge 3.10 of the 3rd Machine Learning for Microscopy
Hackathon. It reads the official gated scan stream line by line and emits a degradation
probability, class probabilities, per-line effective tip radius and a reconstructed surface.

## Entry point

```python
from detector_v6 import Detector
det = Detector(scan_info)                     # scan_info needs pixel_size_nm (n_lines optional)
p_deg, class_probs = det.step(y, row_trace, row_retrace)   # y = 0, 1, ...
out = det.finalize()                          # {"tip_radius_per_line": (1024,), "surface": (1024, 1024)}
```

Final model: `detector_v6:Detector` = detection ensemble `max(det_synth_v2, det_synth_v3)` (158
causal per-line features → HistGBDT), anchor-consistent 4-class classifier `cls_synth_v3`
(63 anchor-aligned features), per-line radius regression `0.5*(radius_v1 + radius_v2)`, and the
official `level_image` + `erode_rows` surface reconstruction with the estimated radius.
`models/` holds the 6 joblib files actually loaded (≈15 MB); old models and old detector versions
are in `history/`.

## Environment

The official participant package's pinned runtime does **not** include pandas, scikit-learn or
joblib, which `detector_v6` needs at runtime. Install them in an isolated venv (recommended):

```bash
python -m venv .venv-sub
.venv-sub/bin/python -m pip install -r requirements.txt        # Linux/macOS
.venv-sub\Scripts\python -m pip install -r requirements.txt   # Windows
```
Versions in `requirements.txt`: numpy 2.3.5, scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1,
joblib 1.6.0, threadpoolctl 3.8.0 (tested on CPython 3.12.10; the joblib models are sklearn 1.9.1
pickles — keep scikit-learn at 1.9.1 for bit-identical probabilities). Alternatively install only
`pandas==3.1.1 scikit-learn==1.9.1 joblib==1.6.0 threadpoolctl==3.8.0` into the official runtime.
Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` when running
multiple workers (sklearn single-row prediction is much slower with OpenMP thread teams).

## Run through the official harness

From the extracted participant package (set the paths in your local checkout accordingly):

```bash
# validation (50 scans, gated .afmr stream, ~30-47 s/scan with 5 workers)
PYTHONPATH="<abs path to this submission>" python code/evaluation/score.py run \
  --detector detector_v6:Detector --manifest data/gated/val/manifest.json --scans data/gated/val \
  --out runs/v6_val --workers 5
python code/evaluation/score.py score --pred runs/v6_val \
  --labels data/release/val/manifest_val.json --tau 0.9752239588496892

# train (150 scans) and the official threshold calibration on pooled train+val clean scans
PYTHONPATH="<abs path to this submission>" python code/evaluation/score.py run \
  --detector detector_v6:Detector --manifest data/gated/train/manifest.json --scans data/gated/train \
  --out runs/train_v6 --workers 5
python code/evaluation/score.py calibrate --pred runs/train_v6 --labels data/release/train/manifest_train.json \
  --pred runs/v6_val --labels data/release/val/manifest_val.json
# -> tau = 0.9752239588496892, target_far 0.05, n_clean_scans 40, false_alarm_rate_clean 0.05
```

Quick single-scan demo: `python demo_quickstart.py scan_val_046` (streams one gated val scan;
equivalent to `3.10_walkthrough.ipynb`, which is executed and saved with outputs).

**Blind test** (`challenge_3_10_participants_blind_test.zip`): the v6 blind-test SOP is not included in this archive; the blind-test procedure for the current detector is in
`../README.md` (Reproduce the blind submission). Use
`blind_submit.py` (or `run_blind_sharded.py`) with **`--tau 0.9752239588496892`** (the script's
default 0.5 is wrong for v6), then send `predictions.csv` to the organizer with the minimal environment
description and example command.

## Method (detector_v6)

1. **Per-line features (158, strictly causal):** official `apparent_log_radius` (1-D spherical-cap
   opening residual) + its 12 residual levels, noise σ, high-frequency sharpness, trace–retrace
   spread, line-height std; 105 trailing-window features relative to the first 100 lines; 53
   residual-level features. `online_feats.py` / `online_levels.py` match the offline builders for
   y ≥ 100 (49/50 val scans bit-identical; one scan differs by 6.5e-4 in p at one line, same
   trigger).
2. **Detection (p_deg):** HistGradientBoosting on 158 features, trained on synthetic scans; p_deg = 0
   for y < 103 (spec onset bounds 103–921); `max(det_synth_v2, det_synth_v3)`. Threshold
   τ = 0.9752239588496892 from the official calibration on the 40 pooled clean scans.
3. **Classification (classes 1–4 on the last line):** 63 anchor-aligned features. Anchor rule
   identical in training, offline evaluation and deployment: first y ≥ 103 with det-v1 p_deg ≥
   0.9894, else argmax over y ≥ 103 of det-v1 p_deg (no constant fallback). Trained on the 820
   synthetic degraded scans whose anchor lies at y ≥ 103.
4. **Per-line radius:** HistGBDT regression on 34 centred-window features of the log-radius series
   (average of 1000-/2000-scan-batch models), applied to every scan; clipped to ≥ R0.
5. **Surface:** official `level_image` + `erode_rows` with the estimated radius (R0·1.25^k ladder,
   depth 12 nm).

## Validation and train results (official scorer)

| Metric | Official baseline | v6 val (50) | v6 train (150) |
|---|---:|---:|---:|
| valid / premature / missed | 16 / 1 / 23 (val) | **26 / 2 / 12** | **75 / 9 / 36** |
| latency mean / median (lines) | 283.2 / 184.0 | **200.25 / 168.5** | **226.96 / 126.0** |
| macro-F1 (5 classes) | 0.251 | **0.6102** | **0.5849** |
| radius RMSE mean / median (classes 1–2, nm) | 12.07 / 9.58 | **6.00 / 4.87** | **5.95 / 4.67** |
| surface RMSE mean / median (analytic degraded, nm) | 3.64 / 2.58 (34-scan subset) | **3.19 / 1.28** (n=34) | **2.72 / 1.76** (n=105) |
| FAR on split's clean scans | 0.10 (val 1/10) | 0.10 (1/10) | 0.033 (1/30) |

Caveats (see `RESULTS.md` for the full discussion): official full-40-val baseline surface RMSE is
3.19 / 1.04 nm; v6's full-40 surface RMSE is unknown (6 non-analytic degraded scans lack local
truth). The pooled 40-clean calibration gives FAR 2/40 = 5% (`meets_far_target` is false in
`score.py score` on val alone because that report uses the 10 val clean scans only). Model
selection used val, so val is mildly optimistic; train (only its clean scans enter τ calibration,
no fitting) and a fresh-seed synthetic holdout are reported as independent evidence. Runtime is
not faster than the baseline (baseline ≈14 s/scan at 1 worker vs v6 ≈30 s/scan at 5 workers).
Class 3 (double-tip) and class 2 (fracture) remain the weakest; non-analytic surfaces
(afMLevel/SimuScan) are not in the synthetic training set.

## Files

- Runtime: `detector_v6.py`, `detector.py` (adapted official baseline functions), `online_feats.py`,
  `online_levels.py`, `stream_features.py`, `featlib_synth.py`, `featlib_levels.py`, `models/`.
- Training/analysis: `synth_gen.py`, `train_synth_det*.py`, `train_synth_cls*.py`,
  `explore_radius2.py`, `train_radius2.py`, `train_synth_cls_v2.py`, `cls_v3_experiments.py`,
  `cls_v4_fallback_study.py`, `make_synth_holdout.py`, `rigor_report.py`, `eval_recon.py`,
  `make_figures_310.py`, `make_notebook_310.py`.
- Documents/figures: `README.md`, `RESULTS.md`, `SUMMARY_3.10.md`, `VIDEO_SCRIPT_3.10.md`,
  `ATTRIBUTION.md`, `LICENSE`, `requirements.txt`, `figures/fig1–3.png`,
  `3.10_walkthrough.ipynb`, `demo_quickstart.py`.
- `history/` holds old detectors (v2–v5) and the unused classifier models; earlier internal notes and
  exploratory scripts are not included in this archive.
- Official-package data is **not** redistributed here; generated `synth/`, `cache/`, `runs/` live
  outside this folder.

No pre-hackathon work was used. See `ATTRIBUTION.md` for licences and provenance.
