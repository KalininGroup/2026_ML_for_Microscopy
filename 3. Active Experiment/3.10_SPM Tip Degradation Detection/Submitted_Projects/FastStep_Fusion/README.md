# FastStep-Fusion — 71 lines earlier: real-time detection of AFM tip degradation

**Team MoteForge** — Peter Zhou, Houxi Zhou

A strictly causal online detector for AFM/SPM tip degradation. As each trace/retrace row of a 1024-line scan arrives, it outputs a calibrated degradation probability, alarms on the first damaged line, names the damage type, and after the scan reconstructs the effective tip radius and the underlying surface. Challenge 3.10 (SPM Tip Degradation Detection), 3rd Machine Learning for Microscopy Hackathon, December 2026.

**Film — "71 Lines Earlier":** [docs/Final_Video.mp4](docs/Final_Video.mp4) · [subtitles](docs/Final_Subtitles.srt) · **2-page report:** [docs/Final_Report.pdf](docs/Final_Report.pdf) (source: [docs/report_source/](docs/report_source/)) · **Code:** [submission_v7/](submission_v7/) · **Results:** [reports/](reports/) · **Detailed results:** [docs/DETAILED_RESULTS.md](docs/DETAILED_RESULTS.md) · **Audits:** [docs/AUDITS.md](docs/AUDITS.md)

## One scan, replayed

Validation scan `val_029` is a simulated 1 nm/px scan of a grating surface; the probe fractures abruptly (class 2) at line 185. Both detectors receive the same trace and retrace rows, one line at a time. Our detector raises its alarm at line 185, the first damaged line, 0 lines late (`p_deg = 0.431`, τ = 0.199). The official baseline does not alarm until line 256, 71 lines later (`p_deg = 0.788`, τ = 0.500). Same scan, same incoming data: 71 lines of warning. After the scan, our classifier names the damage as abrupt fracture (p = 0.861).

![Streaming replay of validation scan val_029: raw trace rows and online degradation probability](figures/fig2_streaming_example_val029.png)

*Validation scan `val_029` (abrupt fracture at line 185, 1 nm/px). Top: trace rows as they arrive and their row mean (+3.7 nm step at line 185). Bottom: online degradation probability `p_deg(y)` of the official baseline (τ = 0.500, alarm at line 256, latency +71) and of FastStep-Fusion (τ = 0.199, alarm at line 185, latency 0). Both curves use the same arrays as the official scorer.*

## Core results

Official Challenge 3.10 harness, validation split: 50 scans (40 degraded, 10 clean; 10 scans per damage class).

| system | threshold τ | valid / premature / missed (of 40) | mean / median latency (lines) | macro-F1 | radius RMSE (nm) | surface RMSE (nm) |
|---|---|---|---|---|---|---|
| Official baseline | 0.5000257 | 16 / 1 / 23 | 283.2 / 184.0 | 0.251 | 12.07 | 3.64 |
| Earlier own detector (v6) | 0.9752 | 26 / 2 / 12 | 200.25 / 168.5 | 0.610 | 6.00 | 3.19 |
| **FastStep-Fusion** | **0.19943460553660383** | **31 / 3 / 6** | **106.7 / 1.0** | **0.639** | **5.66** (n=20) | **3.23** (n=34) |
| *Change vs official baseline* | — | *valid +93.8% (40% → 77.5%), missed −73.9%* | *mean −62.3%, median −99.5%* | *+154.6%* | *−53.1%* | *−11.3%* |

All three systems are scored on the same split by the same official gated harness and latency rule; see [How the numbers are measured](#3-how-the-numbers-are-measured). Over the 31 valid detections, FastStep-Fusion's mean latency is 18.55 lines (median 0.0). Clean false alarms on the 10 clean validation scans: 1/10 official baseline, 1/10 earlier v6, 2/10 FastStep-Fusion (`val_001`, `val_024`; pooled 2/40 = 5.0%, 0/30 on train); premature alerts on the 40 degraded scans: 1, 2 and 3. On a fresh-seed synthetic holdout (80 scans, never used for selection) FastStep-Fusion reaches 59/0/5, mean 70.625 / median 1.0 lines, macro-F1 0.6753, clean false alarms 4/16.

## 1. The problem

An SPM/AFM image is acquired line by line. If the probe tip degrades during a scan, every later line is distorted: features broaden (gradual blunting), duplicate (double tip), or the topography shifts (abrupt fracture, debris pickup). In a finished image the damage may look obvious; during the scan most of the image does not exist yet, and a sudden row-to-row change could be a real feature on the sample. The task is a strictly causal online algorithm that, as each trace/retrace row of a 1024-line scan arrives:

1. outputs a degradation probability per line and flags the onset line as early as possible (primary criterion: mean and median detection latency; clean-scan false-alarm rate ≤ 5%),
2. classifies the damage as gradual blunting, abrupt fracture, double tip, debris pickup, or clean,
3. after the scan, reconstructs the effective tip radius per line and the deconvolved surface.

The official harness enforces causality by re-streaming a scan with a decoy cut and requiring a bit-identical prefix; only the post-scan `finalize()` call sees the whole scan. The participant runtime provides NumPy, SciPy and the standard library only, so learned models are exported to NumPy arrays and inference is NumPy/SciPy-only (no PyTorch, no scikit-learn, no joblib at inference time).

## 2. Method

Four causal evidence channels are mapped to one calibrated probability by a shared-exceedance rule; a trigger-aligned classifier and post-scan reconstruction run at the end of the scan.

- **01 · Tip geometry (morphological cascade).** Two online feature blocks (105 features from apparent log-radius, sharpness and trace–retrace series; 53 from residual levels at 12 radius rungs) feed exported HistGradientBoosting models evaluated by a NumPy tree evaluator. It detects gradual blunting well and reacts slowly to abrupt changes.
- **02 · Line-to-line change (FastStep physics branch).** Persistent row-to-row step statistics on the contact profile `z = min(trace, retrace + offset)`, with guards against scene edges, drift and one-row spikes. Gives 0–1-line latency on abrupt events.
- **03 · Row sequence (SynthSeq).** A streaming 5-class MLP (477 → 96 → 48 → 5) over 39 causal per-row features × 12 memory blocks plus 9 context features, trained on 1,200 synthetic 384-line strips (60% analytic surfaces, 40% procedural look-alike surfaces) and the 150 public training scans. Its logit margin is admitted only after three consecutive rows above a train-calibrated floor.
- **04 · Double tip (GhostSolo).** A shifted cross-row correlation and two-block persistence model trained on 240 simulated double-tip / clean strips, gated on the base evidence so it can only add evidence where the base channels have already approached their operating point.
- **Shared-exceedance fusion (Fusion2).** The base channels are normalised by their training operating points, `e_base(y) = max(p_v6(y)/0.9752, p_fast(y)/0.4555)`; the sequence and ghost experts enter as exceedance terms `e_seq`, `e_gsolo` only after their gates. Then `E(y) = max(e_base, e_seq, e_gsolo)` and `p_deg(y) = min(0.19640494 · E(y), 1.0)` for `y ≥ 103`. Constants are fixed on training statistics; `TAU = 0.19943460553660383` is the official pooled-40 clean calibration (2/40 = 5% false-alarm budget). Full equations are in [docs/DETAILED_RESULTS.md](docs/DETAILED_RESULTS.md).
- **Trigger-aligned classifier.** At the last line, a 530-feature vector at the alarm anchor (484 anchor-aligned shape/context/expert features plus 46 fusion, sequence and compatibility features) feeds a 530 → 64 → 32 → 4 MLP blended (weight 0.15) with a frozen HistGBDT; four damage-class probabilities are returned with `p(clean) = 1 − p_deg` at the last line.
- **Reconstruction (`finalize()`).** Per-line tip radius from two exported HistGBDT regressors fitted with a shape-constrained monotone curve (rolling median + constrained ramp, clipped to [2, 80] nm), then a Villarrubia erosion deconvolution with a round-tip kernel (shape-fit kernel for predicted blunting/fracture, otherwise a time-constant kernel).

![Method overview](figures/fig1_method.png)

*Four causal evidence streams feed one shared exceedance map into `p_deg(y)`; the classifier names the damage at the alarm line and reconstruction runs after the scan. Equations are typeset from the constants in [docs/DETAILED_RESULTS.md](docs/DETAILED_RESULTS.md).*

## 3. How the numbers are measured

- **Same split and scorer for the comparison table.** Official baseline, earlier own detector (v6) and FastStep-Fusion are all scored by the organizers' `score.py` / `metrics.py` on the validation split (50 scans: 40 degraded, 10 clean; 10 per damage class) from gated runs. Train and holdout results are reported separately and labelled with their protocol.
- **Trigger outcomes and latency.** The alarm line is the first line `y ≥ 103` with `p_deg(y) ≥ τ`, or no alarm. On a degraded scan the first alarm is *valid* if it falls at or after the true onset `y0`, *premature* if it fires before `y0`, and *missed* if none fires. Latency is `y* − y0` for valid triggers; missed and premature triggers are charged `1024 − y0` lines, as in the official scorer. The table's mean and median are over all 40 degraded scans; latency over valid detections only is reported separately (18.55 / 0.0 lines for FastStep-Fusion over its 31 valid triggers; 108.69 / 104.5 for the baseline over its 16).
- **Thresholds.** Official baseline: its default `τ = 0.5000257179162494`. Earlier own detector (v6): `τ = 0.9752239588496892` (0.9752 in the table), from `score.py calibrate` on the pooled 40 clean train+val scans. FastStep-Fusion: `τ = 0.19943460553660383`, the same official calibration applied to its predictions on the pooled 40 clean scans (30 train + 10 validation; 2/40 = 5.0% FAR).
- **Macro-F1** is over all five labels, including clean. Radius RMSE covers classes 1–2 (n=20 validation). Surface RMSE covers the 34 analytic degraded validation scans, the only scans with locally verifiable surface truth; the official baseline's surface RMSE over all 40 degraded validation scans is 3.19 nm and is not directly comparable to the 34-scan subset.
- **In-sample and fresh rows are labelled.** The 150-scan train row is in-sample for the full sequence and classifier models and is not a generalization estimate. The fresh-seed synthetic holdout (80 scans) was scored through the official raw harness with the causality audit. Blind-test labels are hidden; no blind scores are claimed.
- **Inference dependencies differ by row.** The official baseline and FastStep-Fusion are NumPy/SciPy-only; the v6 row required joblib/scikit-learn at inference and could not run in the organizers' pinned runtime.

## 4. Results

Headline numbers are in [Core results](#core-results) above. Per class on validation (valid / premature / missed of 10; mean / median latency in lines; F1):

| damage type | valid / premature / missed (of 10) | mean / median latency (lines) | F1 |
|---|---|---|---|
| 1 gradual blunting | 7 / 1 / 2 | 175.6 / 128.0 | 0.737 |
| 2 abrupt fracture | 9 / 0 / 1 | 22.0 / 0.0 | 0.667 |
| 3 double tip | 7 / 0 / 3 | 166.2 / 4.0 | 0.421 |
| 4 debris pickup | 8 / 2 / 0 | 63.1 / 0.5 | 0.706 |

The two validation clean false alarms are `val_001` (alarm at line 168, peak 0.900 at line 474) and `val_024` (alarm at line 273, peak 0.430 at line 514); with 8 of 10 clean scans correct, clean F1 is 0.667.

| split | protocol | valid / prem / miss | mean / median latency (lines) | clean FA | macro-F1 | radius RMSE (nm) | surface RMSE (nm) |
|---|---|---|---|---|---|---|---|
| train, 150 scans (120 degraded) | official gated harness; **in-sample** for the full models | 97 / 6 / 17 | 113.09 / 5.0 | 0/30 | 0.8486 | 5.73 (n=60) | 2.80 (n=104) |
| train, offline out-of-fold reference | not a harness run; fold models only | 100 / 6 / 14 | 110.3 / 3.5 | — | 0.6722–0.7256 | — | — |
| fresh synthetic holdout, 80 scans (64 degraded) | official raw harness + causality audit; unseen seeds, never used for selection | **59 / 0 / 5** | **70.625 / 1.0** | **4/16** | **0.6753** | **4.86** (n=32) | **3.67** (n=64) |

Additional figures: [fig3 validation results](figures/fig3_results_panel.png) (headline gains and per-class F1: clean 0.67, blunting 0.74, fracture 0.67, double tip 0.42, debris 0.71 — read from `reports/v7_2_official_results.json`) and [fig4 reconstruction and clean false alarms](figures/fig4_reconstruction_and_failures.png); captions and provenance are in [figures/README.md](figures/README.md).

## 5. After the alarm

After the scan, the same detector estimates the effective tip radius on every line and deconvolves the surface beneath it. On validation, radius RMSE is 5.66 nm (median 5.16 nm) against 12.07 nm for the official baseline — 53.1% lower error — with class-1 4.66 nm and class-2 6.67 nm (amplitude bias dominates). The deconvolved surface reaches 3.23 nm RMSE (median 1.25 nm) against 3.64 nm for the baseline (−11.3%), and by damage type 1.53 nm for blunting, 1.67 nm for fracture, 3.57 nm for double tip and 6.56 nm for debris pickup; a single round-tip erosion cannot invert a second apex or debris lobes. For example, on `val_021` (blunting, onset 831) the reconstructed radius follows the true growth to 24.75 nm (estimate 23.75 nm at the last line; post-onset RMSE 0.89 nm versus 1.46 nm for the baseline), and on `val_040` (abrupt fracture at 5 nm/px) the deconvolved surface matches the reference with post-onset RMSE 1.48 nm (r = 0.998).

## 6. Verification

- **Causality and determinism.** The official decoy-replay audit passed on 80/80 holdout scans (one decoy cut per scan, 0 defaulted, bit-identical prefix); streaming outputs match the offline arrays (validation max |Δp| = 3.1e-6, 0/50 trigger differences; holdout 1.6e-6, 0/80). Inference is deterministic and repeated runs are identical.
- **Fresh synthetic holdout.** 80 scans with unseen simulator seeds, never used for model or threshold selection: 59 / 0 / 5, mean 70.625 / median 1.0 lines, macro-F1 0.6753, clean false alarms 4/16, radius RMSE 4.86 nm (n=32), surface RMSE 3.67 nm (n=64).
- **NumPy/SciPy-only CPU runtime.** About 44 s per scan (validation mean 43.92 s; 43.9–50.1 s across gated runs with 4–5 workers under CPU contention). A standalone 1024-line scan takes 32.4 s with `blocked_modules_used = NONE` when torch, scikit-learn, joblib and pandas are made unimportable. Per-line streaming (~15–30 ms/line) is faster than AFM acquisition (1–2.5 Hz), but total-timeout limits on a hidden harness remain a practical risk.
- **Shipped checks.** `python scripts/verify_results.py` re-checks the shipped reports, `TAU`, audit status and import guard (47 passed, 0 failed, 1 optional blind-file check skipped); the validation, train and holdout scores come from the organizers' `score.py` / `metrics.py`, and the certification pass in [reports/final_certification_310.md](reports/final_certification_310.md) re-derived them from the frozen run outputs.

## 7. What holds and what doesn't

- **Clean false alarms sit at the calibration boundary.** Pooled public clean FAR is 2/40 = 5.0%, exactly the budget: validation 2/10 (`val_001` at line 168, `val_024` at line 273), train 0/30. On the fresh synthetic holdout, 4 of 16 clean scans false-alarm (25%): `scan_syn_02020`, `02045`, `02070` were already triggered by the base detector and `02075` is admitted by the sequence/ghost gate. On the blind set 39/50 scans are flagged as degraded; hidden clean scans among them are the main blind-set risk. Reducing those interruptions is the next priority.
- **Some alarms are early or absent.** On validation, 3 of the 40 degraded scans alarm before the true onset (1 for the baseline) and 6 are missed (23 for the baseline); the gain in mean latency comes from both fewer misses and faster valid alarms (valid-only 18.55 / 0.0 lines versus 108.69 / 104.5).
- **Classification accuracy is mid-range.** Validation macro-F1 is 0.639 against a 0.72 stretch target. Double tip (class 3) F1 is 0.421: 4 of 10 correct, 3 missed, 3 predicted as fracture. Non-analytic transfer is weak: on validation, analytic-surface scans are classified correctly 68.3% of the time (28/41) versus 44.4% (4/9) for non-analytic scans; source-grouped CV out-of-fold is 0.632 and leave-source-out accuracy is 0.20 on the 15 non-analytic degraded train scans. On experimental-like hidden scans, F1 would be lower.
- **Train metrics are in-sample.** The runtime train run uses the full sequence and classifier models, so 97/6/17 and macro-F1 0.8486 are not generalization estimates. The offline out-of-fold reference is 100/6/14, mean 110.3, median 3.5, macro-F1 0.6722–0.7256. Validation and the fresh holdout are the generalization evidence; both are small (one validation scan = 2% F1; one clean validation scan = 10% validation FAR).
- **Reconstruction is imperfect.** Radius RMSE 5.66 nm misses the 4.5 nm stretch target (class-2 amplitude bias dominates); surface RMSE (3.23 nm validation, 3.67 nm holdout) is slightly worse than the earlier v6 detector on validation (3.19 nm) and kernel-limited for double tips and debris. One training scan (`scan_train_146`) fails its manifest surface checksum and is excluded from the sha-verified surface n=104 (2.80 nm).
- **Fusion-search disclosure.** During the search over Fusion2 candidate configurations, validation metrics were printed alongside training metrics. Candidate ranking used train-only keys and final constants were fixed from train clean/pre-onset statistics plus the official pooled-40 calibration rule; validation was not used to choose thresholds, but its visibility during the search is disclosed. Details in [docs/AUDITS.md](docs/AUDITS.md).

## 8. Quickstart

Requirements: Python 3.10+ (tested on CPython 3.12.10), `numpy` and `scipy` (NumPy/SciPy-only inference; no PyTorch, no scikit-learn, no joblib at inference time). No GPU, no network.

```bash
git clone https://github.com/AIxiaolong275/mic-hackathon-3-310-spm-tip-degradation.git
cd mic-hackathon-3-310-spm-tip-degradation
python -m pip install -r requirements.txt      # numpy==2.3.5, scipy==1.18.1
python scripts/verify_results.py               # checks the shipped report numbers and import guard; ~2 s
python demo_quickstart.py                      # streams a built-in synthetic 1024-line scan; ~20-45 s
```

`demo_quickstart.py` streams [examples/demo_scan_fracture.npz](examples/demo_scan_fracture.npz), a **synthetic** scan generated by the authors with the organizers' simulator (abrupt fracture injected at line 249), one row at a time. It prints `p_deg(y)`, the alarm line, the class probabilities and the post-scan reconstruction; the injected event is used only for the printed latency note and is not passed to the detector.

```
ALARM        : flagged degraded at line y* = 249  (p_deg = 0.4310)
class probs  : 0:clean=0.7989  1:gradual blunting=0.0062  2:abrupt fracture=0.1155  3:double tip=0.0732  4:debris pickup=0.0061
PREDICTED    : class 2 = abrupt fracture
note         : injected onset line 249; alarm latency = 0 lines
stream time  : 15.4 s for 1024 lines (15.0 ms/line)    # timings vary with CPU load
reconstruction (finalize, post-scan):
  tip radius  : line 248: 10.76 nm -> line 249: 10.84 nm -> last line: 12.44 nm  (max 12.44 nm)
```

Using the detector directly on a scan (trace and retrace are `(1024, 1024)` height maps in nm):

```python
import sys; sys.path.insert(0, "submission_v7")
import numpy as np
from detector_v7 import Detector, TAU

trace, retrace = ...                      # np.load(...)["height_trace"], ["height_retrace"]
det = Detector({"pixel_size_nm": 1.0, "n_lines": 1024, "n_columns": 1024,
                "nominal_R0_nm": 2.0, "nominal_alpha_deg": 15.0})
p_deg = np.empty(1024)
for y in range(1024):
    p, class_probs = det.step(y, trace[y], retrace[y])   # strictly causal: rows 0..y only
    p_deg[y] = p
out = det.finalize()                      # post-scan: {"tip_radius_per_line", "surface"}
alarm = np.flatnonzero(p_deg >= TAU)
alarm_line = int(alarm[0]) if alarm.size else -1
predicted_class = 0 if alarm_line < 0 else 1 + int(np.argmax(class_probs[1:]))
# classes: 0 clean, 1 gradual blunting, 2 abrupt fracture, 3 double tip, 4 debris pickup
```

Integration notes: `p_deg(y)` is forced to 0 for `y < 103` (the challenge bounds onset to lines 103..921, so the first 103 lines serve as a clean reference). `p_deg(y)` is an instantaneous evidence score and need not be monotone after the first crossing; the alarm line is the first `y` with `p_deg(y) >= TAU`. `class_probs` are finalised at the last line; intermediate lines return a provisional `[1 − p_deg, p_deg/4, …]`. `finalize()` returns `tip_radius_per_line` (1024 float32 nm) and `surface` (1024 × 1024 float32 nm). `scripts/verify_results.py` runs 47 checks on the shipped reports (one optional blind-file check is skipped because the blind file is not redistributed).

## 9. Reproduce the blind submission

Run from the extracted root of the organizers' blind-test package (not redistributed here). This is the command described in the blind-test submission note; `submission_v7/` goes on `PYTHONPATH`, and the environment is the participant runtime: CPython 3.12 with the pinned NumPy and SciPy (no extra packages, no scikit-learn, pandas, joblib, PyTorch or network access).

```bash
PYTHONPATH=submission_v7 sh setup_env.sh python code/evaluation/blind_submit.py \
  --detector detector_v7:Detector \
  --manifest data/blind_test/manifest.json --scans data/blind_test \
  --out predictions_v7.csv --tau 0.19943460553660383
```

- On Windows use `setup_env.cmd`. One 1024-line scan takes about 40–50 s on one CPU core. The 50 blind scans were run as 4 manifest shards (`submission_v7/run_blind_sharded.py`, invoked with `--detector detector_v7:Detector --tau 0.19943460553660383 --shards 4`, 317 s wall) and merged in manifest order; the helper's defaults already target `detector_v7:Detector` and this τ, and the flags can be given explicitly as above. Serial execution is equivalent and deterministic.
- Expected output: 8,556 bytes, 50 data rows + header, 12 columns in template order, MD5 `d5a3a59b77d5597b788c0336ee33e13e`, SHA-256 `3db5b3dccb7873ee46e9dbbc17263f140d2fa58ecfb671d82f6bd1f588733774`. The prediction file and blind data are not shipped here; placing `predictions_v7.csv` beside `scripts/verify_results.py` enables an optional checksum and format check. Blind summary: 39/50 scans flagged as degraded (clean 11, blunting 9, fracture 9, double tip 10, debris 11); onset median 462, mean 473.0 lines. Labels are hidden and no blind scores are claimed.

## 10. Repository layout

```
README.md                         this file
LICENSE                           MIT licence (our code)
ATTRIBUTION.md                    data, simulator, baseline attribution and licences
CITATION.cff                      citation metadata
requirements.txt                  numpy + scipy (inference); training extras noted as optional
demo_quickstart.py                streams a built-in synthetic scan; prints p_deg, alarm, class, reconstruction
submission_v7/                    self-contained runtime package (NumPy/SciPy-only inference; ~9 MB with models)
  detector_v7.py                  entry point: class Detector (step / finalize), TAU
  detector_core.py, online_*.py   morphological feature pipeline and expert channels
  faststep.py, fast_abrupt.py     physics 0-1-line step branch and abrupt row features
  fusion2.py, fusion2_calib.json  shared-exceedance causal fusion and constants
  synthseq/                       row-sequence MLP (features, stream, model_numpy, models/*.npz)
  ghost.py, ghost_feats.py, ghost_model_synth0.npz   double-tip ghost expert
  classifier2.py, classifier_features.py, online_expert.py, v6_cls.py   trigger-aligned classifier and features
  classifier.py, classifier_hgb.npz, classifier_v6_synth.npz   earlier classifier kept as fallback
  recon_v7.py, radius_features.py, radius_v1/v2_model.npz   radius and surface reconstruction
  det_synth_v1/v2/v3_model.npz    exported morphological-cascade HistGBDT models
  hgb_fast.py, export_gbdt.py     NumPy HistGBDT evaluator and export helper
  run_blind_sharded.py            parallel shard runner for the official blind command (pass --detector/--tau)
  README_v7_2.md, SUMMARY_3.10_v7.md, ATTRIBUTION.md, LICENSE   technical notes and licence
scripts/verify_results.py         asserts shipped results, TAU, audit status, import guard
examples/                         synthetic 1024x1024 demo scan and description
figures/                          fig1 method, fig2 hero, fig3 results, fig4 recon/failures, README.md
reports/                          official score/calibration JSONs, v7_2_official.md, certification, blind contract
training/                         scripts that produced the models (README.md explains data and caches)
legacy_v6/                        earlier v6 submission (joblib/scikit-learn); superseded, not used by this detector
docs/                             Final_Report.pdf (source in report_source/), Final_Video.mp4 ("71 Lines Earlier"), Final_Subtitles.srt,
                                  DETAILED_RESULTS.md, AUDITS.md
```

## 11. Data and attribution

- **Organizers' Challenge 3.10 participant package** (digital-twin simulator, evaluation harness, baseline and gated scans): not redistributed here; its own terms apply. The simulator was used locally to generate our synthetic training strips/scans and the fresh-seed holdout.
- **Public training split** (150 labelled scans from the challenge release): used to train the sequence and classifier modules and for threshold calibration. Not redistributed here.
- **`afMLevel-data`** (Heath-AFM-Lab, CC BY 4.0): experimental AFM scans included inside the official participant package; not redistributed here. **SimuScan** surfaces and the official analytic surface kinds are as distributed in the participant package.
- **Our own outputs:** `examples/demo_scan_fracture.npz` and all synthetic training/holdout scans were generated with the organizers' simulator by our scripts (`training/synth_gen.py`, `training/make_synth_holdout.py`), including 40% procedural look-alike surfaces written by us for the sequence/ghost strips. No organizer blind data or labels are shipped or were used for tuning.
- **Adapted official baseline functions.** The morphological cascade adapts mathematical definitions from the official baseline (`apparent_log_radius`, `level_image`, `erode_rows`, `cone_sphere_kernel`, `cap_profile`, `opening_1d`, `upsample`, `combine_channels`), rewritten for this submission; the official terms govern those functions. See [ATTRIBUTION.md](ATTRIBUTION.md).

## 12. AI-assistance disclosure

Research, code, model training scripts, figures and written documentation in this repository were produced by Team MoteForge (Peter Zhou, Houxi Zhou) together with AI coding agents under the team's direction; the team members are responsible for all content. An independent AI review pass re-ran the official evaluation harness, threshold calibration, causality replay, runtime guard and blind-file contract checks before release. The project film "71 Lines Earlier" uses synthetic narration and music generated with SeedAudio 1.5 (ByteDance Volcengine Ark), disclosed in the video credits. All work was done during the hackathon (December 2026); no pre-hackathon material, no pretrained models, no hidden-test labels and no other teams' code or data were used. No other hackathon entry is named, copied or benchmarked here.

## 13. Licence and citation

- **Our code and models:** MIT License, see [LICENSE](LICENSE).
- **Organizers' participant package, simulator, baseline functions and challenge data:** not redistributed here; their own terms apply. Adapted baseline definitions are attributed in [ATTRIBUTION.md](ATTRIBUTION.md).
- **`afMLevel-data`:** CC BY 4.0 (Heath-AFM-Lab), as included in the official package.
- **Citation:** see [CITATION.cff](CITATION.cff). If you use this code or these results, cite the repository, Team MoteForge (Peter Zhou, Houxi Zhou), and the 3rd Machine Learning for Microscopy Hackathon, Challenge 3.10.
