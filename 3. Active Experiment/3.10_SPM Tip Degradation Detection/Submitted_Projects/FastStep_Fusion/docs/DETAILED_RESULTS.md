# Detailed results and method notes

This document holds the full results tables, method constants and reproduction details behind
[../README.md](../README.md). The underlying artifacts are the official score JSONs and audit
reports in [`../reports/`](../reports/); every headline number is also asserted by
`python scripts/verify_results.py`. All inference in `submission_v7/` is NumPy/SciPy-only
(no PyTorch, no scikit-learn, no joblib at inference time), deterministic and strictly causal:
row `y` uses rows `0..y`, and only `finalize()` sees the whole scan.

## 1. Protocol summary

- **Official harness.** All scores use the organizers' Challenge 3.10 `code/evaluation/score.py`
  and `metrics.py`. Validation (50 scans) and train (150 scans) were scored from gated
  prediction runs; the fresh-seed synthetic holdout (80 scans) was scored through the raw
  harness path with `--audit-cuts 1` (one decoy replay per scan).
- **Threshold.** `TAU = 0.19943460553660383` is the output of `score.py calibrate` on the pooled
  40 clean scans (30 train + 10 validation; allowed false alarms `floor(0.05 * 40) = 2`;
  `tau = nextafter(third-highest clean peak, +inf)`). It is embedded in
  `submission_v7/detector_v7.py` and passed to every scoring run.
- **Alarm rule.** The alarm line `y*` is the first line `y >= 103` with `p_deg(y) >= TAU`, or
  no alarm. Latency is `y* - y0` for valid triggers; missed and premature triggers are charged
  `1024 - y0` lines. The allowed onset range is lines 103..921; the first 103 lines serve as
  the clean reference.
- **Class rule.** Predicted class is 0 (clean) if untriggered, otherwise
  `1 + argmax(class_probs[1:4])` at the last line. Macro-F1 is over all five labels including
  clean.
- **Reconstruction.** Radius RMSE is evaluated on classes 1-2 (the classes with a radius truth)
  and surface RMSE on analytic degraded scans, post-onset, mean offset removed. Surface truth
  is sha256-verified against the manifests for validation and train.

## 2. Validation (50 scans: 40 degraded, 10 clean; gated harness, tau = 0.19943460553660383)

| metric | value |
|---|---|
| valid / premature / missed (of 40) | **31 / 3 / 6** |
| latency mean / median, all 40 degraded | **106.725 / 1.0 lines** |
| latency mean / median, 31 valid triggers only | 18.55 / 0.0 lines |
| macro-F1 (5 classes) | **0.639422** |
| F1 by class (0..4) | [0.6667, 0.7368, 0.6667, 0.4211, 0.7059] |
| clean false-alarm rate | 2/10 = 0.200 (pooled 2/40 = 5.0%) |
| radius RMSE, classes 1-2 | n=20, mean **5.663 nm**, median 5.161 nm |
| surface RMSE, analytic degraded | n=34, mean **3.230 nm**, median 1.249 nm |

Clean false alarms: `scan_val_001` (trigger 168, peak 0.9000 at line 474, predicted class 3;
SimuScan bacteria surface) and `scan_val_024` (trigger 273, peak 0.4302 at line 514, predicted
class 3; analytic pores).

### Per-class detection and latency (validation)

| class | n | valid | premature | missed | mean latency | median latency | valid median | valid <= 3 lines | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 1 gradual blunting | 10 | 7 | 1 | 2 | 175.6 | 128.0 | 68.0 | 1 | 0.737 |
| 2 abrupt fracture | 10 | 9 | 0 | 1 | 22.0 | 0.0 | 0.0 | 9 | 0.667 |
| 3 double tip | 10 | 7 | 0 | 3 | 166.2 | 4.0 | 0.0 | 5 | 0.421 |
| 4 debris pickup | 10 | 8 | 2 | 0 | 63.1 | 0.5 | 0.0 | 8 | 0.706 |

Confusion matrix (true rows 0..4, predicted columns 0..4):

```
true 0 (clean)   : 8 0 0 2 0
true 1 (blunting): 2 7 1 0 0
true 2 (fracture): 1 0 7 1 1
true 3 (dbl tip) : 3 0 3 4 0
true 4 (debris)  : 0 2 0 2 6
```

## 3. Train (150 scans: 120 degraded, 30 clean; gated harness; in-sample)

The runtime train run uses the full sequence and classifier models, so these numbers are
in-sample and are not generalization estimates.

| metric | value |
|---|---|
| valid / premature / missed (of 120) | 97 / 6 / 17 |
| latency mean / median, all 120 degraded | 113.092 / 5.0 lines |
| latency mean / median, 97 valid triggers only | 37.62 / 0.0 lines |
| clean false-alarm rate | 0/30 (highest clean peak `scan_train_069` 0.197570 at line 661) |
| macro-F1 (5 classes) | 0.848552 (in-sample) |
| F1 by class (0..4) | [0.7792, 0.8772, 0.8772, 0.7600, 0.9492] |
| radius RMSE, classes 1-2 | n=60, mean 5.728 nm, median 4.375 nm |
| surface RMSE, analytic degraded | n=105, mean 2.776 nm; n=104 sha-verified, mean 2.796 nm, median 1.776 nm |

| class | n | valid | premature | missed | mean latency | median latency |
|---|---|---|---|---|---|---|
| 1 gradual blunting | 30 | 25 | 1 | 4 | 137.3 | 70.5 |
| 2 abrupt fracture | 30 | 26 | 1 | 3 | 62.8 | 0.0 |
| 3 double tip | 30 | 20 | 0 | 10 | 191.2 | 75.0 |
| 4 debris pickup | 30 | 26 | 4 | 0 | 61.0 | 0.0 |

Confusion matrix:

```
true 0 (clean)   : 30  0  0  0  0
true 1 (blunting):  4 25  1  0  0
true 2 (fracture):  3  1 25  0  1
true 3 (dbl tip) : 10  1  0 19  0
true 4 (debris)  :  0  0  1  1 28
```

`scan_train_146` (debris on an analytic pores surface) has a manifest `surface_sha256` that does
not match the regenerated analytic surface; excluding it gives the sha-verified train surface
n=104 (mean 2.796 nm, median 1.776 nm). Radius truth is unaffected.

### Offline out-of-fold reference (train)

An offline run with out-of-fold sequence models gives 100 / 6 / 14, mean latency 110.32 lines,
median 3.5, macro-F1 0.6722 (seed 0) and 0.7256 (seed 1). The difference from the runtime
97 / 6 / 17 comes from a few weak `raw_seq` values near the sequence gate flipping between
fold and full models (5 scans flip trigger presence; 28 of 120 degraded scans shift latency).
This is expected for in-sample train evaluation; validation and holdout are unaffected.

## 4. Fresh-seed synthetic holdout (80 scans: 64 degraded, 16 clean; raw harness + audit)

The holdout was generated with unseen simulator seeds, was not used to select any model or
threshold, and was streamed through the official raw evaluation path with one decoy replay per
scan. `causality_audit = passed` on 80/80 scans.

| metric | value |
|---|---|
| valid / premature / missed (of 64) | **59 / 0 / 5** |
| latency mean / median, all 64 degraded | **70.625 / 1.0 lines** |
| latency mean / median, 59 valid triggers only | 34.88 / 0.0 lines |
| clean false-alarm rate | **4/16 = 0.25** |
| macro-F1 (5 classes) | **0.675335** |
| F1 by class (0..4) | [0.7273, 0.7333, 0.6000, 0.6286, 0.6875] |
| radius RMSE, classes 1-2 | n=32, mean **4.857 nm**, median 3.885 nm |
| surface RMSE, analytic degraded | n=64, mean **3.667 nm**, median 2.364 nm |

Clean false alarms: `scan_syn_02020` (trigger 290, peak 0.4286, class 3), `scan_syn_02045`
(241, 0.4307, class 3), `scan_syn_02070` (116, 0.4290, class 3), `scan_syn_02075` (678, peak
1.0, class 4; admitted by the sequence/ghost gate on a clean scan). The first three were
already triggered by the base detector; the fourth is new to Fusion2.

| class | n | valid | premature | missed | mean latency | median latency | F1 |
|---|---|---|---|---|---|---|---|
| 1 gradual blunting | 16 | 15 | 0 | 1 | 117.4 | 54.0 | 0.733 |
| 2 abrupt fracture | 16 | 16 | 0 | 0 | 3.9 | 0.0 | 0.600 |
| 3 double tip | 16 | 13 | 0 | 3 | 146.8 | 1.0 | 0.629 |
| 4 debris pickup | 16 | 15 | 0 | 1 | 14.3 | 0.0 | 0.688 |

Confusion matrix (F1 per class in brackets: clean 0.727, blunting 0.733, fracture 0.600,
double tip 0.629, debris 0.688):

```
true 0 (clean)   : 12  0  0  3  1
true 1 (blunting):  1 11  3  0  1
true 2 (fracture):  0  2  9  2  3
true 3 (dbl tip) :  3  0  2 11  0
true 4 (debris)  :  1  1  0  3 11
```

## 5. Reconstruction error by true class (mean nm)

| split | radius c1 | radius c2 | surface c1 | surface c2 | surface c3 | surface c4 |
|---|---|---|---|---|---|---|
| validation | 4.658 | 6.667 | 1.528 | 1.672 | 3.572 | 6.557 |
| train | 4.610 | 6.847 | 1.619 | 2.509 | 2.826 | 4.370 |
| holdout | 4.539 | 5.176 | 2.425 | 3.488 | 4.829 | 3.924 |

Class 3/4 surface error is kernel-limited: a single round-tip erosion cannot invert a second
apex or debris lobes. The radius error is dominated by a class-2 amplitude bias; on validation
the radius RMSE is 4.658 nm for blunting and 6.667 nm for fracture (target 4.5 nm not met).

## 6. Comparison by system and ablation

All rows below were scored by the same official metric code; splits and thresholds are given
because they are not interchangeable.

| system | split | tau | clean FA | valid / prem / miss | mean / median latency | macro-F1 | radius RMSE | surface RMSE | inference |
|---|---|---|---|---|---|---|---|---|---|
| official baseline | val 50 | 0.5000257179162494 (default) | 1/10 | 16 / 1 / 23 | 283.2 / 184.0 | 0.2514 | 12.07 nm | 3.64 nm (34-scan subset) | NumPy/SciPy-only (official code) |
| earlier own detector (v6) | val 50 | 0.9752239588496892 (calibrated pooled 40) | 1/10 | 26 / 2 / 12 | 200.25 / 168.5 | 0.6102 | 6.000 nm | 3.191 nm | joblib/scikit-learn, 37-69 s |
| intermediate build (v6 + FastStep, earlier classifier) | val 50 | 0.9902673889921524 | 2/10 | 29 / 2 / 9 | 142.12 / 1.0 | 0.5617 | 5.663 nm | 3.263 nm | NumPy/SciPy-only, ~35 s |
| Fusion2 + earlier classifier (v1) | val 50 | 0.199434606942551 | 2/10 | 31 / 3 / 6 | 106.73 / 1.0 | 0.6194 | 5.663 nm | 3.270 nm | NumPy/SciPy-only |
| **FastStep-Fusion (Fusion2 + classifier2)** | val 50 | **0.19943460553660383** | **2/10** | **31 / 3 / 6** | **106.73 / 1.0** | **0.6394** | **5.663 nm** | **3.230 nm** | **NumPy/SciPy-only, ~32-50 s** |
| earlier own detector (v6) | train 150 | 0.9752239588496892 | 2/30 | 75 / 9 / 36 | 226.96 / 126.0 | 0.5796 | 5.953 nm | 2.742 nm | joblib/scikit-learn |
| earlier own detector (v6) | holdout 80 | 0.9752239588496892 | 0/16 | 44 / 1 / 19 | 209.59 / 51.0 | 0.6020 | 4.995 nm | 3.617 nm | joblib/scikit-learn |
| **FastStep-Fusion** | train 150 | 0.19943460553660383 | 0/30 | 97 / 6 / 17 | 113.09 / 5.0 | 0.8486 (in-sample) | 5.728 nm | 2.796 nm (n=104) | NumPy/SciPy-only |
| **FastStep-Fusion** | holdout 80 | 0.19943460553660383 | 4/16 | 59 / 0 / 5 | 70.63 / 1.0 | 0.6753 | 4.857 nm | 3.667 nm | NumPy/SciPy-only |

Notes:
- The earlier own detector (v6) was measured in its own run with its own calibrated threshold;
  its inference needs joblib/scikit-learn/pandas and is not NumPy/SciPy-only. Its validation
  row is a reference point, not a same-dependency baseline.
- The v6 full-40 validation surface RMSE is unknown (6 non-analytic degraded scans lack local
  truth); the 3.64 nm baseline figure is on the same 34 analytic degraded scans as the other
  rows, while the official full-40 validation baseline surface RMSE is 3.19 nm.
- Classifier2 versus the earlier classifier v1 at the same Fusion2 triggers: validation
  macro-F1 +0.020 (0.6194 to 0.6394), holdout +0.007 (0.6680 to 0.6753), holdout surface
  0.063 nm worse.
- FastStep-Fusion versus the official baseline (validation): +15 valid, -17 missed, mean latency
  -62%, median -183 lines, macro-F1 +0.388, radius -53%, surface -11% on the 34-scan subset.

## 7. Method details and constants

### Fusion2 (`submission_v7/fusion2.py`, `fusion2_calib.json`)

```
e_base(y)  = max(p_v6(y) / 0.9752239584922792, p_fast(y) / 0.45550024509429937)
raw_seq(y) = log(sum(class_probs_seq[1:]) / max(class_probs_seq[0], 1e-300))
run_seq(y) = 3 consecutive rows with raw_seq >= 7.390645734881858
e_seq(y)   = TAU_E + (raw_seq(y) - 7.390645734881858)     if run_seq(y) else 0
e_gsolo(y) = TAU_E + (raw_gsolo(y) - 3.5)                 if raw_gsolo(y) >= 3.5 and
                                                             cummax_{t<=y} e_base(t) >= 0.7895214406122943 else 0
TAU_E      = 1.0154256233657182
E(y)       = max(e_base(y), e_seq(y), e_gsolo(y))
p_deg(y)   = 0 if y < 103 else min(E(y) * 0.19640493833660347, 1.0)
TAU        = 0.19943460553660383
```

- **Morphological cascade.** `detector_core.lr_rich` computes the apparent log-radius, 12
  radius-rung residual levels and noise sigma. `OnlineFeatures` (105 features) and
  `OnlineLevelFeatures` (53 features) feed exported HistGBDT models `det_synth_v2` and
  `det_synth_v3` (NumPy tree evaluator `hgb_fast.py`); `p_v6(y) = max(p2, p3)` for `y >= 103`.
- **FastStep physics branch.** `faststep.py` computes persistent row-difference statistics on
  the contact profile and returns `p_fast(y)` (0 for `y < 103`).
- **SynthSeq.** `synthseq/` computes 39 causal row features x 12 memory blocks plus 9 context
  features and runs a 5-class MLP (`477 -> 96 -> 48 -> 5`, `synthseq/models/synthseq_mlp.npz`).
- **GhostSolo.** `ghost.py`, `ghost_feats.py` and `ghost_model_synth0.npz` compute a shifted
  cross-row correlation / two-block persistence logit `raw_gsolo(y)`.
- **Classifier2.** At the last line, the anchor is the first crossing `p_deg >= TAU` clamped to
  `[103, 1020]`, or the argmax on lines 103..1023 if untriggered. The 530 features at the
  anchor are 484 anchor-aligned shape/context features (319 from
  `classifier_features.extract` plus 165 expert-channel features from `online_expert.ExpertRows`)
  and 46 Fusion2 extras (evidence channels around the anchor, SynthSeq probabilities at the last
  line and anchor, v6 last-line class probabilities from `v6_cls.py` + `v6_cls_model.npz`, and
  frozen v6-synthetic classifier probabilities on 63 v6 anchor features). A `530 -> 64 -> 32 -> 4`
  MLP (L2 alpha 3) is blended with weight 0.15 with a frozen v6-synthetic HistGBDT.
  `probs[0] = 1 - p_last`, `probs[1:] = p_last * q` (normalised), with `p_last = p_deg[-1]`.
- **Recon v7.** Per-line radius from exported `radius_v1`/`radius_v2` HistGBDT models on causal
  radius features, a shape-constrained monotone fit (rolling median + least-squares ramp clipped
  to [2, 80] nm), and a Villarrubia erosion deconvolution (ladder 1.25, depth 12 nm; shape-fit
  kernel when the predicted class is 1 or 2 and the ramp r2 >= 0.4, else a time-constant
  kernel).
- **Training-time convention.** For scans whose Fusion2 anchor equals the base-fusion anchor
  (84% of validation), the v6 compatibility features `x_q6_*` follow the frozen interleaved
  feature order; for moved anchors they follow the grouped order. The runtime reproduces this
  convention exactly so that validation outputs match the trained model; a clean retrain would
  remove it (4 of 530 features, ensemble weight 0.15).

## 8. Training data and model production

- **Synthetic scans.** `training/synth_gen.py` draws 1024-line scans from the organizers'
  simulator (indices 0..1999, balanced five classes, six analytic surface kinds, 1 and 5 nm/px)
  with exact onset, class, per-line radius and surface truth. The detector HistGBDT models
  were trained on these synthetic scans only.
- **Fresh holdout.** `training/make_synth_holdout.py --n 80 --start 2000` draws indices
  2000..2079 (64 degraded, 16 clean) with seeds disjoint from the training draws. They are
  written as raw `.npz` scans with manifest and truth and scored through the raw harness path.
- **Sequence strips.** `training/synthseq/generator.py` produces 1,200 + 100 synthetic 384-line
  strips (60% analytic surfaces, 40% procedural look-alike surfaces written by us).
  `training/synthseq/train.py` trains the row-sequence MLP on those strips plus the 150 public
  training scans with scan-grouped out-of-fold validation.
- **Ghost strips.** `training/ghost_strip_generator.py` produces 240 simulated double-tip /
  clean strips used to train the ghost expert.
- **Classifier2.** The feature builder and trainer operated on cached per-scan feature matrices;
  the 530 feature definitions are shipped in `submission_v7/classifier_features.py` and
  `submission_v7/online_expert.py`, and the weights in `submission_v7/classifier2_model.npz`.
  The classifier seed was frozen on train cross-validation.
- **Not shipped.** Caches, raw model-training workspaces, the Fusion2 candidate-grid search
  scripts, and intermediate variants (third classifier, standalone blunting expert, ghost
  ensemble, real-source ghost model) are omitted. `training/README.md` lists what is runnable
  and which environment variables point at the organizers' package.
- **Environment.** Reported models were trained with CPython 3.12.10, NumPy 2.3.5, SciPy
  1.18.1; scikit-learn 1.9.1, pandas 3.1.1 and joblib 1.6.0 were used for training only.
  Inference needs NumPy, SciPy and the Python standard library.

## 9. Blind-test summary

The 50-scan blind predictions (`predictions_v7.csv`) are submitted separately and not
redistributed; only aggregate statistics and contract checks are in
[`../reports/blind_validation.json`](../reports/blind_validation.json). Labels are hidden and
no blind scores are claimed.

| statistic | FastStep-Fusion | earlier own detector (v6) |
|---|---|---|
| flagged degraded / clean | **39 / 11** | 31 / 19 |
| predicted class counts (degraded) | c1 9, c2 9, c3 10, c4 11 | c1 11, c2 9, c3 3, c4 8 |
| onset median / mean / min / max | 462 / 473.0 / 119 / 902 | 521 / 550.6 / 171 / 997 |
| `p_deg_max` median / mean | 0.431 / 0.540 | 0.995 / 0.920 |

Degraded-flag agreement with v6 is 42/50 (84%); the FastStep-Fusion flag set is a strict
superset (8 scans newly flagged, 0 dropped). Among the 31 scans both flagged, class agreement
is 15/31 and the onset difference median is -15 lines (mean -82.6). `p_class_0 = 1 - p_deg[last]`
can exceed 0.5 on flagged rows (34/39) because evidence can decay after an earlier trigger;
the predicted class uses `argmax(p_class_1..4)`. No tuning used blind data.

File contract: 8,556 bytes, 50 data rows + header, 12 columns in template order, MD5
`d5a3a59b77d5597b788c0336ee33e13e`, SHA-256
`3db5b3dccb7873ee46e9dbbc17263f140d2fa58ecfb671d82f6bd1f588733774`.

## 10. Runtime

| run | workers | mean s/scan | median s/scan | max s/scan | notes |
|---|---|---|---|---|---|
| validation | 4 | 43.92 | 43.81 | 65.98 | concurrent with other jobs on an 8-core CPU |
| train | 5 | 50.13 | 47.65 | 79.93 | concurrent with other jobs |
| holdout | 4 | 44.02 | 43.46 | 71.20 | includes one audit replay per scan |
| standalone guard | 1 | 32.4 | - | - | 1024 lines; `blocked_modules_used = NONE` |

Component cost (standalone): morphological cascade + FastStep ~20-35 s, SynthSeq ~2.4-3.2 s,
GhostSolo ~2-6 s, classifier2 ~1 ms; `finalize()` adds roughly 5-14 s. Human scan line rates
in the challenge are 1-2.5 Hz (0.4-1 s per line), so per-line streaming is faster than
acquisition in real time; the total-scan time is still a practical risk under a tight hidden
harness timeout.

## 11. How to reproduce

```bash
# Repository-level checks (no organizer data needed)
python scripts/verify_results.py          # 47 passed, 0 failed, 1 skipped (optional blind file)
python demo_quickstart.py                 # streams examples/demo_scan_fracture.npz (~20-45 s)

# Official harness (run from the extracted participant package root)
PYTHONPATH=<path-to-submission_v7> python code/evaluation/score.py run \
  --detector detector_v7:Detector --manifest <val manifest> --scans <val scans> --out <val run>
PYTHONPATH=<path-to-submission_v7> python code/evaluation/score.py run \
  --detector detector_v7:Detector --manifest <train manifest> --scans <train scans> --out <train run>
python code/evaluation/score.py calibrate \
  --labels <train manifest> --pred <train run> --labels <val manifest> --pred <val run>
python code/evaluation/score.py score --pred <val run> --labels <val manifest> --tau 0.19943460553660383
python code/evaluation/score.py score --pred <train run> --labels <train manifest> --tau 0.19943460553660383
# fresh synthetic holdout (raw path with decoy-replay audit)
PYTHONPATH=<path-to-submission_v7> python code/evaluation/score.py run \
  --detector detector_v7:Detector --manifest <holdout manifest> --scans <holdout scans> \
  --out <holdout run> --audit-cuts 1
python code/evaluation/score.py score --pred <holdout run> --labels <holdout manifest> \
  --truth <holdout truth> --tau 0.19943460553660383
# blind submission
PYTHONPATH=<path-to-submission_v7> sh setup_env.sh python code/evaluation/blind_submit.py \
  --detector detector_v7:Detector --manifest data/blind_test/manifest.json --scans data/blind_test \
  --out predictions_v7.csv --tau 0.19943460553660383
```

Training scripts and their data layout are described in [`../training/README.md`](../training/README.md).
The frozen result files are in [`../reports/`](../reports/); audit details are in
[`AUDITS.md`](AUDITS.md).

## 12. Figures

All figures were produced from the frozen run outputs on the public validation split (and the
fresh synthetic holdout where stated); no organizer data files are redistributed, only rendered
figures.

| file | content |
|---|---|
| `figures/fig1_method.png` | Method: four causal evidence streams feed one shared exceedance map into `p_deg(y)`; alarm at the first line with `p_deg >= tau = 0.1994`; classifier and post-scan reconstruction. Equations typeset from section 7. |
| `figures/fig2_streaming_example_val029.png` | Validation scan `val_029` (abrupt fracture at line 185): raw trace rows, row mean (+3.7 nm step), and `p_deg(y)` of the baseline (tau 0.5, alarm at 256, latency +71) and FastStep-Fusion (tau 0.199, alarm at 185, latency 0). |
| `figures/fig3_results_panel.png` | Validation results: valid detections (16 to 31 of 40), median latency (184 to 1 line) and macro-F1 (0.251 to 0.639); per-class F1 read from the official scoring JSON and checked against its confusion matrix — clean 0.667, blunting 0.737, fracture 0.667, double tip 0.421, debris 0.706 (10 scans per class). |
| `figures/fig4_reconstruction_and_failures.png` | Reconstructed vs true tip radius for `val_021` (blunting): RMSE 0.89 vs 1.46 nm for the official baseline; deconvolved surface vs truth on `val_040` (RMSE 1.48 nm, r = 0.998); the two validation clean false alarms (`val_001` at line 168, `val_024` at line 273). |

Per-figure captions and provenance are also in [`../figures/README.md`](../figures/README.md); editable source for the 2-page report is in [`report_source/`](report_source/).
