# Challenge 3.10 — official results report (Fusion2 + classifier2)

FastStep-Fusion detector `submission_v7/detector_v7.py` (`detector_v7:Detector`).
All inference is NumPy/SciPy-only (no PyTorch, no scikit-learn, no joblib at inference time)
plus the Python standard library; deterministic and strictly causal
(row `y` uses only rows `0..y`; only `finalize()` sees the whole scan).

This report documents how the detector was verified and scored on the official
evaluation harness. Every number below is reproduced by the result files in `reports/`
(`v7_2_official_results.json`, `official_score_{val,train,holdout}_v7_2.json`,
`official_calibrate_v7_2.json`, `certification_checks.json`, `causality_audit.json`) and
checked by `scripts/verify_results.py`.

---

## 1. Headline results

| split | tau | clean false alarms | valid / premature / missed | mean / median latency (lines) | macro-F1 |
|---|---|---|---|---|---|
| validation (50 scans, gated) | 0.19943460553660383 | 2/10 (`val_001`, `val_024`; pooled 2/40 = 5.0%) | **31 / 3 / 6** | **106.7 / 1.0** | **0.6394** |
| train (150 scans, gated) | 0.19943460553660383 | 0/30 | 97 / 6 / 17 | 113.1 / 5.0 | 0.8486 (in-sample) |
| pooled clean (40 scans) | 0.19943460553660383 | 2/40 = 5.0% | — | — | — |
| fresh-seed synthetic holdout (80 scans, raw + causality audit) | 0.19943460553660383 | 4/16 | **59 / 0 / 5** | **70.6 / 1.0** | **0.6753** |

- Validation latency over the 40 degraded scans: mean 106.725, median 1.0; over the 31 valid
  triggers only: mean 18.55, median 0.0 lines.
- Train is in-sample for the full synthseq and classifier2 models; the out-of-fold
  reference is 100 / 6 / 14, mean 110.3, median 3.5, macro-F1 0.6722–0.7256 across seeds.
  Validation and the fresh synthetic holdout are the generalization evidence.
- `TAU = 0.19943460553660383` is the official `score.py calibrate` value on the runtime
  validation + train predictions (pooled 40 clean scans, allowed 2 false alarms).
  It differs from the offline float64 Fusion2 threshold (`0.199434606942551`) by 1.4e-9
  because of float32 rounding of one clean peak; trigger sets and classifier anchors are
  identical on all 280 scans at either threshold.

---

## 2. Final detector (`submission_v7/detector_v7.py`, class `Detector`)

Per line `y` (only rows `0..y` are used):

1. **Morphological cascade (v6 + numpy export).** `detector_core.lr_rich` computes the
   apparent log-radius `lr`, 12 radius-rung residual levels and noise `sigma`; the online
   feature blocks `OnlineFeatures` (105 features) and `OnlineLevelFeatures` (53 features)
   feed the exported HistGBDT models `det_synth_v2` / `det_synth_v3` (NumPy `FastHGB`
   tree evaluator) producing `p_v6(y) = max(p2, p3)` for `y >= 103`.
2. **FastStep physics branch.** `faststep.py` computes persistent row-difference statistics
   on the contact profile and returns `p_fast(y)` (0 for `y < 103`), giving 0–1-line latency
   on abrupt events (fracture, debris pickup, clear double tips).
3. **SynthSeq streaming expert.** `synthseq/` computes 39 causal RowFeatures × 12 memory blocks
   plus 9 context features and a 5-class MLP (`synthseq/models/synthseq_mlp.npz`), returning
   `probs_seq(y)` and the logit margin `raw_seq = log(sum(probs[1:]) / probs[0])`.
4. **GhostSolo double-tip expert.** `ghost.py` + `ghost_feats.py` + `ghost_model_synth0.npz`
   compute a shifted cross-row correlation / two-block persistence model and return a causal
   logit `raw_gsolo(y)`.
5. **Fusion2 (`fusion2.py` + `fusion2_calib.json`).**
   ```
   e_base(y)  = max(p_v6(y) / 0.9752239584922792, p_fast(y) / 0.45550024509429937)
   run_seq(y) = 3 consecutive rows with raw_seq >= 7.390645734881858
   e_seq(y)   = TAU_E + (raw_seq(y) - 7.390645734881858)   if run_seq(y) else 0
   e_gsolo(y) = TAU_E + (raw_gsolo(y) - 3.5)               if raw_gsolo(y) >= 3.5 and
                                                              cummax_{t<=y} e_base(t) >= 0.7895214406122943 else 0
   TAU_E      = 1.0154256233657182
   E(y)       = max(e_base(y), e_seq(y), e_gsolo(y))
   p_deg(y)   = 0 if y < 103 else min(E(y) * 0.19640493833660347, 1.0)
   ```
   All guards and constants were fixed on train-only statistics plus the official pooled-40
   clean calibration rule (see §7 for the disclosure about validation visibility during the
   candidate search).
6. `y* = first y >= 103 with p_deg(y) >= TAU` (else `-1`). For `y < 1023` a provisional
   class vector `class_probs = [1 - p_deg, p_deg/4, p_deg/4, p_deg/4, p_deg/4]` is returned.

At the last line (`_class_probs`):

- The classifier anchor `(j_raw, j, triggered) = fusion2.anchor_of(p_deg, TAU)` is the first
  crossing `p_deg >= TAU` clamped to `[103, 1020]`, or the argmax on lines `103..1023` if
  the scan never triggered.
- **classifier2** (`classifier2.py` + `classifier2_model.npz`): a 530 → 64 → 32 → 4 MLP
  (L2 alpha = 3) blended with weight 0.15 with a frozen v6-synthetic HistGBDT. Its 530
  features at anchor `j` are 484 anchor-aligned shape/context features (319 from
  `classifier_features.extract` + 165 expert-channel features `extract_h` on
  `online_expert.ExpertRows`, matching the cached extractors to ≤ 2e-4 relative) and 46
  Fusion2 extras (evidence channels at/around the anchor, synthseq class probabilities at the
  last line and anchor, v6 last-line class probabilities reproduced by `v6_cls.py` +
  `v6_cls_model.npz`, and the frozen v6-synthetic classifier probabilities `q6` on 63 v6
  anchor features). `probs[0] = 1 - p_last`, `probs[1:] = p_last * q` (normalised), with
  `p_last = p_deg[-1]`.
- Predicted class = 0 if untriggered, else `1 + argmax(probs[1:])`.

`finalize()` (`recon_v7.py`): per-line radius from the exported `radius_v1` / `radius_v2`
HistGBDT models on numpy radius features, a shape-constrained monotone fit to the causal
radius curve (rolling median + least-squares ramp clipped to [2, 80] nm), and a Villarrubia
erosion deconvolution (ladder 1.25, depth 12 nm; shape-fit kernel when the predicted class is
1 or 2 and the ramp `r2 >= 0.4`, else a time-constant kernel).

---

## 3. Streaming vs offline verification and calibration

| check | result |
|---|---|
| synthseq streaming probabilities vs batch features (validation scans) | max abs diff 1.2e-7 … 1.0e-6 (float32 softmax rounding) |
| ghost_solo streaming logit vs batch extractor | max abs diff 1.4e-6 … 1.9e-6 |
| full detector vs offline Fusion2 arrays, 5 validation scans | max abs `p_deg` diff 9.3e-9 … 1.13e-6; identical trigger sets |
| all 50 validation scans: runtime run vs offline arrays | max abs `p_deg` diff 3.12e-6; max abs `q4` diff 6.94e-7; **0/50** class differences; macro-F1 **0.639422** |
| all 80 holdout scans: runtime run vs offline arrays | max abs `p_deg` diff 1.64e-6; **0/80** trigger-presence differences |
| final threshold check (validation `val_029`, `val_005`) | reproduces saved run outputs bit-exactly (`p_diff = 0.0`, `cls_diff = 0.0`); `val_005` peak 0.1994346055366038 < TAU (untriggered) |
| runtime guard (final code, standalone 1024-line scan) | `OK detector_v7:Detector: 1024 lines in 32.4s; p_max=0.1978; finalize_keys=[tip_radius_per_line, surface]; blocked_modules_used=NONE` |

### Calibration

`score.py calibrate --labels <train manifest> --pred <v7.2 train run> --labels <val manifest>
--pred <v7.2 val run>` (pooled 40 clean scans = 30 train + 10 val, target FAR 0.05, allowed
= floor(0.05 · 40) = 2) returns:

- **tau = 0.19943460553660383**, n_clean = 40, false_alarm_rate_clean = 0.05 (2/40).
- This equals the embedded `TAU` in `submission_v7/detector_v7.py` exactly.
- Offline Fusion2 tau `0.199434606942551` is 1.406e-9 higher: streaming float32 rounding moves
  the third-highest clean peak (`val_005`, line 414) from 0.19943460694255097 to
  0.1994346055366038, and tau = nextafter(peak, +inf).
- Clean peak ranking (runtime): `val_001` 0.90000073 (line 474), `val_024` 0.43018699 (514),
  `val_005` 0.19943461 (414), `train_069` 0.19757001 (661), `train_013` 0.19640494 (1021),
  `train_118` 0.19640493 (254), `train_066` 0.19373371 (350), `train_032` 0.18955716 (982).

---

## 4. Official results

### 4.1 Validation (50 scans: 40 degraded, 10 clean)

| metric | value |
|---|---|
| n_scans | 50 |
| tau | 0.19943460553660383 |
| clean false-alarm rate | 0.200 (2/10 clean scans; pooled 2/40 = 5.0%) |
| valid / premature / missed | **31 / 3 / 6** |
| latency mean / median, all degraded | **106.725 / 1.0** |
| valid-trigger latency mean / median | 18.55 / 0.0 |
| macro-F1 | **0.639422** |
| F1 by class (0..4) | [0.6667, 0.7368, 0.6667, 0.4211, 0.7059] |
| radius RMSE (classes 1–2, post-onset) | n = 20, mean **5.663** nm, median 5.161 nm |
| surface RMSE (analytic degraded, post-onset) | n = 34, mean **3.230** nm, median 1.249 nm |
| clean false alarms | `scan_val_001` (trigger 168, peak 0.9000 at line 474, predicted class 3), `scan_val_024` (trigger 273, peak 0.4302 at line 514, predicted class 3) |

| class | n | valid | premature | missed | mean latency | median latency | valid median | valid ≤ 3 lines | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 1 gradual blunting | 10 | 7 | 1 | 2 | 175.6 | 128.0 | 68.0 | 1 | 0.737 |
| 2 abrupt fracture | 10 | 9 | 0 | 1 | 22.0 | 0.0 | 0.0 | 9 | 0.667 |
| 3 double tip | 10 | 7 | 0 | 3 | 166.2 | 4.0 | 0.0 | 5 | 0.421 |
| 4 debris pickup | 10 | 8 | 2 | 0 | 63.1 | 0.5 | 0.0 | 8 | 0.706 |

Class-wise F1 by label: class 0 (clean) 0.667, class 1 (gradual blunting) 0.737, class 2
(abrupt fracture) 0.667, class 3 (double tip) 0.421, class 4 (debris pickup) 0.706. Confusion matrix (true rows 0..4 × predicted columns 0..4):

```
true 0 (clean)   : 8 0 0 2 0
true 1 (blunting): 2 7 1 0 0
true 2 (fracture): 1 0 7 1 1
true 3 (dbl tip) : 3 0 3 4 0
true 4 (debris)  : 0 2 0 2 6
```

### 4.2 Train (150 scans, in-sample for the full models)

| metric | value |
|---|---|
| n_scans | 150 |
| clean false-alarm rate | 0.000 (0/30) |
| valid / premature / missed | **97 / 6 / 17** |
| latency mean / median, all degraded | **113.092 / 5.0** |
| valid-trigger latency mean / median | 37.62 / 0.0 |
| macro-F1 | **0.848552** (in-sample) |
| F1 by class (0..4) | [0.7792, 0.8772, 0.8772, 0.7600, 0.9492] |
| radius RMSE (classes 1–2) | n = 60, mean 5.728 nm, median 4.375 nm |
| surface RMSE (analytic degraded) | n = 105, mean 2.776 nm (2.796 nm on 104 sha-verified scans), median 1.740 nm |
| clean false alarms | none; highest train clean peak `scan_train_069` 0.197570 (0.00186 below tau) |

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

### 4.3 Fresh-seed synthetic holdout (80 scans, official raw path + causality audit)

The holdout was generated with unseen simulator seeds, never used for model or threshold
selection, and streamed through the official raw evaluation path with `--audit-cuts 1`.
`run.json`: `causality_audit = "passed"`, one decoy replay per scan, audit seed 20261203,
0 defaulted scans.

| metric | value |
|---|---|
| n_scans | 80 (64 degraded, 16 clean) |
| clean false-alarm rate | **0.250 (4/16)** |
| valid / premature / missed | **59 / 0 / 5** |
| latency mean / median, all degraded | **70.625 / 1.0** |
| valid-trigger latency mean / median | 34.88 / 0.0 |
| macro-F1 | **0.675335** |
| F1 by class (0..4) | [0.7273, 0.7333, 0.6000, 0.6286, 0.6875] |
| radius RMSE (classes 1–2) | n = 32, mean **4.857** nm, median 3.885 nm |
| surface RMSE (analytic degraded) | n = 64, mean **3.667** nm, median 2.364 nm |
| clean false alarms | `scan_syn_02020` (trigger 290, peak 0.4286, cls 3), `scan_syn_02045` (241, 0.4307, cls 3), `scan_syn_02070` (116, 0.4290, cls 3), `scan_syn_02075` (678, peak 1.0, cls 4) |

| class | n | valid | premature | missed | mean latency | median latency |
|---|---|---|---|---|---|---|
| 1 gradual blunting | 16 | 15 | 0 | 1 | 117.4 | 54.0 |
| 2 abrupt fracture | 16 | 16 | 0 | 0 | 3.9 | 0.0 |
| 3 double tip | 16 | 13 | 0 | 3 | 146.8 | 1.0 |
| 4 debris pickup | 16 | 15 | 0 | 1 | 14.3 | 0.0 |

Confusion matrix:

```
true 0 (clean)   : 12  0  0  3  1
true 1 (blunting):  1 11  3  0  1
true 2 (fracture):  0  2  9  2  3
true 3 (dbl tip) :  3  0  2 11  0
true 4 (debris)  :  1  1  0  3 11
```

Disclosure: the three false alarms `scan_syn_02020`, `02045`, `02070` were already present in
the intermediate build; `scan_syn_02075` is new in Fusion2 (synthseq raw 16.78 + ghost 4.06 on a
clean scan). The synthseq guard was calibrated on train clean peaks (max 7.39), so unseen
clean scans with extreme natural row transitions can fire. This is the main blind-test risk.

---

## 5. Reconstruction error by true class (mean nm)

| split | radius c1 | radius c2 | surface c1 | surface c2 | surface c3 | surface c4 |
|---|---|---|---|---|---|---|
| validation | 4.658 | 6.667 | 1.528 | 1.672 | 3.572 | 6.557 |
| train | 4.610 | 6.847 | 1.619 | 2.509 | 2.826 | 4.370 |
| holdout | 4.539 | 5.176 | 2.425 | 3.488 | 4.829 | 3.924 |

Class 3/4 surface error is kernel-limited: a single round-tip erosion cannot invert a second
apex or debris lobes. `scan_train_146` (debris on an analytic pores surface) has a manifest
`surface_sha256` that does not match the regenerated analytic surface; excluding it gives the
sha-verified train surface n = 104 (mean 2.796 nm). Radius truth is unaffected.

---

## 6. Runtime

| run | workers | mean s/scan | median s/scan | max s/scan | notes |
|---|---|---|---|---|---|
| validation | 4 | 43.92 | 43.81 | 65.98 | ran concurrently with other jobs on an 8-core CPU |
| train | 5 | 50.13 | 47.65 | 79.93 | ran concurrently with other jobs |
| holdout | 4 | 44.02 | 43.46 | 71.20 | main run only; one extra audit replay per scan |
| standalone single scan | 1 | ~32 s | — | — | runtime-guard run; 1024 lines |

Component cost (standalone): morphological cascade + FastStep ~20–35 s, synthseq ~2.4–3.2 s,
ghost_solo ~2–6 s, classifier2 ~1 ms. Human scan line rates in the challenge are 1–2.5 Hz
(0.4–1 s per line), so per-line streaming is far faster than acquisition in real time.

---

## 7. Comparison with the official baseline and the earlier own detector (v6)

All rows are measured with the same official metric code on validation (50 scans). The
thresholds differ by method and are listed explicitly: the official baseline uses its default
tau, the earlier own detector (v6) and the intermediate build use their calibrated taus, and
FastStep-Fusion uses the official pooled-40 clean calibration.

| system | tau | clean FA | valid / prem / miss | mean / median latency | macro-F1 | radius RMSE | surface RMSE | inference |
|---|---|---|---|---|---|---|---|---|
| official baseline | 0.5000257179162494 | 1/10 | 16 / 1 / 23 | 283.2 / 184.0 | 0.2514 | 12.07 nm | 3.64 nm | NumPy/SciPy-only |
| earlier own detector (v6) | 0.9752239588496892 | 1/10 | 26 / 2 / 12 | 200.25 / 168.5 | 0.6102 | 6.000 nm | 3.191 nm | joblib/scikit-learn, 37–69 s |
| intermediate build (v6 + FastStep, earlier classifier v1) | 0.9902673889921524 | 2/10 | 29 / 2 / 9 | 142.12 / 1.0 | 0.5617 | 5.663 nm | 3.263 nm | NumPy/SciPy-only, ~35 s |
| **FastStep-Fusion (Fusion2 + classifier2)** | **0.19943460553660383** | **2/10 (pooled 2/40 = 5.0%)** | **31 / 3 / 6** | **106.7 / 1.0** | **0.6394** | **5.663 nm** | **3.230 nm** | **NumPy/SciPy-only, ~32–50 s** |

- Gain vs official baseline: +15 valid, −17 missed, mean latency −62%, median −183 lines,
  macro-F1 +0.388, radius −53%, surface −11% (on the same 34 analytic degraded scans).
- Gain vs the earlier own detector (v6): +5 valid, −6 missed, mean −93.5 lines, macro-F1
  +0.029, radius −0.34 nm, surface +0.04 nm (noise); v6 additionally required
  joblib/scikit-learn, which are not part of the organizer's pinned runtime, whereas
  FastStep-Fusion is NumPy/SciPy-only.
- FastStep-Fusion vs the intermediate build: +2 valid, −3 missed, mean −35.4 lines, macro-F1
  +0.078 (classifier2 vs classifier v1: +0.020 macro-F1 at the same triggers), surface
  −0.03 nm; on the synthetic holdout, +3 valid, −3 missed, mean −25.2 lines, at the cost of
  clean FA 3/16 → 4/16.

---

## 8. Risks and caveats

1. **Clean false alarms / over-flagging.** Public pooled clean FAR is exactly at the 5%
   budget (2/40 = 5.0%; validation 2/10 = 20%, train 0/30). Fresh synthetic holdout clean FA
   is 4/16 = 25%. Because tau is pinned to the third-highest public clean peak, any unseen
   clean scan with an extreme natural row transition can fire. On the 50 blind scans the
   detector flags 39 (earlier v6 flagged 31); hidden clean scans among them are the main
   blind-set risk.
2. **Classifier.** Validation macro-F1 0.6394 is below the 0.72 stretch target; class 3
   (double tip) F1 is 0.421 (4 correct, 3 missed, 3 called class 2). Source transfer is weak:
   on validation, analytic scans are 28/41 correct (68.3%) vs non-analytic scans 4/9 (44.4%);
   source-grouped CV OOF is 0.632 and leave-source-out accuracy is 0.20 on the 15
   non-analytic degraded train scans.
3. **Train numbers are in-sample.** The runtime train run uses the full synthseq and
   classifier2 models, so 97/6/17 and macro-F1 0.8486 are not generalization estimates; the
   offline OOF reference (100/6/14, mean 110.3, median 3.5) is the non-in-sample train
   figure and differs because a few weak `raw_seq` values near the synthseq guard flip
   between fold and full models.
4. **Process disclosure (validation visibility).** During the Fusion2 candidate search, grid
   scripts printed validation metrics next to train metrics. The selection sort key was
   train-only (train mean latency / valid / premature / clean false alarms), and all final
   constants were fixed from train clean / pre-onset statistics plus the official pooled-40
   calibration rule. Validation was not used to pick thresholds, but its visibility during
   search is disclosed here. The classifier2 seed was frozen on train CV.
5. **Training-time feature-order convention.** For scans whose Fusion2 anchor equals the
   base-fusion anchor (84% of validation), the v6 compatibility features `x_q6_*` follow the
   frozen interleaved feature order; for moved anchors they follow the grouped order. The
   runtime reproduces this convention exactly so that validation metrics match the trained
   model; a clean retrain would remove this artifact (its effect is small: 4 of 530 features,
   ensemble weight 0.15).
6. **Reconstruction.** Radius RMSE 5.66 nm misses the 4.5 nm target (class-2 amplitude bias
   dominates); surface RMSE is essentially unchanged vs v6 (3.230 vs 3.191 nm). Class 3/4
   surface errors (3.6–6.6 nm on validation) are kernel-limited.
7. **Runtime.** 32–50 s per 1024-line scan depending on CPU contention; audit replays roughly
   double holdout-style time. Real-time per line at 1–2.5 Hz acquisition is comfortable, but a
   hidden-test harness with a tight total timeout and serial execution is a practical risk.
8. **Small samples.** Validation n = 50 (one scan = 2% F1; one clean scan = 10% validation
   FAR); classifier seed variance is about ±0.02.
9. **Not adopted.** A third classifier variant (train CV 0.750, validation macro-F1 0.615), a
   standalone blunting expert, a ghost ensemble and a real-source ghost variant were explored
   but not included in the final fusion; they are omitted from this repository.
10. **Holdout classifier.** The holdout run uses classifier2; its expert-channel features are
    validated only on train/validation to ≤ 2e-4 relative, so classifier behaviour on the
    holdout is functional but less validated.

---

## 9. Reproducibility

- Detector: `submission_v7/detector_v7.py` (put `submission_v7/` on `PYTHONPATH`, entry point
  `detector_v7:Detector`). See `submission_v7/README_v7_2.md` for the module list.
- Result files: `reports/v7_2_official_results.json` and `reports/official_score_*_v7_2.json`
  (official `score.py` JSON output for validation, train and holdout),
  `reports/official_calibrate_v7_2.json` (calibration), `reports/causality_audit.json`
  (holdout audit), `reports/runtime_guard_v7_2.txt` (NumPy/SciPy-only runtime guard).
- `python scripts/verify_results.py` asserts all headline numbers, the embedded `TAU`, the
  causality audit, and the NumPy/SciPy-only import guard.
- `python demo_quickstart.py` streams a built-in synthetic scan and prints `p_deg(y)`, the
  alarm line, the class probabilities and the reconstruction.
