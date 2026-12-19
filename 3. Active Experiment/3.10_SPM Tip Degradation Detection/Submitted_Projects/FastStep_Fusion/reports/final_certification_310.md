# Challenge 3.10 — independent certification report

This report records the independent re-scoring and packaging certification of the
detector (`submission_v7/detector_v7.py`, entry point `detector_v7:Detector`) for
Challenge 3.10 (SPM tip degradation detection). No model, constant, threshold, weight or
feature was changed during certification; all headline numbers were re-derived from the
official evaluation harness and the frozen run outputs, and every number quoted in
`README.md` and `reports/v7_2_official.md` is checked by `scripts/verify_results.py`.

---

## 1. Certification verdict

| item | verdict | evidence |
|---|---|---|
| Official validation re-score | **PASS** | 31 / 3 / 6, mean 106.725, median 1.0, macro-F1 0.639422, clean FA 2/10 — exact match to the integration report |
| Official train re-score | **PASS with disclosure** | runtime 97 / 6 / 17, mean 113.092, median 5.0, clean FA 0/30, macro-F1 0.8486 (in-sample for the full models). Offline out-of-fold reference: 100 / 6 / 14, mean 110.32, median 3.5 |
| Official holdout re-score + truth | **PASS** | 59 / 0 / 5, mean 70.625, median 1.0, clean FA 4/16, macro-F1 0.6753, radius 4.857 nm (n=32), surface 3.667 nm (n=64); `causality_audit = passed` |
| Calibration / tau | **PASS** | official `score.py calibrate` = **0.19943460553660383**, identical to the embedded `TAU` in `detector_v7.py`; differs by 1.406e-9 from the offline threshold; triggers and anchors identical on all 280 scans |
| Runtime vs offline | **PASS** | validation max abs `p` diff 3.115e-6, 0/50 trigger differences; holdout 1.638e-6, 0/80 trigger differences; train differs only because the offline arrays use out-of-fold synthseq modules |
| Reconstruction | **PASS** | radius RMSE validation 5.663 / train 5.728 / holdout 4.857 nm; surface RMSE validation 3.230 (n=34) / train 2.796 (n=104 sha-verified; 2.776 n=105) / holdout 3.667 (n=64) |
| Blind-test package (50 scans) | **PASS** | `predictions_v7.csv`: 50 rows × 12 exact columns, all manifest/format/range checks pass; MD5 `d5a3a59b77d5597b788c0336ee33e13e`; 39 flagged (file is submitted separately and is not redistributed here) |
| Documentation and packaging | **PASS** | this report, `v7_2_official.md`, `submission_v7/README_v7_2.md`, `submission_v7/SUMMARY_3.10_v7.md` |

The build is internally consistent, strictly causal, deterministic, NumPy/SciPy-only at
inference (no PyTorch, no scikit-learn, no joblib at inference time), and every headline number reproduces under the official `score.py` /
`metrics.py`. Remaining weaknesses are scientific and operational (classifier macro-F1,
clean false-alarm rate on unseen data, runtime, class 3/4 surface error), not integrity.

---

## 2. Official scoring

All scores were produced with the organizers' Challenge 3.10 participant package
(`code/evaluation/score.py`, `metrics.py`):

```
# prediction-gated runs on validation and train
score.py run     --detector detector_v7:Detector --manifest <val manifest>   --scans <val scans>   --out <val run>
score.py run     --detector detector_v7:Detector --manifest <train manifest> --scans <train scans> --out <train run>
# pooled-40 clean calibration
score.py calibrate --labels <train manifest> --pred <train run> --labels <val manifest> --pred <val run>
# official scoring
score.py score   --pred <val run>   --labels <val manifest>   --tau 0.19943460553660383
score.py score   --pred <train run> --labels <train manifest> --tau 0.19943460553660383
# fresh synthetic holdout through the raw path with the decoy-replay causality audit
score.py run     --detector detector_v7:Detector --manifest <holdout manifest> --scans <holdout scans> --out <holdout run> --audit-cuts 1
score.py score   --pred <holdout run> --labels <holdout manifest> --truth <holdout truth> --tau 0.19943460553660383
```

The result JSONs are shipped in `reports/`:
`official_score_{val,train,holdout}_v7_2.json` (calibrated tau),
`official_score_{val,train,holdout}_cert.json` (offline tau; every metric field identical),
`official_calibrate_v7_2.json`, and the consolidated `v7_2_official_results.json`.

### 2.1 Headline results

| split | n | tau | clean FA | valid / prem / miss | mean / median latency | valid-trigger mean / med | macro-F1 |
|---|---|---|---|---|---|---|---|
| validation (gated) | 50 | 0.19943460553660383 | 2/10 = 0.20 (pooled 2/40 = 5.0%) | **31 / 3 / 6** | **106.725 / 1.0** | 18.548 / 0.0 | **0.639422** |
| train (gated) | 150 | 0.19943460553660383 | 0/30 = 0.0 | **97 / 6 / 17** | **113.092 / 5.0** | 37.619 / 0.0 | **0.848552** (in-sample) |
| fresh synthetic holdout (raw + audit) | 80 | 0.19943460553660383 | 4/16 = 0.25 | **59 / 0 / 5** | **70.625 / 1.0** | 34.881 / 0.0 | **0.675335** |

- Validation and holdout match the integration report exactly.
- Train runtime is in-sample for the full synthseq and classifier2 models (the offline
  out-of-fold reference is 100 / 6 / 14, mean 110.32, median 3.5; train OOF
  macro-F1 reference is 0.6722 seed 0 / 0.7256 seed 1). Train numbers are not quoted as
  generalization estimates.
- Validation false alarms: `scan_val_001` (trigger 168, peak 0.9000 at line 474, predicted
  class 3, SimuScan bacteria) and `scan_val_024` (trigger 273, peak 0.4302 at line 514,
  predicted class 3, analytic pores). Both were already triggered by the earlier v6 and
  intermediate builds.

### 2.2 Per-class latency and confusion (validation)

| class | n | valid | premature | missed | mean latency | median latency |
|---|---|---|---|---|---|---|
| 1 gradual blunting | 10 | 7 | 1 | 2 | 175.6 | 128.0 |
| 2 abrupt fracture | 10 | 9 | 0 | 1 | 22.0 | 0.0 |
| 3 double tip | 10 | 7 | 0 | 3 | 166.2 | 4.0 |
| 4 debris pickup | 10 | 8 | 2 | 0 | 63.1 | 0.5 |

F1 by class (0..4): [0.6667, 0.7368, 0.6667, 0.4211, 0.7059].
Confusion (true rows 0..4 × predicted columns 0..4):

```
true 0 (clean)   : 8 0 0 2 0
true 1 (blunting): 2 7 1 0 0
true 2 (fracture): 1 0 7 1 1
true 3 (dbl tip) : 3 0 3 4 0
true 4 (debris)  : 0 2 0 2 6
```

### 2.3 Per-class latency and confusion (train, in-sample)

| class | n | valid | premature | missed | mean latency | median latency |
|---|---|---|---|---|---|---|
| 1 gradual blunting | 30 | 25 | 1 | 4 | 137.3 | 70.5 |
| 2 abrupt fracture | 30 | 26 | 1 | 3 | 62.8 | 0.0 |
| 3 double tip | 30 | 20 | 0 | 10 | 191.2 | 75.0 |
| 4 debris pickup | 30 | 26 | 4 | 0 | 61.0 | 0.0 |

F1 by class: [0.7792, 0.8772, 0.8772, 0.7600, 0.9492]. Clean false alarms: none (highest
train clean peak `scan_train_069` 0.197570, 0.00186 below tau). Confusion:

```
true 0 (clean)   : 30  0  0  0  0
true 1 (blunting):  4 25  1  0  0
true 2 (fracture):  3  1 25  0  1
true 3 (dbl tip) : 10  1  0 19  0
true 4 (debris)  :  0  0  1  1 28
```

### 2.4 Holdout (80 fresh-seed synthetic scans)

F1 by class: [0.7273, 0.7333, 0.6000, 0.6286, 0.6875]. Confusion:

```
true 0 (clean)   : 12  0  0  3  1
true 1 (blunting):  1 11  3  0  1
true 2 (fracture):  0  2  9  2  3
true 3 (dbl tip) :  3  0  2 11  0
true 4 (debris)  :  1  1  0  3 11
```

Clean false alarms (4/16): `scan_syn_02020` (trigger 290, peak 0.4286, cls 3),
`scan_syn_02045` (241, 0.4307, cls 3), `scan_syn_02070` (116, 0.4290, cls 3),
`scan_syn_02075` (678, peak 1.0, cls 4 — new in Fusion2: synthseq raw 16.78 + ghost 4.06 on
a clean scan; the base model had 3/16).

Per-class holdout latency: c1 15/0/1 (mean 117.4, median 54.0), c2 16/0/0 (3.9, 0.0),
c3 13/0/3 (146.8, 1.0), c4 15/0/1 (14.3, 0.0).

---

## 3. Calibration and tau equivalence

`score.py calibrate` on the runtime train + validation predictions (pooled 40 clean scans =
30 train + 10 validation; target FAR 0.05; allowed = floor(0.05 × 40) = 2; tau =
nextafter(3rd-highest clean peak, +inf)):

- **tau = 0.19943460553660383**, n_clean = 40, false_alarm_rate_clean = 0.05 (2/40).
- Embedded `TAU` in `submission_v7/detector_v7.py` equals this float exactly.
- The offline Fusion2 value `0.199434606942551` is 1.406e-9 higher; the cause is float32
  streaming rounding of the third-highest clean peak (`scan_val_005`, line 414): offline
  0.19943460694255097 → runtime 0.1994346055366038.
- Clean peak ranking (runtime): `val_001` 0.90000073 (474), `val_024` 0.43018699 (514),
  `val_005` 0.19943461 (414), `train_069` 0.19757001 (661), `train_013` 0.19640494 (1021),
  `train_118` 0.19640493 (254), `train_066` 0.19373371 (350), `train_032` 0.18955716 (982),
  `train_043` 0.18745477 (854), `val_037` 0.18300756 (627).
- **Trigger sets and anchors are identical at both taus** on validation (0/50), train
  (0/150) and holdout (0/80); all official metric fields are identical at both values.
- Blind sensitivity: the nearest blind `p_deg_max` values to tau lie 1.5e-3 above (flagged)
  and 3.1–3.3e-3 below (clean); no scan lies inside the 1.4e-9 tau gap, so the tau choice
  cannot change any blind flag.

---

## 4. Runtime vs offline arrays, and the train out-of-fold discrepancy

| split | max abs p difference | trigger-presence mismatches | notes |
|---|---|---|---|
| validation | 3.115e-6 (mean per-scan max 4.90e-7; mean per-element 2.46e-8) | 0/50 | outcomes identical (31/3/6, mean 106.725); 0/50 class differences |
| holdout | 1.638e-6 | 0/80 | — |
| train | 0.8355 (mean per-scan max 0.2795; mean per-element 0.0203) | 5/150 | offline array uses out-of-fold synthseq folds; runtime uses the full synthseq model |

Train runtime vs offline out-of-fold: 100 / 6 / 14, mean 110.317, median 3.5 → runtime
97 / 6 / 17, mean 113.092, median 5.0. This is not a streaming bug (the streaming synthseq
raw on `scan_train_011` is bit-consistent with the batch full-model array). Full-model vs
fold-model evidence differs on weak `raw_seq` values near the synthseq guard (`q_seq =
7.3906`): 5 scans flip trigger presence (`train_002` c4 missed → valid@434; `train_011` c1
valid → missed; `train_031` c3 valid@692 → missed; `train_109` c1 valid@776 → missed;
`train_127` c1 premature → missed, same penalty), and 28/120 degraded scans shift latency,
mostly slightly; net valid −3, missed +3. Take-away: those weak synthseq catches are
fold/seed-fragile, and train detection numbers are in-sample-like rather than an unbiased
generalization estimate. Validation and holdout are unaffected.

---

## 5. Reconstruction RMSE

Radius RMSE: classes 1–2, post-onset, against the official radius truth. Surface RMSE:
analytic degraded scans, post-onset, mean offset removed. Surface truth is sha256-verified
against the manifest for validation and train.

| split | radius n | radius mean | radius median | c1 mean | c2 mean | surface n | surface mean | surface median | max |
|---|---|---|---|---|---|---|---|---|---|
| validation | 20 | **5.663** | 5.161 | 4.658 | 6.667 | 34 | **3.230** | 1.249 | 14.92 |
| train | 60 | **5.728** | 4.375 | 4.610 | 6.847 | 104 (105) | **2.796** (2.776) | 1.776 (1.740) | 11.23 |
| holdout | 32 | **4.857** | 3.885 | 4.539 | 5.176 | 64 | **3.667** | 2.364 | 16.27 |

Surface RMSE by true class (mean nm): validation c1 1.528, c2 1.672, c3 3.572, c4 6.557;
train 1.619 / 2.509 / 2.826 / 4.370; holdout 2.425 / 3.488 / 4.829 / 3.924. Class 3/4
surface error is kernel-limited: single round-tip erosion cannot invert a second apex or
debris lobes.

Note: `scan_train_146` (pores, analytic, class 4) has a manifest `surface_sha256` that does
not match the regenerated analytic surface. The sha-verified train surface n = 104 has
mean 2.796 nm / median 1.776 nm; including the scan gives n = 105, 2.776 nm / 1.740 nm (the
value in `v7_2_official_results.json`). Radius truth (`R_true`) is unaffected.

---

## 6. Holdout causality audit and runtime

`runs/v7_2_holdout/run.json`: n_scans 80, detector `detector_v7:Detector`,
`causality_audit = "passed"`, `audit_cuts_per_scan = 1`, `audit_seed = 20261203`, 0
defaulted scans. Every scan was re-streamed with a decoy cut; the committed prefix before
the cut was unchanged (bit-exact). Runtime (4 workers, one audit replay per scan extra):
mean 44.02 s, median 43.46 s, max 71.20 s. Validation: mean 43.92 s, median 43.81 s, max
65.98 s (under concurrent CPU load); train: mean 50.13 s, median 47.65 s, max 79.93 s.
Standalone 1-scan runtime guard: 32.4 s / 1024 lines, `blocked_modules_used = NONE`.

---

## 7. Blind test run and validation

### 7.1 Run

The organizers' `code/evaluation/blind_submit.py` was streamed over the 50 blind scans in
4 manifest shards and merged in manifest order. The serial command is equivalent and
deterministic (one scan ~40–50 s on one CPU core; 50 scans ≈ 5.3 min on 4 shards):

```bash
PYTHONPATH=submission_v7 sh setup_env.sh python code/evaluation/blind_submit.py \
  --detector detector_v7:Detector \
  --manifest data/blind_test/manifest.json --scans data/blind_test \
  --out predictions_v7.csv --tau 0.19943460553660383
```

- Output `predictions_v7.csv`: 8,556 bytes, **MD5 `d5a3a59b77d5597b788c0336ee33e13e`**,
  SHA-256 `3db5b3dccb7873ee46e9dbbc17263f140d2fa58ecfb671d82f6bd1f588733774`.
- The blind file is the team's submission to the organizers. It is **not** shipped in this
  repository (no blind-test data, labels or predictions are redistributed here).

### 7.2 Validation (all checks pass; summary in `reports/blind_validation.json`)

- 50 data rows + header; 12 columns exactly: `scan_id`, `file`, `sha256`, `degraded`,
  `predicted_class`, `onset_line`, `p_deg_max`, `p_class_0` … `p_class_4`.
- `scan_id` order, `file` and `sha256` match the blind-test manifest and prediction template
  exactly.
- `degraded` ∈ {0,1}; `onset_line` = −1 iff clean, else 103..1023; `predicted_class` = 0 iff
  clean, else 1..4; `p_class_*` ≥ 0 and sum to 1 within 6-decimal rounding; `p_deg_max` in
  [0,1]; flag consistency `(p_deg_max >= tau) == degraded` holds on all 50 rows.
- Zero row-level violations. `reports/blind_validation.json` in this repository is a
  sanitized public copy: per-scan prediction rows are removed.

### 7.3 Blind prediction distribution

| statistic | FastStep-Fusion | earlier own detector (v6) |
|---|---|---|
| flagged degraded / clean | **39 / 11** | 31 / 19 |
| predicted class counts (degraded) | **c1 9, c2 9, c3 10, c4 11** | c1 11, c2 9, c3 3, c4 8 |
| onset median / mean / min / max | **462 / 473.0 / 119 / 902** | 521 / 550.6 / 171 / 997 |
| onset deciles (10/25/50/75/90) | 177 / 257 / 462 / 663 / 849 | 195 / 303 / 521 / 831 / 954 |
| `p_deg_max` median / mean | 0.431 / 0.540 | 0.995 / 0.920 |

- Degraded-flag agreement with v6: 42/50 = 84%; the FastStep-Fusion flag set is a strict superset of v6
  (8 scans newly flagged, 0 dropped). Six of the eight new flags have `p_deg_max` between
  0.279 and 0.466 and two are saturated at 1.0.
- Among the 31 both-flagged scans: class agreement 15/31; onset difference (FastStep-Fusion −
  v6) median −15 lines, mean −82.6.
- Per-scan blind predictions are not included in this public repository (the submitted
  `predictions_v7.csv` is the team's blind-test predictions file); `reports/blind_validation.json`
  reports aggregate statistics and pass/fail contract checks only.
- `p_class_0 = 1 − p_deg[last line]` can exceed 0.5 on flagged rows (34/39) because the
  evidence can decay after an earlier trigger; `predicted_class` uses `argmax(p_class_1..4)`,
  so `p_class_0` should not be read as the degraded posterior. No tuning used the blind data.

---

## 8. Summary comparison (validation unless stated; same official metric code)

Thresholds differ by method: the official baseline uses its default tau, the earlier own
detector (v6) and the intermediate build use their calibrated taus, and FastStep-Fusion uses
the official pooled-40 clean calibration.

| system | tau | clean FA | valid / prem / miss | mean / median latency | macro-F1 | radius RMSE | surface RMSE | inference |
|---|---|---|---|---|---|---|---|---|
| official baseline | 0.5000257179162494 | 1/10 | 16/1/23 | 283.2 / 184.0 | 0.2514 | 12.07 nm | 3.64 nm | NumPy/SciPy-only |
| earlier own detector (v6) | 0.9752239588496892 | 1/10 | 26/2/12 | 200.25 / 168.5 | 0.6102 | 6.000 nm | 3.191 nm | joblib/scikit-learn, 37–69 s |
| intermediate build (v6 + FastStep, earlier classifier v1) | 0.9902673889921524 | 2/10 | 29/2/9 | 142.12 / 1.0 | 0.5617 | 5.663 nm | 3.263 nm | NumPy/SciPy-only, ~35 s |
| **FastStep-Fusion** | **0.19943460553660383** | **2/10** | **31/3/6** | **106.73 / 1.0** | **0.6394** | **5.663 nm** | **3.230 nm** | **NumPy/SciPy-only, ~32–50 s** |
| FastStep-Fusion ablation: Fusion2 + earlier classifier (v1) | 0.199434606942551 | 2/10 | 31/3/6 | 106.73 / 1.0 | 0.6194 | 5.663 nm | 3.270 nm | — |
| earlier own detector (v6), train | 0.9752239588496892 | 2/30 | 75/9/36 | 226.96 / 126.0 | 0.5796 | 5.953 nm | 2.742 nm | — |
| earlier own detector (v6), holdout | 0.9752239588496892 | 0/16 | 44/1/19 | 209.59 / 51.0 | 0.6020 | 4.995 nm | 3.617 nm | — |
| intermediate build, holdout | 0.9902673889921524 | 3/16 | 56/0/8 | 95.8 / 1.0 | n/a | n/a | n/a | — |
| **FastStep-Fusion, train** | 0.19943460553660383 | 0/30 | 97/6/17 | 113.09 / 5.0 | 0.8486 (in-sample) | 5.728 nm | 2.796 nm (n=104) | — |
| **FastStep-Fusion, holdout** | 0.19943460553660383 | 4/16 | 59/0/5 | 70.63 / 1.0 | 0.6753 | 4.857 nm | 3.667 nm | audit passed |

Notes: classifier2 vs the earlier classifier v1 at the same Fusion2 triggers: validation
macro-F1 +0.020 (0.6194 → 0.6394), holdout +0.007 (0.6680 → 0.6753), holdout surface
+0.063 nm worse. FastStep-Fusion vs baseline: +15 valid, −17 missed, mean −62%, median
−183 lines, macro-F1 +0.388, radius −53%, surface −11% (same 34 analytic scans). vs the
earlier own detector (v6): +5 valid, −6 missed, mean −93.5 lines, macro-F1 +0.029, radius
−0.34 nm, surface +0.04 nm; the main trade-off is clean false alarms on unseen synthetic
clean scans (holdout 0/16 → 4/16). The earlier rows' thresholds and inference dependencies
differ (v6 needs joblib/scikit-learn); the comparison uses the same official scorer and
split, not the same runtime.

---

## 9. Residual risks (ranked)

1. **Blind clean false-alarm rate / over-flagging.** Public pooled clean FAR is exactly at
   the 5% budget (2/40 = 5.0%; validation 2/10 = 20%, train 0/30). Fresh synthetic holdout
   clean FA is 4/16 = 25% (new `scan_syn_02075` from synthseq + ghost on a clean scan).
   Because the official tau is pinned to the third-highest public clean peak, any unseen
   clean scan with an extreme natural row transition can fire. On the blind set
   FastStep-Fusion flags 39/50 vs 31/50 for the earlier own detector (v6) (a strict
   superset); six of the eight new flags have `p_deg_max` 0.279–0.466 below 0.5 (two are
   saturated at 1.0). A conservative fallback would raise `q_seq` (e.g. > 10.9, untested
   after freeze) or use the intermediate build (holdout clean FA 3/16), at a cost in weak
   synthseq catches.
2. **Classifier robustness.** Validation macro-F1 0.6394 < 0.72 target; class 3 F1 0.421
   (4/10 correct, 3 missed, 3 called class 2); an alternative classifier variant with train
   CV 0.750 reached only 0.615 on validation. Source transfer is weak: analytic 28/41
   correct (68.3%) vs non-analytic 4/9 (44.4%; degraded 2/6) on validation; source-grouped
   CV OOF 0.632; leave-source-out accuracy 0.20 on the 15 non-analytic degraded train scans.
   If the hidden set is rich in non-analytic surfaces resembling experimental AFM data, F1
   will be lower.
3. **Train detection is in-sample / fold-fragile.** Runtime train 97/6/17 mean 113.09 vs
   offline OOF 100/6/14 mean 110.32; 5 trigger-presence flips and 28 timing shifts from
   full-vs-fold synthseq. Train macro-F1 0.8486 is in-sample. Do not quote train numbers as
   generalization estimates.
4. **Runtime.** 43.9–50.1 s/scan mean under CPU contention; 32.4 s standalone; blind 50
   scans at 4 shards took 317 s wall. Audit replays roughly double holdout-style time. This
   is comfortable for real-time line acquisition (1–2.5 Hz) but a hidden-test harness with a
   tight total timeout and serial execution is a practical risk.
5. **Fragile training conventions / maintainability.** classifier2 features rely on the
   documented `x_q6` interleaved-vs-grouped ordering and anchor conventions plus ~500 lines
   of hand-written feature code; `online_expert.py` matches the cached offline expert
   features only to ~2e-4 relative; any refactor needs full re-verification.
   `scan_train_146` has a surface-truth sha mismatch (reported separately).
6. **Reconstruction gaps.** Radius 5.66 nm (target ≤ 4.5 nm not met; class-2 amplitude bias
   dominates); surface essentially unchanged vs v6 (validation 3.230 vs 3.191 nm, train
   2.796 vs 2.742 nm, holdout 3.667 vs 3.617 nm); class 3/4 surface error 3.6–6.6 nm
   (validation) / 3.9–4.8 nm (holdout) is kernel-limited.
7. **Process soft-leakage disclosure.** During the Fusion2 candidate search, validation
   columns were printed alongside train metrics; selection was sorted on train-only keys and
   constants were fixed by train clean/pre-onset statistics + the official pooled-40 rule.
   The classifier2 model seed was frozen on train CV (seed 0 weaker than seed 1 on train
   OOF) with no validation-based switch.
8. **Small-sample uncertainty.** Validation n = 50 (one scan = 2% F1; one clean scan = 10%
   validation FAR); the validation-vs-train-OOF macro-F1 gap brackets 0.64; blind evaluation
   uses 50 scans with unknown class/clean mix.

---

## 10. Summary assessment

- **Outcome.** A strictly causal, deterministic detector with NumPy/SciPy-only inference and
  tip-radius and surface reconstruction is packaged and certified on the official harness:
  validation 31/3/6, mean 106.73, median 1.0, macro-F1 0.6394, clean FA 2/10 (pooled
  2/40 = 5.0%); train runtime 97/6/17 (out-of-fold reference 100/6/14), clean FA 0/30;
  holdout 59/0/5, mean 70.63, macro-F1 0.6753, clean FA 4/16, causality audit passed;
  radius 5.66 / 5.73 / 4.86 nm and surface 3.23 / 2.80 / 3.67 nm; blind predictions
  delivered (39 flagged, class counts 11/9/9/10/11). Missed stretch targets: macro-F1
  0.64 < 0.72, mean 106.7 > 100 lines, radius 5.66 > 4.5 nm, clean-FAR generalization
  4/16 on unseen synthetic clean scans.
- **Gain vs the official baseline.** Measured under identical official metric code on
  validation: baseline 16/1/23, mean 283.2, median 184.0, macro-F1 0.2514, radius
  12.07 nm, surface 3.64 nm → FastStep-Fusion 31/3/6 (+15 valid, −17 missed, +2
  premature), mean 106.7 (−62%), median 1.0 (−183 lines), macro-F1 0.6394 (+0.388),
  radius 5.663 nm (−53%), surface 3.230 nm (−11%). Pooled clean FAR is 2/40 = 5.0% for
  both.
- **Measured vs untested.** Measured: all validation/train/holdout detection, per-class,
  confusion, macro-F1, FAR, radius/surface RMSE, calibration and tau equivalence, runtime
  seconds and guard, runtime↔offline consistency, causality audit, earlier-detector and
  classifier-v1 ablations, blind CSV statistics and v6 comparison, source-stratified
  validation accuracy. Untested: blind clean-FAR and class transfer (holdout 4/16 clean FA
  and non-analytic 44% classification accuracy warn against optimism); blind class balance
  being close to truth; organizer hardware/timeout; classifier2 behaviour on hidden
  non-analytic real scans.
- **What the evidence supports.** Every reported number reproduces under the official
  `score.py` / `metrics.py`; strict causality is verified by decoy replay (80/80);
  inference is NumPy/SciPy-only; the detector improves on the official baseline by
  +15 valid detections, −62% mean latency, +0.39 macro-F1 and −53% radius RMSE; the blind
  output is format-verified and hash-checked. Limitations: macro-F1 0.639, class 3 F1
  0.421, clean false alarms at the 5% public budget and 25% on unseen synthetic clean
  scans, and 32–50 s per scan.
- **FastStep-Fusion compared with the earlier own detector (v6).** FastStep-Fusion is
  better on validation (31/3/6, mean 106.7, macro-F1 0.639 vs 26/2/12, mean 200.3,
  macro-F1 0.610; radius 5.66 vs 6.00 nm) and on the synthetic holdout (59/0/5, mean 70.6
  vs 44/1/19, mean 209.6), and it is NumPy/SciPy-only whereas v6 needs
  joblib/scikit-learn, which are not in the organizer's pinned runtime. The cost is
  clean-FAR risk: public pooled clean FAR is unchanged at 2/40, but fresh synthetic
  holdout clean FA rises 0/16 → 4/16 and blind flags rise 31 → 39.
