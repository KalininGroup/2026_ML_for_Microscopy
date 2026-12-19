# Audits, verification and disclosures

This document records the checks run on the FastStep-Fusion detector in `submission_v7/` and
the caveats that follow from them. The raw evidence is in [`../reports/`](../reports/)
(`v7_2_official.md`, `final_certification_310.md`, `certification_checks.json`,
`causality_audit.json`, `official_calibrate_v7_2.json`, `official_score_*_v7_2.json`,
`official_score_*_cert.json`, `runtime_guard_v7_2.txt`, `blind_validation.json`). The
repository-level self-check `python scripts/verify_results.py` asserts the headline numbers,
the embedded threshold, the audit status and the import guard (47 passed, 0 failed, 1 skipped:
the optional blind-file checksum check, because the blind file is not redistributed).

## 1. Audit summary

| check | result | evidence |
|---|---|---|
| Official harness re-score, validation | 31 / 3 / 6, mean 106.725, median 1.0, macro-F1 0.639422, clean FA 2/10 | `official_score_val_v7_2.json`, `official_score_val_cert.json` |
| Official harness re-score, train | 97 / 6 / 17, mean 113.092, median 5.0, macro-F1 0.848552 (in-sample), clean FA 0/30 | `official_score_train_v7_2.json` |
| Official raw harness + truth, holdout | 59 / 0 / 5, mean 70.625, median 1.0, macro-F1 0.675335, clean FA 4/16 | `official_score_holdout_v7_2.json` |
| Causality replay audit | passed on 80/80 holdout scans; bit-identical prefix | `causality_audit.json` |
| Threshold calibration | `score.py calibrate` = 0.19943460553660383, identical to embedded `TAU` | `official_calibrate_v7_2.json`, `detector_v7.py` |
| Threshold equivalence | triggers and anchors identical at calibrated and offline float64 tau on all 280 scans | `certification_checks.json` |
| Streaming vs offline arrays | validation max abs `p_deg` diff 3.115e-6, 0/50 trigger differences; holdout 1.638e-6, 0/80 | `certification_checks.json` |
| Runtime guard (blocked modules) | 1024 lines in 32.4 s standalone; `blocked_modules_used = NONE` | `runtime_guard_v7_2.txt` |
| Inference imports | 104 module-level imports across 25 files; only NumPy, SciPy, stdlib and local modules | `scripts/verify_results.py` |
| Blind output contract | 50 rows x 12 columns, manifest order/file/sha256 match, invariants hold, MD5 and SHA-256 recorded | `blind_validation.json` |

## 2. Causality audit

- **Decoy replay.** The organizers' harness re-streams each holdout scan with a decoy cut at a
  random line and requires the committed rows before the cut to be identical to the original
  run. `runs/v7_2_holdout/run.json`: `causality_audit = "passed"`, `audit_cuts_per_scan = 1`,
  `audit_seed = 20261203`, 0 defaulted scans, 80/80 scans with an audit record.
- **Design.** No scan identifier, label, order or filename enters the detector. Row `y` uses
  only rows `0..y`; `finalize()` is the only method that sees the whole scan.
- **Prefix check.** An independent trace-prefix check on validation (cut at line 400) showed
  zero changed prefix rows: the streamed `p_deg` before the cut does not depend on any later
  row.
- **Restriction.** The audit proves causality of the streaming outputs for the tested scans;
  it does not by itself prove the classifier or reconstruction generalizes to unseen data.
  Those rest on validation, the fresh synthetic holdout and the limitations in section 9.

## 3. Calibration and threshold equivalence

`score.py calibrate` on the runtime train + validation predictions pools the 40 public clean
scans (30 train + 10 validation), targets FAR 0.05, allows `floor(0.05 * 40) = 2` false alarms,
and returns `tau = nextafter(third-highest clean peak, +inf)`:

- **tau = 0.19943460553660383**, `n_clean_scans = 40`, `n_clean_by_manifest = [30, 10]`,
  `false_alarm_rate_clean = 0.05` (2/40). The embedded `TAU` in `submission_v7/detector_v7.py`
  equals this float exactly.
- The offline float64 Fusion2 threshold is `0.199434606942551`, 1.406e-9 higher. The
  difference comes from float32 streaming rounding of the third-highest clean peak
  (`scan_val_005`, line 414: offline 0.19943460694255097, runtime 0.1994346055366038).
- Clean-peak ranking (runtime): `val_001` 0.90000073 (line 474), `val_024` 0.43018699 (514),
  `val_005` 0.19943461 (414), `train_069` 0.19757001 (661), `train_013` 0.19640494 (1021),
  `train_118` 0.19640493 (254), `train_066` 0.19373371 (350), `train_032` 0.18955716 (982),
  `train_043` 0.18745477 (854), `val_037` 0.18300756 (627).
- Trigger sets and classifier anchors are identical at both thresholds on validation (0/50),
  train (0/150) and holdout (0/80), so every official metric is identical at either value.
- On the blind set, the nearest `p_deg_max` values to tau lie 1.5e-3 above (flagged) and
  3.1-3.3e-3 below (clean); no scan lies inside the 1.4e-9 gap, so the threshold choice cannot
  change any blind flag.

## 4. Streaming runtime vs offline arrays

| split | max abs `p_deg` difference | trigger-presence mismatches | notes |
|---|---|---|---|
| validation | 3.115e-6 (mean per-scan max 4.90e-7) | 0/50 | outcomes identical; 0/50 class differences; macro-F1 0.639422 |
| holdout | 1.638e-6 | 0/80 | - |
| train | 0.8355 (mean per-scan max 0.2795) | 5/150 | offline arrays use out-of-fold sequence models; runtime uses the full model |

The train difference is not a streaming bug: the streaming sequence logit is bit-consistent
with the batch full-model array, but the full and fold sequence models disagree on weak
`raw_seq` values near the gate (`q_seq = 7.3906`). Five train scans flip trigger presence
(`train_002` missed to valid at 434; `train_011`, `train_031`, `train_109` valid to missed;
`train_127` premature to missed) and 28 of 120 degraded scans shift latency, mostly slightly
(net valid -3, missed +3). Train detection is therefore in-sample-like rather than an unbiased
generalization estimate. Validation and holdout are unaffected.

## 5. Runtime guard, imports and determinism

- **Runtime guard.** `reports/runtime_guard_v7_2.txt`:
  `OK detector_v7:Detector: 1024 lines in 32.4s; p_max=0.1978; finalize_keys=[tip_radius_per_line, surface]; blocked_modules_used=NONE`,
  with torch, scikit-learn, joblib and pandas made unimportable during the run.
- **Import audit.** `scripts/verify_results.py` parses every `.py` file in `submission_v7/`
  outside `if __name__ == "__main__"` blocks: 104 module-level imports across 25 files, all
  from NumPy, SciPy, the Python standard library or local modules; no torch, scikit-learn,
  joblib, pandas, tensorflow, keras, lightgbm, xgboost, catboost, onnxruntime or HTTP clients.
  It also launches a fresh interpreter with those packages blocked and checks that
  `detector_v7:Detector` imports and exposes `TAU`.
- **Determinism.** NumPy/SciPy arithmetic, fixed code paths, no randomness or time
  dependence at inference; repeated runs on the same input are bit-identical. Both float
  thresholds give the same triggers and anchors (section 3).
- **Dependencies.** Inference is NumPy/SciPy-only (no PyTorch, no scikit-learn, no joblib at
  inference time) plus the Python standard library. The earlier v6 detector needed
  joblib/scikit-learn/pandas and is kept only under `legacy_v6/` for provenance.

## 6. Blind output contract

- `predictions_v7.csv`: 50 data rows + header, 12 columns in template order (`scan_id`, `file`,
  `sha256`, `degraded`, `predicted_class`, `onset_line`, `p_deg_max`, `p_class_0` .. `p_class_4`).
- `scan_id` order, `file` and `sha256` match the blind-test manifest and template exactly.
- `degraded` in {0, 1}; `onset_line` is -1 if clean, else 103..1023; `predicted_class` is 0 if
  clean, else 1..4; `p_class_*` >= 0 and sum to 1 within 6-decimal rounding; `p_deg_max` in
  [0, 1]; flag consistency `(p_deg_max >= tau) == degraded` holds on all 50 rows.
- Zero row-level violations. File size 8,556 bytes; MD5 `d5a3a59b77d5597b788c0336ee33e13e`;
  SHA-256 `3db5b3dccb7873ee46e9dbbc17263f140d2fa58ecfb671d82f6bd1f588733774`.
- `reports/blind_validation.json` is a sanitized public copy: per-scan prediction rows are
  removed; the blind scans, labels and prediction file are not redistributed.

## 7. Calibration procedure and independent re-score

- **Frozen artifacts.** The detector code, constants, weights and threshold were fixed before
  final scoring. The independent re-score re-ran `score.py` / `metrics.py` on the frozen run
  outputs and re-derived validation, train and holdout metrics, calibration, radius/surface
  RMSE, runtime statistics and the blind-file contract; every metric matched the consolidated
  results (`reports/v7_2_official_results.json`).
- **Two float thresholds.** Official score JSONs exist at the calibrated tau
  (`official_score_*_v7_2.json`) and at the offline float64 tau (`official_score_*_cert.json`);
  all metric fields are identical, only the recorded `tau` differs.
- **Reproduction command.** `python scripts/verify_results.py` from the repository root
  re-checks the shipped JSONs, the embedded `TAU`, the causality audit summary and the import
  guard in about 2 s.

## 8. Selection protocol and fusion-search disclosure

- **Thresholds and guards.** All Fusion2 guards and constants (`q_seq`, `k_seq`, `q_gsolo`,
  `b0_gsolo`, `tau_E`, `scale`) were fixed from training clean and pre-onset statistics; the
  official threshold `tau` is the pooled-40 clean calibration required by the challenge
  protocol. The classifier seed was frozen on train cross-validation; no validation-based
  switch was made.
- **Validation visibility during the Fusion2 candidate search.** The grid scripts printed
  candidate validation metrics alongside train metrics, so validation performance was visible
  while candidates were compared. Candidate ranking used train-only keys (train mean latency,
  valid, premature, clean false alarms). Validation was not used to choose the thresholds, but
  its visibility during the search is disclosed here.
- **Train split use.** The 150-scan train split was used for the sequence and classifier
  modules and for its 30 clean scans in the pooled threshold calibration; the runtime train
  score is therefore in-sample. The offline out-of-fold reference (100 / 6 / 14, mean 110.32,
  median 3.5, macro-F1 0.6722-0.7256) is the non-in-sample train reference.
- **Holdout use.** The 80 fresh-seed synthetic scans were generated with unused seeds, never
  used to select models or thresholds, and scored once as a frozen check.
- **Blind use.** No blind data was used for tuning; only aggregate prediction statistics are
  reported and labels are hidden.
- **Training-time feature-order convention.** The classifier's `x_q6_*` compatibility features
  follow the interleaved order for scans whose Fusion2 anchor equals the base-fusion anchor
  (84% of validation) and the grouped order otherwise, matching the frozen training cache. The
  runtime reproduces this convention exactly so validation outputs match the trained model; a
  clean retrain would remove it (4 of 530 features, ensemble weight 0.15).
- **Training data coverage.** Detector models were trained on synthetic scans from the
  organizers' simulator. Non-analytic surfaces (SimuScan, afMLevel-like) were seen only through
  the public train/validation scans for the sequence and classifier modules, not for the
  morphological cascade.

## 9. Residual risks and limitations

1. **Clean false alarms at the calibration boundary.** Pooled public clean FAR is 2/40 = 5.0%
   (validation 2/10 = 20%, train 0/30), exactly the budget. Fresh synthetic holdout clean FAR
   is 4/16 = 25%. Because `tau` is pinned to the third-highest public clean peak, any unseen
   clean scan with an extreme natural row transition can fire. On the blind set 39/50 scans are
   flagged (earlier v6: 31/50); hidden clean scans among them are the main blind-set risk. A
   more conservative operating point (raising `q_seq`, untested after freeze, or the
   intermediate build) reduces this at a cost in weak sequence catches.
2. **Classifier robustness and transfer.** Validation macro-F1 0.6394 is below the 0.72
   stretch target; double-tip (class 3) F1 is 0.421 (4/10 correct, 3 missed, 3 called
   fracture). Source transfer is weak: analytic validation scans are 28/41 correct (68.3%)
   versus 4/9 (44.4%; degraded 2/6) for non-analytic scans; source-grouped CV out-of-fold is
   0.632 and leave-source-out accuracy is 0.20 on the 15 non-analytic degraded train scans.
   If the hidden set contains many experimental-like surfaces, F1 will be lower.
3. **Train numbers are in-sample and fold-fragile.** Runtime train 97/6/17, mean 113.09,
   macro-F1 0.8486 versus offline out-of-fold 100/6/14, mean 110.32. Five trigger-presence
   flips and 28 latency shifts come from full-versus-fold sequence evidence near the gate.
4. **Runtime.** 43.9-50.1 s per scan mean under multi-worker CPU contention; 32.4 s standalone;
   audit replays roughly double holdout-style time. Per-line streaming is faster than 1-2.5 Hz
   acquisition, but a hidden harness with a tight total timeout and serial execution is a
   practical risk.
5. **Maintainability conventions.** `classifier2` relies on the documented `x_q6_*` ordering
   and anchor convention; `online_expert.py` matches cached offline expert features to about
   2e-4 relative; any refactor needs full re-verification. `scan_train_146` has a surface-truth
   sha mismatch and is reported separately (surface n=104 sha-verified: 2.796 nm).
6. **Reconstruction gaps.** Radius RMSE 5.66 nm (target 4.5 nm not met; class-2 amplitude bias
   dominates); surface RMSE is essentially unchanged relative to the earlier v6 detector
   (validation 3.230 vs 3.191 nm, train 2.796 vs 2.742 nm, holdout 3.667 vs 3.617 nm);
   class 3/4 surface error is kernel-limited (3.6-6.6 nm validation, 3.9-4.8 nm holdout).
7. **Small-sample uncertainty.** Validation n=50: one scan is 2% F1 and one clean scan is 10%
   validation FAR. Classifier seed variance is about +/-0.02. The validation-versus-train-OOF
   macro-F1 gap brackets roughly 0.64; the blind set has 50 scans with an unknown class/clean
   mix.
8. **Blind-set composition unknown.** The blind predictions flag 39/50 scans with class counts
   9/9/10/11; if the hidden class balance or clean fraction differs from validation, both FAR
   and macro-F1 will differ from the validation numbers.

## 10. What is not claimed

- No blind-test score or hidden-test performance is claimed; blind labels are hidden.
- Train metrics (97/6/17, macro-F1 0.8486) are in-sample and are not a generalization estimate.
- The synthetic holdout uses the same simulator; it does not cover non-analytic or
  experimental-like surfaces.
- No comparison with other teams' entries is made, and no code, data or benchmark result from
  another entry is used or cited.
- Reconstruction surface RMSE is reported only on analytic scans, the only scans with locally
  verifiable surface truth.
