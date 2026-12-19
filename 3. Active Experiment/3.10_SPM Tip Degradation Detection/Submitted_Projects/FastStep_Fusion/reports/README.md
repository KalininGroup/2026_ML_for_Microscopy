# reports/ — official results and verification artifacts

All files here are outputs of the organizers' Challenge 3.10 evaluation harness or of our
own verification runs on the detector in `submission_v7/`. Every headline number is asserted
by `python scripts/verify_results.py`.

| file | what it is |
|---|---|
| `v7_2_official.md` | Official results report: pipeline, streaming-vs-offline checks, validation / train / holdout tables, per-class latency and confusion, calibration, runtime, comparison with the official baseline and the earlier own detector (v6), risks. |
| `final_certification_310.md` | Independent certification: re-scored official metrics, tau equivalence, runtime-vs-offline, reconstruction RMSE, holdout causality audit, blind-test validation and residual risks. |
| `v7_2_official_results.json` | Consolidated results JSON: calibration, runtime, validation / train / holdout metrics, per-class tables, per-scan outcomes, reconstruction RMSE, ablation comparison. |
| `official_score_val_v7_2.json` | Official `score.py score` output for validation at calibrated tau (50 scans). |
| `official_score_train_v7_2.json` | Official `score.py score` output for train at calibrated tau (150 scans; in-sample for the full models). |
| `official_score_holdout_v7_2.json` | Official `score.py score` output for the fresh-seed synthetic holdout at calibrated tau (80 scans). |
| `official_score_{val,train,holdout}_cert.json` | Independent re-score at the offline float64 tau `0.199434606942551`. All metric fields are identical to the calibrated-tau files; only the `tau` field differs. |
| `official_calibrate_v7_2.json` | Official `score.py calibrate` output: pooled 40 clean scans, tau = 0.19943460553660383, FAR 2/40 = 0.05. |
| `official_calibrate_cert.json` | Independent recalibration (identical tau). |
| `certification_checks.json` | Machine-checked certification: tau round-trip and equivalence on 280 scans, runtime-vs-offline `p_deg` differences, reconstruction and classifier summaries, runtime statistics. |
| `causality_audit.json` | Summary of the official decoy-replay causality audit on the 80 holdout scans (`causality_audit = passed`, 1 decoy cut per scan, 0 defaulted scans, cut lines per scan). |
| `runtime_guard_v7_2.txt` | Log of the standalone NumPy/SciPy-only runtime-guard run (`blocked_modules_used = NONE`, 1024 lines in 32.4 s). |
| `blind_validation.json` | Contract validation of the 50-scan blind predictions file `predictions_v7.csv` (row/column checks, manifest order, flag consistency, MD5/SHA-256, aggregate descriptive statistics, comparison with the earlier own detector v6). Sanitized public copy: per-scan blind predictions are not included; the blind file itself and the blind data are not shipped. |
