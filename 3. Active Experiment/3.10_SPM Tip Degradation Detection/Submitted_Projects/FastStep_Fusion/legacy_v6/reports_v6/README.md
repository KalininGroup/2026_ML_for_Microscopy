# Reports (raw JSON artifacts)

- `v6_val_score_report.json` — official `score.py score` on runs/v6_val (validation 50 scans, tau=0.9752239588496892)
- `v6_val_rigor_report.json` — bootstrap CIs, per-source breakdown, tau sensitivity for validation
- `train_v6_score_report.json` — official score on the 150-scan train split (no model fitting on train)
- `train_v6_rigor_report.json` — bootstrap CIs and per-source breakdown for train
- `holdout_v6_score_report.json` — fresh-seed synthetic holdout (80 scans, idx 2000–2079), official raw harness with replay causality audit (passed 80/80)
- `calibrate_v6_pooled40.json` — official `score.py calibrate` on gated train+val predictions (40 clean scans) → tau = 0.9752239588496892, FAR = 0.05

These files allow the numbers in RESULTS.md / SUMMARY_3.10.md to be checked without downloading the official 1.68 GB data package.
