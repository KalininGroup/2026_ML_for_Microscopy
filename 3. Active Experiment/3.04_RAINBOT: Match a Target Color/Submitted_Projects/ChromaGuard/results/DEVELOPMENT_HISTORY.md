# Development record — v0.1 through v0.12

This is a retrospective, transcript-derived record, not a newly executed benchmark. Original v0.1–v0.3 JSON records remain at the repository root. Later results are transcribed from participant terminal output; the CSV leaves unavailable metrics blank and preserves reported precision. Local development data, not hidden leaderboard evidence. Scores from different seeds must not be ranked against one another.

| Version | Approach | Evidence and disposition |
|---|---|---|
| v0.1 | Spatial normalization and hand-engineered flags | Hard 17: 6.073 vs starter 6.848; plain worsened, and a repeat benchmark hit a 10 s timeout. |
| v0.2 | Hybrid starter calibration and anomaly rules | Conservative hybrid 5.502 vs 6.848, F1 0.673. |
| v0.3 | Learned detector with starter white balance | 4.860192839608576; F1 0.9937304075235109 on hard 17. Established development package. |
| v0.4 | Robust global and spatial plastic reference correction | Robust global improved both hard seeds 101 and 211; small plain regression. Packaged. RGB field and shared field rejected for inconsistent improvement. |
| v0.5 | Linear-light response | Plain full 5.0571 vs 5.2518; neither half/full beats baseline on both hard 307 and 419. Reject. |
| v0.6 | Exposure/chromatic gain alternatives | Both worse on hard 523 and 631. Reject. |
| v0.7 | Highlight headroom compression | Smooth improved hard 1051 (7.0365 vs 7.1514) but worsened hard 941 and plain. Reject. |
| v0.8 | Learned colour-response mapping | Group-held-out diagnostics mixed; no official benchmark improvement established. |
| v0.9 | Offline external-chart calibration | Fit halted because measurements.csv was empty. Actual calibration data not supplied; no measured improvement. |
| v0.10 | Multi-reference learned correction | Six-group, two-seed screening; no candidate passed. Preserve v0.3. |
| v0.11 | Conservative optical reflection correction | Official evaluator hard 877477 returned same rounded metrics as v0.4 (7.21). Not a score improvement. |
| v0.12 | Self-validating spatial illumination | Hard 877477 improved 7.21 → 7.01, 105% Kept, unchanged rounded Flags. One matched seed only; promising candidate. |

## Detailed diagnostic tables

- [v0.4–v0.5 colour-specific, per-dataset stability and reference spread](colour_diagnostics_v04_v05.csv) (17 rows).
- [v0.10 group-dependent diagnostic and original drift](v10_group_diagnostics.csv) (18 rows).
- [Channel saturation and clipping diagnostics](clipping_diagnostics.csv) (54 rows).

All are transcribed from terminal messages; they are not independent reruns.

## v0.8 group-held-out training-only diagnostic

These are the diagnostic values printed by the training script; not official aggregate scores.

| Held-out group | Samples | Baseline | Half | Full |
|---|---:|---:|---:|---:|
| production_green | 129600 | 3.296907 | 3.317009 | 3.332753 |
| production_orange | 114048 | 3.934020 | 3.929393 | 3.888810 |
| production_blue | 129600 | 3.974767 | 3.974877 | 3.995651 |
| stability_green | 115776 | 4.305659 | 4.305457 | 4.331189 |
| stability_orange | 101952 | 4.995506 | 4.987489 | 4.966199 |
| stability_blue | 120960 | 4.666512 | 4.676674 | 4.715698 |

## v0.10 screening

435 photographs visited, 387 used, 48 skipped. Screening seeds 2053, 2063. Average baseline diagnostic error 4.3523074332.

| Variant | Diagnostic error | Relative improvement | Groups improved | Original drift RGB RMSE | Passed |
|---|---:|---:|---:|---:|---|
| Half | 4.3662731895 | -0.3209% | 2 | 0.4757008393 | No |
| Full | 4.4486721756 | -2.2141% | 1 | 0.9552651035 | No |

No approved candidates; official benchmark skipped by the script.

## Clipping diagnostic

Participant reported mean liquid channel saturation (percent) from public photos: production_blue [2.339, 0.814, 1.017], production_green [3.83, 1.143, 0.345], production_orange [14.682, 0.994, 0.202], stability_blue [0, 0.497, 0.766], stability_green [0, 1.099, 0], stability_orange [98.566, 0.05301, 0]. Orange stability sequence red-channel clipping mean 62.611%. This motivates caution: clipped inputs lack recoverable information. No colour-lookup or known-recipe correction should be used.

## v0.12 test

The previous synthetic smoke test used a constructed illumination gradient and the actual exported model. Well-region RGB MAE v0.4 = 5.3555684812; v0.12 = 1.4813101657. Clean synthetic input unchanged, detector flags unchanged. This is synthetic evidence, not a real camera or official aggregate score.

The participant subsequently measured 435 public photographs using the official evaluator with hard seed 877477: 7.01 score, 4.82 Match, 4.36 Stable, 105% Kept, 1.00 rounded Flags, slowest image 1.18 s. See exact transcript. Baseline v0.4 7.21 on same seed. v0.11 also 7.21.

## Reproducibility

Archived packages carry identical trained model weights (SHA-256 of detector_v03.npz: 4085fe3296cadd554d02ac83e64985e526f1b6dbaeb55ed62ae9a34638932f43). ZIP byte hashes and source paths are recorded in the update manifest. The v0.12 ZIP SHA-256 is 3722d5da9a20296133eeea7eeda94c0ecd78b6613076f312258e23534fa5f3db.

Run later experiment scripts from repository root against the exact v0.3 ZIP and upstream commit. The historical artifacts were not overwritten. Calibration kit template intentionally contains no invented measurements.

## Scientific caveats

The reported photometric discrepancies include real pigment settling, camera response and clipping; these effects must not all be removed. Same-seed comparisons are fairer than absolute results across different random lighting. Group-disjoint OOF diagnostics still use development groups and threshold selection. Plain-image OOF F1 remains low (0.17391). Physical deployment and independent new-capture validation remain pending.
