# Written protocol (preregistration) (2026-12-16, written BEFORE running any of this)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.

## A. IoU diagnosis of B (measurement, does not choose a model)
- B = random forest of `claude_code_r2.py` without extra data (EXTRA=0), seed 12345, decision boundary 0.5.
- Regimes: INTRA (same specimen, leaves one whole region out) and CROSS (trains on 1 specimen, evaluates the other 2; same as the internal bench).
- Metrics per region: IoU, predicted-real fraction (signed), error at the boundary (<=3 px) and in the body.
- Reading: intra high and cross low -> transfer/prior; both low -> the BSE image is not enough.
- Trivial reference: "all carbide" has IoU = real fraction.

## B. SE+BSE experiment (one single change on B)
- Change: the same random forest with the features of `bse_low` and `se_low` concatenated. It costs both views.
- ONE run of the internal bench, seed 12345.
- Success: MAE(all) <= 13.5 pp (B bse_low = 14.00 ± 0.07 across seeds).
- If > 13.5: refuted, no variants are tried to rescue it.
- Secondary (descriptive): signed bias per specimen; comparison with B bse_high (13.20) at the cost of each one.
- Limit: with 24 rows and 3 specimens, differences of 0.5 pp may be noise.

## Results A and B (2026-12-16)
- IoU B bse_low: intra 0.686 (|err| 7.2 pp) vs cross 0.586 (14.0 pp). bse_high: 0.731 (5.5) vs 0.617 (13.2) -> the main problem is the TRANSFER/prior.
- SE+BSE: 14.81 pp > 13.5 -> REFUTED. No variants are tried.

## C. E2: prevalence correction without labels (Saerens EM) — written BEFORE running it
- On B bse_low (EXTRA=0, seed 12345). OOB probabilities of the random forest calibrated with isotonic regression (classes re-weighted to 50/50).
- On each test image: EM from pi=0.5 (tol 1e-6, max 500); fraction = pi. No adjustable hyperparameters. ONE run.
- Refutation: MAE(all) > 13.5, or the average of |bias per specimen| does not drop >= 30 % (from 11.66 to <= 8.16).
