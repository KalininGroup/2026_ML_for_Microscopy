# 3.19 Know when to stop (carbide area fraction, HCCI SEM)

**Scoring rule (docs/evaluation.md, quoted):** fraction MAE = `100*|pred - ref|` in percentage points, aggregated inside each specimen, then macro-averaged over the 3 held-out specimens; cost proxy = `sum(dwell_us) * registered_crop_pixels` over distinct requested views (an upgraded ROI pays for low AND high); random comparator uses exactly the same number of upgrades, seeds 0-19; report accepted coverage and per-specimen outcomes. No single leaderboard score; the kit asks for an error-cost-coverage tradeoff against training mean / always-low / always-high / random-upgrade.

Data: `3_19/HCCI Dataset .zip` (MD5-checked by the kit's downloader) -> 12 ROIs x {bse,se} x {low,high} on the common 1024 crop, in `cache/s319_kit/.../data/processed` (not committed). Kit unmodified; my code imports it via `PYTHONPATH`.

## Reproduce (from repo root)
```
$env:PYTHONPATH="$PWD\cache\s319_kit\michack3-reliable-sem-main\src"
python cache/s319_kit/michack3-reliable-sem-main/scripts/run_baseline.py --data cache/s319_kit/michack3-reliable-sem-main/data/processed --output results/public --abstain   # official baseline
python c3p19/perview.py     # LOSO per-view predictions + inner folds -> c3p19/perview.json (deterministic, seeds fixed)
python c3p19/policy.py      # estimators, nested selection, upgrade vs random (20 seeds), abstention
python c3p19/shift.py       # signed errors, OOD score, risk-vs-error correlation
```

## Method
Pixel classifier on 4x-downsampled, percentile-normalised images: multi-scale (sigma 1-16) Gaussian mean, local std and gradient-energy features. The carbide is the smooth phase, so texture matters, not only brightness (brightness polarity varies with specimen/etch; the kit's single global threshold cannot capture this). One model per view (logistic regression and gradient boosting), trained only on the 2 training specimens; fraction = mean soft probability. Fusion = mean over views/models. Risk scores (image-only): disagreement (std) among bse_low/se_low x logreg/gbm predictions; OOD distance of the ROI's intensity/texture statistics to the nearest training ROI.

## Results (macro MAE over 3 held-out specimens, pp; cost per ROI)
| Method | MAE pp | per-specimen (AsCast / WC / AC) | cost |
|---|---:|---|---:|
| Training mean | 14.26 | 17.9 / 8.3 / 16.5 | 0.42M |
| Kit always-low (fitted threshold) | 20.06 | | 0.42M |
| Kit always-high | 20.97 | | 10.9M |
| Kit quality gate / random upgrade s17 | 22.35 / 19.48 | | 5.7M |
| bse_low classifier | 15.8-16.5 | 22.9 / 19.2 / 5.3 (gbm) | 0.42M |
| se_low classifier | 11.5-11.6 | 13.9 / 10.2 / 10.5 (lr) | 0.42M |
| **bse_low + se_low (lr+gbm mean)** | **10.60** | 18.5 / 6.8 / 6.5 | 0.84M |
| all four views | 10.42 | 17.5 / 7.7 / 6.1 | 21.8M (low+se_low+both high) |
| nested choice (estimator picked on inner folds) | 11.61 | 17.5 / 6.9 / 10.5 | varies |

Notes: (1) The cheap complementary SE-low view is the useful extra observation: it halves the error relative to the kit thresholds for 2x the low cost; adding both high-dwell views gains only 0.2 pp for ~26x the cost. (2) Candidate estimators were compared on the same three specimens, so 10.60 is optimistic; the nested (inner-fold) selection gives 11.61, which is the number to quote as the honest estimate. Both beat the training mean (14.26) and every kit control. Only 12 ROIs / 3 specimens: differences of ~1 pp are not significant.

## Upgrade policy (base = bse_low+se_low, upgrade = all four; rank by disagreement)
| upgrades | gate MAE | random MAE (20 seeds, mean [min,max]) |
|---|---:|---|
| 0% | 10.60 | 10.60 |
| 25% | 10.41 | 10.54 [10.10, 11.06] |
| 50% | 10.87 | 10.44 [9.97, 11.01] |
| 75% | 10.75 | 10.46 [10.12, 10.91] |
| 100% | 10.42 | 10.42 |
**The disagreement gate does not beat equal-budget random upgrades** (same conclusion as the kit's gate, but at lower error). Reason: high-dwell views barely change the estimate, so there is little to gain by choosing where to upgrade.

## Abstention / reliability (negative result)
corr(disagreement, |error|) = 0.05 (Pearson), Spearman -0.01; OOD score vs |error| Spearman -0.04, over 12 ROIs. Accepted-coverage curves (conditional MAE 7.6-8.7 at coverage 0.75-0.25 vs 10.6 accept-all) are not trustworthy evidence of a working gate: with 12 ROIs they come from dropping 3-9 ROIs and the risk scores have no rank correlation with error. We do not claim a calibrated reliability estimate.

## Failure case (confident wrong stop)
`AsCast_Detail_Nital`: predicted fraction is 41.9 pp too low (reference 0.620). AsCast has a mean signed error of -18.0 pp while the other two specimens are +4.8 / +4.7: a specimen-level systematic bias (extrapolation: AsCast has the highest carbide fractions, 0.33-0.62, outside the training range of the other two specimens, 0.19-0.42; and the Nital detail view shows carbide with the opposite visual contrast). Disagreement flagged it (0.114 is the highest of AsCast) but the same score is high on other ROIs with small error, so it is not usable as a rule. This is a distribution-shift problem across specimen states that more dwell on the same detector does not fix.

## Limits
3 specimens, 12 labelled ROIs; labels are approximate (WEKA + expert correction); cost is a dwell*pixels proxy, not time/dose; policy is a batch allocation, not a validated per-frame controller; all estimator choices except the nested row were looked at on the held-out specimens.

## Sequential decision trace through Replay (c3p19/trace.py, notebook c3p19/3_19_know_when_to_stop.ipynb, output c3p19/decision_trace.csv)
Policy: request bse_low, then se_low; risk = std of the 4 cheap predictions; if risk > tau (median inner-fold risk of the training specimens) pay for both high views, and if the cheap-view risk is still > tau flag UNRELIABLE. Results on 12 held-out ROIs: coverage 0.67 (8 accepted), **5 wrong stops of 8 accepted (62.5%, error > 5 pp)**, accepted-set macro MAE 12.5 pp vs 10.9 pp when accepting everything, 4 ROIs upgraded and the upgrade lowered the error in only 1 of them, mean cost 7.8M. So the tested reliability rule is not useful; the cheap SE view is the part that helps.
