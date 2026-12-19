# E3: reliability check (predicted error of the fused estimate), leave one specimen out

## (a) Model chosen per fold and state

Leave-one-region-out mean |predicted - actual error| (pp) over the fold's calibration regions. The chosen model's number is its selection score: the minimum over the N selectable models of that fold and state, so it is optimistic as an estimate of the chosen model's own error.

| Fold (held-out specimen) | State | Chosen | Fallback used | Selection score (pp; minimum over N candidates, optimistic) | N | LOO M0 | LOO disagree_frac | LOO starter |
|---|---|---|---|---|---|---|---|---|
| outer_AsCast (AsCast) | bse_low | thr_sens+tta_spread | no | 1.708 | 16 | 2.037 | n/a | 1.986 |
| outer_AsCast (AsCast) | bse_low+se_low | sdc | no | 0.685 | 28 | 1.516 | 1.150 | 1.268 |
| outer_AsCast (AsCast) | bse_low+se_low+bse_high | sdc | no | 0.727 | 28 | 1.517 | 0.908 | 1.580 |
| outer_AsCast (AsCast) | bse_low+bse_high | sdc | no | 1.213 | 16 | 1.820 | n/a | 2.228 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low | sdc | no | 2.756 | 16 | 8.710 | n/a | 8.341 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low | sdc | no | 4.070 | 28 | 9.761 | 9.473 | 7.060 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low+bse_high | sdc+tta_spread | no | 1.512 | 28 | 7.870 | 9.614 | 7.411 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+bse_high | thr_sens+sdc | no | 1.162 | 16 | 3.746 | n/a | 4.433 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low | boundary_len+sdc | no | 3.183 | 16 | 4.254 | n/a | 5.021 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low | uncertain_share+sdc | no | 3.610 | 28 | 6.314 | 7.358 | 6.303 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low+bse_high | uncertain_share+disagree_frac | no | 2.209 | 28 | 3.859 | 3.921 | 3.757 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+bse_high | tta_spread | no | 1.340 | 16 | 2.170 | n/a | 2.219 |

## (b) Held-out performance, outer seed 0, 12 regions per state

| State | Model | Mean abs(pred - actual) (pp) | Spearman within-fold mean (ranking) | Spearman pooled (mixes folds) | Accepted, within | Accepted, outside (wrong accept) | Rejected, within | Rejected, outside | Coverage | MAE accepted (pp) | MAE all (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bse_low | chosen | 2.56 | 0.33 | 0.29 | 9 | 0 | 3 | 0 | 0.75 (9/12) | 2.53 | 2.43 |
| bse_low | starter features (3) | 5.96 | -0.07 | -0.40 | 5 | 0 | 7 | 0 | 0.42 (5/12) | 1.74 | 2.43 |
| bse_low | M0 | 3.46 | n/a | -0.59 | 8 | 0 | 4 | 0 | 0.67 (8/12) | 3.11 | 2.43 |
| bse_low+se_low | chosen | 2.11 | 0.40 | 0.43 | 9 | 0 | 3 | 0 | 0.75 (9/12) | 0.91 | 1.48 |
| bse_low+se_low | disagree_frac alone | 6.28 | -0.20 | -0.43 | 3 | 0 | 9 | 0 | 0.25 (3/12) | 1.60 | 1.48 |
| bse_low+se_low | starter features (3) | 6.63 | 0.33 | 0.10 | 5 | 0 | 7 | 0 | 0.42 (5/12) | 0.99 | 1.48 |
| bse_low+se_low | M0 | 4.68 | n/a | -0.38 | 4 | 0 | 8 | 0 | 0.33 (4/12) | 1.87 | 1.48 |
| bse_low+se_low+bse_high | chosen | 1.38 | 0.05 | 0.39 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.14 | 1.14 |
| bse_low+se_low+bse_high | disagree_frac alone | 3.47 | -0.20 | 0.22 | 8 | 0 | 4 | 0 | 0.67 (8/12) | 1.71 | 1.14 |
| bse_low+se_low+bse_high | starter features (3) | 4.66 | -0.13 | -0.07 | 5 | 0 | 7 | 0 | 0.42 (5/12) | 0.66 | 1.14 |
| bse_low+se_low+bse_high | M0 | 3.27 | n/a | -0.21 | 8 | 0 | 4 | 0 | 0.67 (8/12) | 1.38 | 1.14 |
| bse_low+bse_high | chosen | 1.49 | -0.07 | -0.30 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.47 | 1.47 |
| bse_low+bse_high | starter features (3) | 2.98 | 0.07 | -0.34 | 8 | 0 | 4 | 0 | 0.67 (8/12) | 1.36 | 1.47 |
| bse_low+bse_high | M0 | 2.03 | n/a | -0.33 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.47 | 1.47 |

## (c) Spread over outer seeds [0, 1, 2] (chosen model; spread over outer seeds, risk models fitted on inner seed 0)

- bse_low: mean abs(pred - actual) 1.32-2.56 pp; Spearman within-fold mean (ranking) 0.33-0.93; Spearman pooled 0.29-0.86; wrong accepts 0-0; coverage 0.67-0.75; MAE accepted 2.39-2.67 pp; MAE all 2.43-3.60 pp (min-max).
- bse_low+se_low: mean abs(pred - actual) 2.11-3.56 pp; Spearman within-fold mean (ranking) 0.33-0.40; Spearman pooled 0.24-0.43; wrong accepts 0-2; coverage 0.75-0.75; MAE accepted 0.91-2.81 pp; MAE all 1.48-4.33 pp (min-max).
- bse_low+se_low+bse_high: mean abs(pred - actual) 1.38-2.46 pp; Spearman within-fold mean (ranking) -0.09-0.05; Spearman pooled 0.04-0.49; wrong accepts 0-3; coverage 1.00-1.00; MAE accepted 1.14-3.22 pp; MAE all 1.14-3.22 pp (min-max).
- bse_low+bse_high: mean abs(pred - actual) 1.49-1.77 pp; Spearman within-fold mean (ranking) -0.07-0.33; Spearman pooled -0.36--0.20; wrong accepts 0-0; coverage 0.92-1.00; MAE accepted 1.47-1.78 pp; MAE all 1.47-1.58 pp (min-max).

## (d) Held-out regions, outer seed 0, chosen model

| State | Region | Estimate | Actual error (pp) | Predicted error (pp) | Accept | Correct? |
|---|---|---|---|---|---|---|
| bse_low | AsCast_Detail_Nital | 0.6630 | 4.26 | 11.03 | no | no |
| bse_low | AsCast_Detail_Vilella | 0.4120 | 4.62 | 1.70 | yes | yes |
| bse_low | AsCast_Overview_Nital | 0.3946 | 1.66 | 6.19 | no | no |
| bse_low | AsCast_Overview_Vilella | 0.3526 | 2.72 | 3.21 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Nital | 0.4262 | 0.93 | 3.01 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Vilella | 0.4017 | 0.17 | 2.85 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Nital | 0.2360 | 1.77 | 4.40 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Vilella | 0.2791 | 1.37 | 3.66 | yes | yes |
| bse_low | Q980_9h_AC_Detail_Nital | 0.2478 | 3.06 | 6.27 | no | no |
| bse_low | Q980_9h_AC_Detail_Vilella | 0.1973 | 0.41 | 3.26 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Nital | 0.1630 | 4.56 | 4.43 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Vilella | 0.1805 | 3.58 | 3.64 | yes | yes |
| bse_low+se_low | AsCast_Detail_Nital | 0.6552 | 3.47 | 1.36 | yes | yes |
| bse_low+se_low | AsCast_Detail_Vilella | 0.4510 | 0.72 | 1.27 | yes | yes |
| bse_low+se_low | AsCast_Overview_Nital | 0.4379 | 2.67 | 4.01 | yes | yes |
| bse_low+se_low | AsCast_Overview_Vilella | 0.3315 | 0.61 | 1.93 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Nital | 0.4238 | 0.69 | 0.64 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Vilella | 0.4010 | 0.10 | 0.30 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Nital | 0.2226 | 0.43 | 2.51 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Vilella | 0.2774 | 1.19 | 1.55 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Detail_Nital | 0.2697 | 0.87 | 6.98 | no | no |
| bse_low+se_low | Q980_9h_AC_Detail_Vilella | 0.1957 | 0.25 | 4.29 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Nital | 0.1712 | 3.74 | 8.53 | no | no |
| bse_low+se_low | Q980_9h_AC_Overview_Vilella | 0.1860 | 3.03 | 5.36 | no | no |
| bse_low+se_low+bse_high | AsCast_Detail_Nital | 0.6367 | 1.62 | 1.52 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Vilella | 0.4582 | 0.01 | 1.24 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Overview_Nital | 0.3874 | 2.38 | 4.34 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Overview_Vilella | 0.3343 | 0.88 | 1.85 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4253 | 0.84 | 0.00 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4010 | 0.09 | 0.00 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2258 | 0.75 | 0.42 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2753 | 0.99 | 0.00 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2774 | 0.10 | 4.01 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1957 | 0.25 | 3.39 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1723 | 3.63 | 2.91 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1945 | 2.18 | 4.47 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Nital | 0.6256 | 0.51 | 2.11 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Vilella | 0.4233 | 3.49 | 1.43 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Nital | 0.3976 | 1.36 | 3.03 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Vilella | 0.3434 | 1.79 | 1.44 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4274 | 1.05 | 1.60 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4011 | 0.11 | 1.51 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2334 | 1.50 | 2.57 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2758 | 1.03 | 2.10 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2812 | 0.28 | 2.50 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1963 | 0.31 | 0.00 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1685 | 4.01 | 0.44 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1941 | 2.22 | 0.20 | yes | yes |

## (e) Fusion modes per state (rows: single / pixel / fraction_mean)

| State | Calibration rows, all folds | Held-out rows, outer seed 0 | Held-out rows, all seeds [0, 1, 2] | Held-out rows with mode_rare, seed 0 |
|---|---|---|---|---|
| bse_low | 24 / 0 / 0 | 12 / 0 / 0 | 36 / 0 / 0 | 0 |
| bse_low+se_low | 0 / 23 / 1 | 0 / 12 / 0 | 0 / 33 / 3 | 0 |
| bse_low+se_low+bse_high | 0 / 23 / 1 | 0 / 12 / 0 | 0 / 33 / 3 | 0 |
| bse_low+bse_high | 0 / 24 / 0 | 0 / 12 / 0 | 0 / 36 / 0 | 0 |

mode_rare (heldout.csv): the held-out row's fusion mode occurs in fewer than 2 of that fold's 8 calibration rows at that state.
Calibration set of outer fold S (outer model trained on specimens A and B): the 8 cross-fitted regions, each region of A predicted by inner_B (trained on B only) and each region of B predicted by inner_A. The inner model of S and inner predictions on S's own regions are never used in fold S. Inner seed 0.
Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so calibration errors are probably larger than held-out errors and limits fitted on them are cautious.
Starter features are a comparison only and never selectable: the three ThresholdModel('fitted') features (stability, noise, contrast) of the region's bse_low image, cross-fitted as the starter's QualityGate.fit does (threshold model fitted on the fold's other training specimen for a calibration region, on both training specimens for a held-out region).
Ridge regression only (not the 'one score with a threshold' form of section 7): at most 2 standardised features, centre = mean and scale = max(population std, 1e-5) of the calibration regions, penalty 1 on each feature coefficient and 1e-6 on the intercept (the starter's QualityGate algebra); predicted error = max(0, x . coef) in pp. Accept if the predicted error is at most 5 pp.
Per fold and state, from its calibration regions only: candidates are every existing selectable feature alone and every pair; score = mean leave-one-region-out |predicted - actual| (refit, centre and scale included, on the other regions). Lowest score wins; ties (|difference| <= 1e-12) go to fewer features, then the fixed order (features numbered as listed, singles before pairs, pairs lexicographic). The winner is used only if strictly lower than the fallback: M0 (mean calibration error) at states without detector disagreement, disagree_frac alone otherwise. The chosen model is refitted on all calibration regions.
Map features (uncertain_share, thr_sens, boundary_len, sdc) use the state map: the fused map (mode pixel) or the single view's map (mode single). In mode fraction_mean (an alignment failed, no fused map) each is the mean of that feature over the state's own unshifted per-view maps.
Estimate: the preregistered fused fraction (PREREGISTRATION.md section 5) of the state's views, p > 0.5. Actual error = |estimate - reference| in pp; within tolerance means at most 5 pp. Correct = accepted and within, or rejected and outside.
Seeds other than 0: the same risk models applied to that outer seed's maps (spread over outer seeds, risk models fitted on inner seed 0).
Spearman: the within-fold value (mean over the three folds of the rank correlation of predicted and actual error among a fold's regions) is the ranking number, since each fold has its own risk model. The pooled value mixes the folds' different intercepts (between-fold level differences), so it is not a clean ranking measure. n/a when undefined (a constant prediction or actual error); the within-fold mean is n/a if any fold's value is undefined.
Coverage, MAE accepted and MAE all: regions within a specimen, then specimens (the starter's summarize()).
PREREGISTRATION.md sha256 4a8e31bf6d947a351876182a74218889d832d5458fd1c32f11c5578288d07e82; evaluated 2026-12-15T00:52:58-05:00 (2026-12-15T05:52:58+00:00 UTC).
