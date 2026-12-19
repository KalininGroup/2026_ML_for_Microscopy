# E3: reliability check (predicted error of the fused estimate), leave one specimen out

## (a) Model chosen per fold and state

Leave-one-region-out mean |predicted - actual error| (pp) over the fold's calibration regions. The chosen model's number is its selection score: the minimum over the N selectable models of that fold and state, so it is optimistic as an estimate of the chosen model's own error.

| Fold (held-out specimen) | State | Chosen | Fallback used | Selection score (pp; minimum over N candidates, optimistic) | N | LOO M0 | LOO disagree_frac | LOO starter |
|---|---|---|---|---|---|---|---|---|
| outer_AsCast (AsCast) | bse_low | sdc+tta_spread | no | 1.052 | 16 | 1.873 | n/a | 2.232 |
| outer_AsCast (AsCast) | bse_low+se_low | sdc+disagree_pixels | no | 0.636 | 28 | 1.243 | 1.084 | 1.267 |
| outer_AsCast (AsCast) | bse_low+se_low+bse_high | uncertain_share+sdc | no | 0.491 | 28 | 1.227 | 0.805 | 1.405 |
| outer_AsCast (AsCast) | bse_low+bse_high | sdc+tta_spread | no | 0.753 | 16 | 1.588 | n/a | 1.958 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low | sdc | no | 2.181 | 16 | 3.899 | n/a | 4.790 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low | boundary_len+disagree_frac | no | 5.147 | 28 | 7.473 | 6.964 | 8.362 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low+bse_high | sdc+disagree_frac | no | 3.937 | 28 | 4.778 | 4.161 | 5.830 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+bse_high | thr_sens+sdc | no | 1.819 | 16 | 2.011 | n/a | 2.732 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low | uncertain_share+sdc | no | 1.610 | 16 | 1.848 | n/a | 2.112 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low | sdc+tta_spread | no | 3.145 | 28 | 3.825 | 4.112 | 3.764 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low+bse_high | thr_sens+disagree_pixels | no | 1.049 | 28 | 1.870 | 2.116 | 2.077 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+bse_high | tta_spread | no | 1.550 | 16 | 1.765 | n/a | 1.447 |

## (b) Held-out performance, outer seed 2, 12 regions per state

| State | Model | Mean abs(pred - actual) (pp) | Spearman within-fold mean (ranking) | Spearman pooled (mixes folds) | Accepted, within | Accepted, outside (wrong accept) | Rejected, within | Rejected, outside | Coverage | MAE accepted (pp) | MAE all (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bse_low | chosen | 2.38 | 0.40 | 0.10 | 9 | 2 | 0 | 1 | 0.92 (11/12) | 3.07 | 3.60 |
| bse_low | starter features (3) | 3.46 | 0.33 | -0.06 | 3 | 2 | 6 | 1 | 0.42 (5/12) | 2.58 | 3.60 |
| bse_low | M0 | 2.97 | n/a | -0.62 | 9 | 3 | 0 | 0 | 1.00 (12/12) | 3.60 | 3.60 |
| bse_low+se_low | chosen | 3.29 | 0.18 | 0.16 | 8 | 2 | 1 | 1 | 0.83 (10/12) | 3.60 | 4.33 |
| bse_low+se_low | disagree_frac alone | 3.84 | 0.53 | 0.38 | 9 | 2 | 0 | 1 | 0.92 (11/12) | 2.97 | 4.33 |
| bse_low+se_low | starter features (3) | 5.79 | 0.40 | -0.27 | 4 | 2 | 5 | 1 | 0.50 (6/12) | 2.62 | 4.33 |
| bse_low+se_low | M0 | 5.59 | n/a | -0.59 | 5 | 3 | 4 | 0 | 0.67 (8/12) | 6.11 | 4.33 |
| bse_low+se_low+bse_high | chosen | 2.06 | 0.40 | 0.72 | 9 | 3 | 0 | 0 | 1.00 (12/12) | 3.22 | 3.22 |
| bse_low+se_low+bse_high | disagree_frac alone | 1.96 | -0.13 | 0.31 | 9 | 2 | 0 | 1 | 0.92 (11/12) | 2.41 | 3.22 |
| bse_low+se_low+bse_high | starter features (3) | 4.29 | 0.40 | -0.52 | 6 | 3 | 3 | 0 | 0.75 (9/12) | 3.03 | 3.22 |
| bse_low+se_low+bse_high | M0 | 3.74 | n/a | -0.65 | 5 | 3 | 4 | 0 | 0.67 (8/12) | 4.44 | 3.22 |
| bse_low+bse_high | chosen | 1.57 | 0.13 | -0.48 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.53 | 1.53 |
| bse_low+bse_high | starter features (3) | 1.92 | 0.33 | -0.17 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.53 | 1.53 |
| bse_low+bse_high | M0 | 1.44 | n/a | -0.27 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.53 | 1.53 |

## (c) Spread over outer seeds [2] (chosen model; spread over outer seeds, risk models fitted on inner seed 2)

- bse_low: only seed 2 was evaluated.
- bse_low+se_low: only seed 2 was evaluated.
- bse_low+se_low+bse_high: only seed 2 was evaluated.
- bse_low+bse_high: only seed 2 was evaluated.

## (d) Held-out regions, outer seed 2, chosen model

| State | Region | Estimate | Actual error (pp) | Predicted error (pp) | Accept | Correct? |
|---|---|---|---|---|---|---|
| bse_low | AsCast_Detail_Nital | 0.7063 | 8.58 | 0.00 | yes | no |
| bse_low | AsCast_Detail_Vilella | 0.4296 | 2.85 | 0.11 | yes | yes |
| bse_low | AsCast_Overview_Nital | 0.4629 | 5.17 | 1.05 | yes | no |
| bse_low | AsCast_Overview_Vilella | 0.3534 | 2.80 | 1.96 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Nital | 0.4238 | 0.69 | 1.78 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Vilella | 0.4031 | 0.31 | 1.43 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Nital | 0.2420 | 2.37 | 3.45 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Vilella | 0.2817 | 1.63 | 2.48 | yes | yes |
| bse_low | Q980_9h_AC_Detail_Nital | 0.1835 | 9.49 | 5.13 | no | yes |
| bse_low | Q980_9h_AC_Detail_Vilella | 0.1975 | 0.43 | 2.57 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Nital | 0.1605 | 4.82 | 3.75 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Vilella | 0.1754 | 4.10 | 3.57 | yes | yes |
| bse_low+se_low | AsCast_Detail_Nital | 0.6910 | 7.05 | 1.49 | yes | no |
| bse_low+se_low | AsCast_Detail_Vilella | 0.4760 | 1.79 | 1.47 | yes | yes |
| bse_low+se_low | AsCast_Overview_Nital | 0.6073 | 19.61 | 3.84 | yes | no |
| bse_low+se_low | AsCast_Overview_Vilella | 0.3371 | 1.17 | 2.81 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Nital | 0.4240 | 0.71 | 5.11 | no | no |
| bse_low+se_low | Q980_0h_WC_Detail_Vilella | 0.4019 | 0.19 | 4.86 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Nital | 0.2259 | 0.76 | 1.38 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Vilella | 0.2792 | 1.38 | 0.00 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Detail_Nital | 0.1643 | 11.41 | 13.03 | no | yes |
| bse_low+se_low | Q980_9h_AC_Detail_Vilella | 0.1959 | 0.27 | 0.00 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Nital | 0.1638 | 4.48 | 4.31 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Vilella | 0.1853 | 3.10 | 0.00 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Nital | 0.6735 | 5.30 | 3.48 | yes | no |
| bse_low+se_low+bse_high | AsCast_Detail_Vilella | 0.4793 | 2.12 | 1.92 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Overview_Nital | 0.5376 | 12.65 | 1.91 | yes | no |
| bse_low+se_low+bse_high | AsCast_Overview_Vilella | 0.3380 | 1.26 | 2.61 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4255 | 0.86 | 0.63 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4022 | 0.22 | 0.11 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2273 | 0.90 | 1.55 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2771 | 1.16 | 0.69 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2035 | 7.50 | 2.46 | yes | no |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1959 | 0.27 | 1.57 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1673 | 4.13 | 1.58 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1934 | 2.29 | 2.00 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Nital | 0.6484 | 2.79 | 0.00 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Vilella | 0.4744 | 1.63 | 0.00 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Nital | 0.4082 | 0.30 | 1.52 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Vilella | 0.3451 | 1.97 | 1.54 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4272 | 1.03 | 1.91 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4028 | 0.28 | 1.83 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2356 | 1.73 | 2.83 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2779 | 1.24 | 2.38 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2792 | 0.08 | 2.95 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1966 | 0.34 | 1.11 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1648 | 4.38 | 1.23 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1903 | 2.60 | 1.28 | yes | yes |

## (e) Fusion modes per state (rows: single / pixel / fraction_mean)

| State | Calibration rows, all folds | Held-out rows, outer seed 2 | Held-out rows, all seeds [2] | Held-out rows with mode_rare, seed 2 |
|---|---|---|---|---|
| bse_low | 24 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 | 0 |
| bse_low+se_low | 0 / 21 / 3 | 0 / 10 / 2 | 0 / 10 / 2 | 2 |
| bse_low+se_low+bse_high | 0 / 21 / 3 | 0 / 10 / 2 | 0 / 10 / 2 | 2 |
| bse_low+bse_high | 0 / 23 / 1 | 0 / 12 / 0 | 0 / 12 / 0 | 0 |

mode_rare (heldout.csv): the held-out row's fusion mode occurs in fewer than 2 of that fold's 8 calibration rows at that state.
Calibration set of outer fold S (outer model trained on specimens A and B): the 8 cross-fitted regions, each region of A predicted by inner_B (trained on B only) and each region of B predicted by inner_A. The inner model of S and inner predictions on S's own regions are never used in fold S. Inner seed 2.
Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so calibration errors are probably larger than held-out errors and limits fitted on them are cautious.
Starter features are a comparison only and never selectable: the three ThresholdModel('fitted') features (stability, noise, contrast) of the region's bse_low image, cross-fitted as the starter's QualityGate.fit does (threshold model fitted on the fold's other training specimen for a calibration region, on both training specimens for a held-out region).
Ridge regression only (not the 'one score with a threshold' form of section 7): at most 2 standardised features, centre = mean and scale = max(population std, 1e-5) of the calibration regions, penalty 1 on each feature coefficient and 1e-6 on the intercept (the starter's QualityGate algebra); predicted error = max(0, x . coef) in pp. Accept if the predicted error is at most 5 pp.
Per fold and state, from its calibration regions only: candidates are every existing selectable feature alone and every pair; score = mean leave-one-region-out |predicted - actual| (refit, centre and scale included, on the other regions). Lowest score wins; ties (|difference| <= 1e-12) go to fewer features, then the fixed order (features numbered as listed, singles before pairs, pairs lexicographic). The winner is used only if strictly lower than the fallback: M0 (mean calibration error) at states without detector disagreement, disagree_frac alone otherwise. The chosen model is refitted on all calibration regions.
Map features (uncertain_share, thr_sens, boundary_len, sdc) use the state map: the fused map (mode pixel) or the single view's map (mode single). In mode fraction_mean (an alignment failed, no fused map) each is the mean of that feature over the state's own unshifted per-view maps.
Estimate: the preregistered fused fraction (PREREGISTRATION.md section 5) of the state's views, p > 0.5. Actual error = |estimate - reference| in pp; within tolerance means at most 5 pp. Correct = accepted and within, or rejected and outside.
Seeds other than 2: the same risk models applied to that outer seed's maps (spread over outer seeds, risk models fitted on inner seed 2).
Spearman: the within-fold value (mean over the three folds of the rank correlation of predicted and actual error among a fold's regions) is the ranking number, since each fold has its own risk model. The pooled value mixes the folds' different intercepts (between-fold level differences), so it is not a clean ranking measure. n/a when undefined (a constant prediction or actual error); the within-fold mean is n/a if any fold's value is undefined.
Coverage, MAE accepted and MAE all: regions within a specimen, then specimens (the starter's summarize()).
PREREGISTRATION.md sha256 b7463ae76e2e08d22d80a8cf04c9785eb891c8c75d1e11f0f26af3f69be740a1; evaluated 2026-12-15T02:35:17-05:00 (2026-12-15T07:35:17+00:00 UTC).
