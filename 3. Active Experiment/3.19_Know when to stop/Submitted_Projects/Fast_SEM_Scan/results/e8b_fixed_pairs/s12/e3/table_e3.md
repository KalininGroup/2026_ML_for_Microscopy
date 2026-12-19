# E3: reliability check (predicted error of the fused estimate), leave one specimen out

E8, post hoc extension, see logs/e8_choices_before_run.md. Seed 912 below (outer and inner) is the ensemble of training seeds [1, 2] (mean of their cached maps); tta_spread is the mean over the members of the per-member value. Seed features (seed_frac_spread, seed_pair_dice): on, last in the fixed order. E8b: selection switched off; the chosen model is the ridge on seed_frac_spread at every fold and state, so its leave-one-out score is not a selection minimum, and N, the best candidate and the fallback are for information only.

## (a) Model chosen per fold and state

Leave-one-region-out mean |predicted - actual error| (pp) over the fold's calibration regions. The chosen model's number is its selection score: the minimum over the N selectable models of that fold and state, so it is optimistic as an estimate of the chosen model's own error.

| Fold (held-out specimen) | State | Chosen | Fallback used | Selection score (pp; minimum over N candidates, optimistic) | N | LOO M0 | LOO disagree_frac | LOO starter |
|---|---|---|---|---|---|---|---|---|
| outer_AsCast (AsCast) | bse_low | seed_frac_spread | no | 2.223 | 29 | 1.939 | n/a | 2.439 |
| outer_AsCast (AsCast) | bse_low+se_low | seed_frac_spread | no | 1.314 | 45 | 1.309 | 1.012 | 1.245 |
| outer_AsCast (AsCast) | bse_low+se_low+bse_high | seed_frac_spread | no | 1.596 | 45 | 1.334 | 0.777 | 1.517 |
| outer_AsCast (AsCast) | bse_low+bse_high | seed_frac_spread | no | 1.833 | 29 | 1.668 | n/a | 2.060 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low | seed_frac_spread | no | 2.419 | 29 | 4.163 | n/a | 4.530 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low | seed_frac_spread | no | 9.337 | 45 | 6.789 | 10.032 | 5.522 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low+bse_high | seed_frac_spread | no | 6.144 | 45 | 4.417 | 5.388 | 4.402 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+bse_high | seed_frac_spread | no | 1.747 | 29 | 1.714 | n/a | 1.166 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low | seed_frac_spread | no | 2.732 | 29 | 2.686 | n/a | 3.190 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low | seed_frac_spread | no | 3.904 | 45 | 3.576 | 4.173 | 2.728 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low+bse_high | seed_frac_spread | no | 2.530 | 45 | 2.080 | 2.519 | 1.885 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+bse_high | seed_frac_spread | no | 1.955 | 29 | 1.740 | n/a | 2.848 |

## (b) Held-out performance, outer seed 912, 12 regions per state

| State | Model | Mean abs(pred - actual) (pp) | Spearman within-fold mean (ranking) | Spearman pooled (mixes folds) | Accepted, within | Accepted, outside (wrong accept) | Rejected, within | Rejected, outside | Coverage | MAE accepted (pp) | MAE all (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bse_low | chosen | 2.60 | 0.06 | 0.04 | 10 | 2 | 0 | 0 | 1.00 (12/12) | 3.48 | 3.48 |
| bse_low | starter features (3) | 3.96 | 0.20 | -0.29 | 4 | 1 | 6 | 1 | 0.42 (5/12) | 2.42 | 3.48 |
| bse_low | M0 | 3.03 | n/a | -0.59 | 10 | 2 | 0 | 0 | 1.00 (12/12) | 3.48 | 3.48 |
| bse_low+se_low | chosen | 4.82 | -0.26 | -0.55 | 4 | 3 | 5 | 0 | 0.58 (7/12) | 5.72 | 3.72 |
| bse_low+se_low | disagree_frac alone | 3.89 | -0.13 | -0.17 | 5 | 2 | 4 | 1 | 0.58 (7/12) | 3.20 | 3.72 |
| bse_low+se_low | starter features (3) | 4.86 | 0.53 | 0.04 | 5 | 2 | 4 | 1 | 0.58 (7/12) | 3.03 | 3.72 |
| bse_low+se_low | M0 | 4.28 | n/a | -0.47 | 5 | 3 | 4 | 0 | 0.67 (8/12) | 5.20 | 3.72 |
| bse_low+se_low+bse_high | chosen | 3.02 | -0.33 | -0.58 | 11 | 1 | 0 | 0 | 1.00 (12/12) | 2.40 | 2.40 |
| bse_low+se_low+bse_high | disagree_frac alone | 1.78 | 0.40 | 0.10 | 11 | 0 | 0 | 1 | 0.92 (11/12) | 1.57 | 2.40 |
| bse_low+se_low+bse_high | starter features (3) | 3.92 | -0.27 | -0.55 | 8 | 1 | 3 | 0 | 0.75 (9/12) | 2.22 | 2.40 |
| bse_low+se_low+bse_high | M0 | 2.96 | n/a | -0.53 | 11 | 1 | 0 | 0 | 1.00 (12/12) | 2.40 | 2.40 |
| bse_low+bse_high | chosen | 1.44 | 0.13 | -0.06 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.46 | 1.46 |
| bse_low+bse_high | starter features (3) | 2.07 | -0.33 | -0.28 | 11 | 0 | 1 | 0 | 0.92 (11/12) | 1.55 | 1.46 |
| bse_low+bse_high | M0 | 1.27 | n/a | -0.15 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.46 | 1.46 |

## (c) Spread over outer seeds [912] (chosen model; spread over outer seeds, risk models fitted on inner seed 912)

- bse_low: only seed 912 was evaluated.
- bse_low+se_low: only seed 912 was evaluated.
- bse_low+se_low+bse_high: only seed 912 was evaluated.
- bse_low+bse_high: only seed 912 was evaluated.

## (d) Held-out regions, outer seed 912, chosen model

| State | Region | Estimate | Actual error (pp) | Predicted error (pp) | Accept | Correct? |
|---|---|---|---|---|---|---|
| bse_low | AsCast_Detail_Nital | 0.6882 | 6.77 | 0.00 | yes | no |
| bse_low | AsCast_Detail_Vilella | 0.4142 | 4.40 | 0.71 | yes | yes |
| bse_low | AsCast_Overview_Nital | 0.4517 | 4.05 | 0.00 | yes | yes |
| bse_low | AsCast_Overview_Vilella | 0.3518 | 2.63 | 2.03 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Nital | 0.4273 | 1.04 | 2.47 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Vilella | 0.4037 | 0.37 | 1.71 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Nital | 0.2388 | 2.05 | 2.31 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Vilella | 0.2814 | 1.59 | 1.65 | yes | yes |
| bse_low | Q980_9h_AC_Detail_Nital | 0.1839 | 9.45 | 2.58 | yes | no |
| bse_low | Q980_9h_AC_Detail_Vilella | 0.1975 | 0.43 | 2.26 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Nital | 0.1608 | 4.78 | 2.31 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Vilella | 0.1742 | 4.21 | 2.36 | yes | yes |
| bse_low+se_low | AsCast_Detail_Nital | 0.6899 | 6.94 | 0.00 | yes | no |
| bse_low+se_low | AsCast_Detail_Vilella | 0.4671 | 0.89 | 0.45 | yes | yes |
| bse_low+se_low | AsCast_Overview_Nital | 0.6012 | 19.00 | 0.00 | yes | no |
| bse_low+se_low | AsCast_Overview_Vilella | 0.3376 | 1.22 | 0.00 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Nital | 0.4262 | 0.93 | 5.90 | no | no |
| bse_low+se_low | Q980_0h_WC_Detail_Vilella | 0.4030 | 0.30 | 5.89 | no | no |
| bse_low+se_low | Q980_0h_WC_Overview_Nital | 0.2249 | 0.65 | 5.90 | no | no |
| bse_low+se_low | Q980_0h_WC_Overview_Vilella | 0.2778 | 1.24 | 5.91 | no | no |
| bse_low+se_low | Q980_9h_AC_Detail_Nital | 0.2213 | 5.71 | 2.65 | yes | no |
| bse_low+se_low | Q980_9h_AC_Detail_Vilella | 0.1959 | 0.27 | 5.03 | no | no |
| bse_low+se_low | Q980_9h_AC_Overview_Nital | 0.1660 | 4.26 | 3.97 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Vilella | 0.1836 | 3.27 | 4.91 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Nital | 0.6633 | 4.28 | 1.26 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Vilella | 0.4694 | 1.13 | 1.24 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Overview_Nital | 0.5317 | 12.05 | 1.24 | yes | no |
| bse_low+se_low+bse_high | AsCast_Overview_Vilella | 0.3347 | 0.93 | 1.24 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4263 | 0.94 | 4.79 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4025 | 0.25 | 4.80 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2267 | 0.84 | 4.79 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2764 | 1.10 | 4.79 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2728 | 0.56 | 2.32 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1958 | 0.26 | 1.78 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1682 | 4.05 | 2.03 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1922 | 2.41 | 1.81 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Nital | 0.6486 | 2.81 | 4.16 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Vilella | 0.4606 | 0.25 | 3.50 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Nital | 0.3997 | 1.15 | 3.43 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Vilella | 0.3423 | 1.69 | 1.75 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4282 | 1.13 | 1.98 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4025 | 0.25 | 1.93 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2343 | 1.59 | 1.99 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2778 | 1.24 | 1.91 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2791 | 0.06 | 1.01 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1965 | 0.33 | 0.74 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1647 | 4.39 | 0.84 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1902 | 2.61 | 0.81 | yes | yes |

## (e) Fusion modes per state (rows: single / pixel / fraction_mean)

| State | Calibration rows, all folds | Held-out rows, outer seed 912 | Held-out rows, all seeds [912] | Held-out rows with mode_rare, seed 912 |
|---|---|---|---|---|
| bse_low | 24 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 | 0 |
| bse_low+se_low | 0 / 22 / 2 | 0 / 11 / 1 | 0 / 11 / 1 | 1 |
| bse_low+se_low+bse_high | 0 / 22 / 2 | 0 / 11 / 1 | 0 / 11 / 1 | 1 |
| bse_low+bse_high | 0 / 24 / 0 | 0 / 12 / 0 | 0 / 12 / 0 | 0 |

mode_rare (heldout.csv): the held-out row's fusion mode occurs in fewer than 2 of that fold's 8 calibration rows at that state.
Calibration set of outer fold S (outer model trained on specimens A and B): the 8 cross-fitted regions, each region of A predicted by inner_B (trained on B only) and each region of B predicted by inner_A. The inner model of S and inner predictions on S's own regions are never used in fold S. Inner seed 912.
Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so calibration errors are probably larger than held-out errors and limits fitted on them are cautious.
Starter features are a comparison only and never selectable: the three ThresholdModel('fitted') features (stability, noise, contrast) of the region's bse_low image, cross-fitted as the starter's QualityGate.fit does (threshold model fitted on the fold's other training specimen for a calibration region, on both training specimens for a held-out region).
Ridge regression only (not the 'one score with a threshold' form of section 7): at most 2 standardised features, centre = mean and scale = max(population std, 1e-5) of the calibration regions, penalty 1 on each feature coefficient and 1e-6 on the intercept (the starter's QualityGate algebra); predicted error = max(0, x . coef) in pp. Accept if the predicted error is at most 5 pp.
Per fold and state, from its calibration regions only: candidates are every existing selectable feature alone and every pair; score = mean leave-one-region-out |predicted - actual| (refit, centre and scale included, on the other regions). Lowest score wins; ties (|difference| <= 1e-12) go to fewer features, then the fixed order (features numbered as listed, singles before pairs, pairs lexicographic). The winner is used only if strictly lower than the fallback: M0 (mean calibration error) at states without detector disagreement, disagree_frac alone otherwise. The chosen model is refitted on all calibration regions.
Map features (uncertain_share, thr_sens, boundary_len, sdc) use the state map: the fused map (mode pixel) or the single view's map (mode single). In mode fraction_mean (an alignment failed, no fused map) each is the mean of that feature over the state's own unshifted per-view maps.
Estimate: the preregistered fused fraction (PREREGISTRATION.md section 5) of the state's views, p > 0.5. Actual error = |estimate - reference| in pp; within tolerance means at most 5 pp. Correct = accepted and within, or rejected and outside.
Seeds other than 912: the same risk models applied to that outer seed's maps (spread over outer seeds, risk models fitted on inner seed 912).
Spearman: the within-fold value (mean over the three folds of the rank correlation of predicted and actual error among a fold's regions) is the ranking number, since each fold has its own risk model. The pooled value mixes the folds' different intercepts (between-fold level differences), so it is not a clean ranking measure. n/a when undefined (a constant prediction or actual error); the within-fold mean is n/a if any fold's value is undefined.
Coverage, MAE accepted and MAE all: regions within a specimen, then specimens (the starter's summarize()).
PREREGISTRATION.md sha256 b7463ae76e2e08d22d80a8cf04c9785eb891c8c75d1e11f0f26af3f69be740a1; evaluated 2026-12-15T02:50:40-05:00 (2026-12-15T07:50:40+00:00 UTC).
