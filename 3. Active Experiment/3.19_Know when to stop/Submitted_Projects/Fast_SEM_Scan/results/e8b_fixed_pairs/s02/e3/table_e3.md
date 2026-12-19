# E3: reliability check (predicted error of the fused estimate), leave one specimen out

E8, post hoc extension, see logs/e8_choices_before_run.md. Seed 902 below (outer and inner) is the ensemble of training seeds [0, 2] (mean of their cached maps); tta_spread is the mean over the members of the per-member value. Seed features (seed_frac_spread, seed_pair_dice): on, last in the fixed order. E8b: selection switched off; the chosen model is the ridge on seed_frac_spread at every fold and state, so its leave-one-out score is not a selection minimum, and N, the best candidate and the fallback are for information only.

## (a) Model chosen per fold and state

Leave-one-region-out mean |predicted - actual error| (pp) over the fold's calibration regions. The chosen model's number is its selection score: the minimum over the N selectable models of that fold and state, so it is optimistic as an estimate of the chosen model's own error.

| Fold (held-out specimen) | State | Chosen | Fallback used | Selection score (pp; minimum over N candidates, optimistic) | N | LOO M0 | LOO disagree_frac | LOO starter |
|---|---|---|---|---|---|---|---|---|
| outer_AsCast (AsCast) | bse_low | seed_frac_spread | no | 2.565 | 29 | 1.873 | n/a | 2.223 |
| outer_AsCast (AsCast) | bse_low+se_low | seed_frac_spread | no | 1.281 | 45 | 1.352 | 1.103 | 1.304 |
| outer_AsCast (AsCast) | bse_low+se_low+bse_high | seed_frac_spread | no | 0.963 | 45 | 1.370 | 0.764 | 1.510 |
| outer_AsCast (AsCast) | bse_low+bse_high | seed_frac_spread | no | 1.575 | 29 | 1.695 | n/a | 2.077 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low | seed_frac_spread | no | 4.783 | 29 | 7.580 | n/a | 7.537 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low | seed_frac_spread | no | 7.013 | 45 | 8.299 | 8.499 | 7.643 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low+bse_high | seed_frac_spread | no | 4.604 | 45 | 5.507 | 7.546 | 5.722 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+bse_high | seed_frac_spread | no | 2.984 | 29 | 3.228 | n/a | 4.457 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low | seed_frac_spread | no | 2.974 | 29 | 3.319 | n/a | 3.630 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low | seed_frac_spread | no | 4.894 | 45 | 5.235 | 6.090 | 4.826 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low+bse_high | seed_frac_spread | no | 3.421 | 45 | 2.458 | 2.757 | 2.172 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+bse_high | seed_frac_spread | no | 2.527 | 29 | 2.108 | n/a | 1.631 |

## (b) Held-out performance, outer seed 902, 12 regions per state

| State | Model | Mean abs(pred - actual) (pp) | Spearman within-fold mean (ranking) | Spearman pooled (mixes folds) | Accepted, within | Accepted, outside (wrong accept) | Rejected, within | Rejected, outside | Coverage | MAE accepted (pp) | MAE all (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bse_low | chosen | 1.85 | 0.53 | 0.36 | 9 | 0 | 1 | 2 | 0.75 (9/12) | 2.59 | 2.87 |
| bse_low | starter features (3) | 4.66 | 0.33 | -0.15 | 4 | 1 | 6 | 1 | 0.42 (5/12) | 2.05 | 2.87 |
| bse_low | M0 | 3.13 | n/a | -0.56 | 6 | 2 | 4 | 0 | 0.67 (8/12) | 3.71 | 2.87 |
| bse_low+se_low | chosen | 3.25 | 0.53 | 0.73 | 8 | 0 | 2 | 2 | 0.67 (8/12) | 1.37 | 2.39 |
| bse_low+se_low | disagree_frac alone | 5.03 | -0.20 | -0.48 | 2 | 1 | 8 | 1 | 0.25 (3/12) | 2.39 | 2.39 |
| bse_low+se_low | starter features (3) | 5.58 | 0.33 | 0.05 | 4 | 2 | 6 | 0 | 0.50 (6/12) | 1.41 | 2.39 |
| bse_low+se_low | M0 | 4.37 | n/a | -0.56 | 2 | 2 | 8 | 0 | 0.33 (4/12) | 3.83 | 2.39 |
| bse_low+se_low+bse_high | chosen | 4.09 | 0.27 | 0.58 | 8 | 0 | 4 | 0 | 0.67 (8/12) | 1.20 | 1.40 |
| bse_low+se_low+bse_high | disagree_frac alone | 3.10 | -0.13 | -0.34 | 11 | 0 | 1 | 0 | 0.92 (11/12) | 1.44 | 1.40 |
| bse_low+se_low+bse_high | starter features (3) | 3.53 | -0.07 | -0.44 | 7 | 0 | 5 | 0 | 0.58 (7/12) | 1.67 | 1.40 |
| bse_low+se_low+bse_high | M0 | 2.47 | n/a | -0.56 | 8 | 0 | 4 | 0 | 0.67 (8/12) | 1.73 | 1.40 |
| bse_low+bse_high | chosen | 2.84 | 0.07 | -0.01 | 9 | 0 | 3 | 0 | 0.75 (9/12) | 1.56 | 1.35 |
| bse_low+bse_high | starter features (3) | 2.05 | 0.47 | -0.06 | 11 | 0 | 1 | 0 | 0.92 (11/12) | 1.28 | 1.35 |
| bse_low+bse_high | M0 | 1.70 | n/a | -0.18 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.35 | 1.35 |

## (c) Spread over outer seeds [902] (chosen model; spread over outer seeds, risk models fitted on inner seed 902)

- bse_low: only seed 902 was evaluated.
- bse_low+se_low: only seed 902 was evaluated.
- bse_low+se_low+bse_high: only seed 902 was evaluated.
- bse_low+bse_high: only seed 902 was evaluated.

## (d) Held-out regions, outer seed 902, chosen model

| State | Region | Estimate | Actual error (pp) | Predicted error (pp) | Accept | Correct? |
|---|---|---|---|---|---|---|
| bse_low | AsCast_Detail_Nital | 0.6855 | 6.50 | 6.47 | no | yes |
| bse_low | AsCast_Detail_Vilella | 0.4139 | 4.42 | 3.57 | yes | yes |
| bse_low | AsCast_Overview_Nital | 0.4286 | 1.75 | 9.30 | no | no |
| bse_low | AsCast_Overview_Vilella | 0.3530 | 2.76 | 1.67 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Nital | 0.4262 | 0.93 | 2.29 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Vilella | 0.4025 | 0.25 | 2.14 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Nital | 0.2390 | 2.07 | 2.77 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Vilella | 0.2804 | 1.49 | 2.31 | yes | yes |
| bse_low | Q980_9h_AC_Detail_Nital | 0.2253 | 5.32 | 7.32 | no | yes |
| bse_low | Q980_9h_AC_Detail_Vilella | 0.1974 | 0.42 | 1.59 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Nital | 0.1617 | 4.69 | 1.80 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Vilella | 0.1777 | 3.86 | 2.03 | yes | yes |
| bse_low+se_low | AsCast_Detail_Nital | 0.6740 | 5.35 | 7.18 | no | yes |
| bse_low+se_low | AsCast_Detail_Vilella | 0.4677 | 0.96 | 3.01 | yes | yes |
| bse_low+se_low | AsCast_Overview_Nital | 0.4929 | 8.18 | 20.66 | no | yes |
| bse_low+se_low | AsCast_Overview_Vilella | 0.3339 | 0.85 | 7.89 | no | no |
| bse_low+se_low | Q980_0h_WC_Detail_Nital | 0.4239 | 0.70 | 2.11 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Vilella | 0.4015 | 0.15 | 1.33 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Nital | 0.2243 | 0.60 | 2.00 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Vilella | 0.2783 | 1.29 | 1.55 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Detail_Nital | 0.2467 | 3.18 | 11.21 | no | no |
| bse_low+se_low | Q980_9h_AC_Detail_Vilella | 0.1958 | 0.26 | 1.67 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Nital | 0.1674 | 4.13 | 3.18 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Vilella | 0.1858 | 3.05 | 2.07 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Nital | 0.6542 | 3.37 | 8.27 | no | no |
| bse_low+se_low+bse_high | AsCast_Detail_Vilella | 0.4709 | 1.28 | 5.69 | no | no |
| bse_low+se_low+bse_high | AsCast_Overview_Nital | 0.3971 | 1.41 | 23.80 | no | no |
| bse_low+se_low+bse_high | AsCast_Overview_Vilella | 0.3363 | 1.09 | 9.08 | no | no |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4256 | 0.87 | 1.47 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4016 | 0.16 | 1.00 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2267 | 0.83 | 1.41 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2763 | 1.08 | 1.14 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2754 | 0.30 | 3.87 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1958 | 0.26 | 2.52 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1699 | 3.87 | 2.76 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1940 | 2.23 | 2.60 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Nital | 0.6382 | 1.77 | 8.09 | no | no |
| bse_low+bse_high | AsCast_Detail_Vilella | 0.4530 | 0.52 | 7.45 | no | no |
| bse_low+bse_high | AsCast_Overview_Nital | 0.4028 | 0.84 | 11.87 | no | no |
| bse_low+bse_high | AsCast_Overview_Vilella | 0.3443 | 1.89 | 1.17 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4279 | 1.10 | 1.63 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4019 | 0.19 | 1.61 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2345 | 1.62 | 1.83 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2768 | 1.14 | 1.67 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2805 | 0.21 | 2.70 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1965 | 0.33 | 2.29 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1666 | 4.20 | 2.33 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1923 | 2.40 | 2.34 | yes | yes |

## (e) Fusion modes per state (rows: single / pixel / fraction_mean)

| State | Calibration rows, all folds | Held-out rows, outer seed 902 | Held-out rows, all seeds [902] | Held-out rows with mode_rare, seed 902 |
|---|---|---|---|---|
| bse_low | 24 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 | 0 |
| bse_low+se_low | 0 / 23 / 1 | 0 / 12 / 0 | 0 / 12 / 0 | 0 |
| bse_low+se_low+bse_high | 0 / 22 / 2 | 0 / 12 / 0 | 0 / 12 / 0 | 0 |
| bse_low+bse_high | 0 / 23 / 1 | 0 / 12 / 0 | 0 / 12 / 0 | 0 |

mode_rare (heldout.csv): the held-out row's fusion mode occurs in fewer than 2 of that fold's 8 calibration rows at that state.
Calibration set of outer fold S (outer model trained on specimens A and B): the 8 cross-fitted regions, each region of A predicted by inner_B (trained on B only) and each region of B predicted by inner_A. The inner model of S and inner predictions on S's own regions are never used in fold S. Inner seed 902.
Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so calibration errors are probably larger than held-out errors and limits fitted on them are cautious.
Starter features are a comparison only and never selectable: the three ThresholdModel('fitted') features (stability, noise, contrast) of the region's bse_low image, cross-fitted as the starter's QualityGate.fit does (threshold model fitted on the fold's other training specimen for a calibration region, on both training specimens for a held-out region).
Ridge regression only (not the 'one score with a threshold' form of section 7): at most 2 standardised features, centre = mean and scale = max(population std, 1e-5) of the calibration regions, penalty 1 on each feature coefficient and 1e-6 on the intercept (the starter's QualityGate algebra); predicted error = max(0, x . coef) in pp. Accept if the predicted error is at most 5 pp.
Per fold and state, from its calibration regions only: candidates are every existing selectable feature alone and every pair; score = mean leave-one-region-out |predicted - actual| (refit, centre and scale included, on the other regions). Lowest score wins; ties (|difference| <= 1e-12) go to fewer features, then the fixed order (features numbered as listed, singles before pairs, pairs lexicographic). The winner is used only if strictly lower than the fallback: M0 (mean calibration error) at states without detector disagreement, disagree_frac alone otherwise. The chosen model is refitted on all calibration regions.
Map features (uncertain_share, thr_sens, boundary_len, sdc) use the state map: the fused map (mode pixel) or the single view's map (mode single). In mode fraction_mean (an alignment failed, no fused map) each is the mean of that feature over the state's own unshifted per-view maps.
Estimate: the preregistered fused fraction (PREREGISTRATION.md section 5) of the state's views, p > 0.5. Actual error = |estimate - reference| in pp; within tolerance means at most 5 pp. Correct = accepted and within, or rejected and outside.
Seeds other than 902: the same risk models applied to that outer seed's maps (spread over outer seeds, risk models fitted on inner seed 902).
Spearman: the within-fold value (mean over the three folds of the rank correlation of predicted and actual error among a fold's regions) is the ranking number, since each fold has its own risk model. The pooled value mixes the folds' different intercepts (between-fold level differences), so it is not a clean ranking measure. n/a when undefined (a constant prediction or actual error); the within-fold mean is n/a if any fold's value is undefined.
Coverage, MAE accepted and MAE all: regions within a specimen, then specimens (the starter's summarize()).
PREREGISTRATION.md sha256 b7463ae76e2e08d22d80a8cf04c9785eb891c8c75d1e11f0f26af3f69be740a1; evaluated 2026-12-15T02:49:05-05:00 (2026-12-15T07:49:05+00:00 UTC).
