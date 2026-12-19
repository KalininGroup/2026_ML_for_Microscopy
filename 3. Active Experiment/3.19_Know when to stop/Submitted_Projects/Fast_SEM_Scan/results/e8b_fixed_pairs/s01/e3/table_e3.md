# E3: reliability check (predicted error of the fused estimate), leave one specimen out

E8, post hoc extension, see logs/e8_choices_before_run.md. Seed 901 below (outer and inner) is the ensemble of training seeds [0, 1] (mean of their cached maps); tta_spread is the mean over the members of the per-member value. Seed features (seed_frac_spread, seed_pair_dice): on, last in the fixed order. E8b: selection switched off; the chosen model is the ridge on seed_frac_spread at every fold and state, so its leave-one-out score is not a selection minimum, and N, the best candidate and the fallback are for information only.

## (a) Model chosen per fold and state

Leave-one-region-out mean |predicted - actual error| (pp) over the fold's calibration regions. The chosen model's number is its selection score: the minimum over the N selectable models of that fold and state, so it is optimistic as an estimate of the chosen model's own error.

| Fold (held-out specimen) | State | Chosen | Fallback used | Selection score (pp; minimum over N candidates, optimistic) | N | LOO M0 | LOO disagree_frac | LOO starter |
|---|---|---|---|---|---|---|---|---|
| outer_AsCast (AsCast) | bse_low | seed_frac_spread | no | 2.410 | 29 | 1.994 | n/a | 2.401 |
| outer_AsCast (AsCast) | bse_low+se_low | seed_frac_spread | no | 1.537 | 45 | 1.385 | 1.037 | 1.265 |
| outer_AsCast (AsCast) | bse_low+se_low+bse_high | seed_frac_spread | no | 1.653 | 45 | 1.482 | 0.787 | 1.617 |
| outer_AsCast (AsCast) | bse_low+bse_high | seed_frac_spread | no | 1.864 | 29 | 1.778 | n/a | 2.202 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low | seed_frac_spread | no | 3.703 | 29 | 7.709 | n/a | 7.643 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low | seed_frac_spread | no | 3.644 | 45 | 8.692 | 8.359 | 6.716 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low+bse_high | seed_frac_spread | no | 5.178 | 45 | 5.614 | 6.812 | 5.441 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+bse_high | seed_frac_spread | no | 2.429 | 29 | 2.169 | n/a | 1.728 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low | seed_frac_spread | no | 2.873 | 29 | 4.027 | n/a | 4.862 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low | seed_frac_spread | no | 4.715 | 45 | 4.033 | 4.668 | 3.906 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low+bse_high | seed_frac_spread | no | 3.489 | 45 | 2.957 | 3.431 | 2.825 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+bse_high | seed_frac_spread | no | 2.002 | 29 | 1.739 | n/a | 2.825 |

## (b) Held-out performance, outer seed 901, 12 regions per state

| State | Model | Mean abs(pred - actual) (pp) | Spearman within-fold mean (ranking) | Spearman pooled (mixes folds) | Accepted, within | Accepted, outside (wrong accept) | Rejected, within | Rejected, outside | Coverage | MAE accepted (pp) | MAE all (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bse_low | chosen | 2.27 | 0.00 | 0.01 | 10 | 1 | 1 | 0 | 0.92 (11/12) | 2.52 | 2.63 |
| bse_low | starter features (3) | 5.40 | 0.13 | -0.23 | 4 | 1 | 7 | 0 | 0.42 (5/12) | 1.85 | 2.63 |
| bse_low | M0 | 3.31 | n/a | -0.41 | 7 | 1 | 4 | 0 | 0.67 (8/12) | 3.36 | 2.63 |
| bse_low+se_low | chosen | 1.71 | n/a | 0.43 | 10 | 2 | 0 | 0 | 1.00 (12/12) | 2.12 | 2.12 |
| bse_low+se_low | disagree_frac alone | 5.01 | -0.33 | -0.35 | 2 | 1 | 8 | 1 | 0.25 (3/12) | 2.29 | 2.12 |
| bse_low+se_low | starter features (3) | 5.67 | 0.33 | 0.08 | 4 | 2 | 6 | 0 | 0.50 (6/12) | 1.35 | 2.12 |
| bse_low+se_low | M0 | 4.03 | n/a | -0.41 | 6 | 2 | 4 | 0 | 0.67 (8/12) | 2.83 | 2.12 |
| bse_low+se_low+bse_high | chosen | 1.33 | 0.20 | -0.03 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.25 | 1.25 |
| bse_low+se_low+bse_high | disagree_frac alone | 2.46 | 0.07 | 0.01 | 11 | 0 | 1 | 0 | 0.92 (11/12) | 1.16 | 1.25 |
| bse_low+se_low+bse_high | starter features (3) | 3.61 | -0.00 | -0.06 | 7 | 0 | 5 | 0 | 0.58 (7/12) | 1.54 | 1.25 |
| bse_low+se_low+bse_high | M0 | 2.53 | n/a | -0.21 | 8 | 0 | 4 | 0 | 0.67 (8/12) | 1.51 | 1.25 |
| bse_low+bse_high | chosen | 1.36 | -0.06 | -0.26 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.54 | 1.54 |
| bse_low+bse_high | starter features (3) | 2.54 | -0.80 | -0.63 | 9 | 0 | 3 | 0 | 0.75 (9/12) | 1.71 | 1.54 |
| bse_low+bse_high | M0 | 1.35 | n/a | -0.35 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.54 | 1.54 |

## (c) Spread over outer seeds [901] (chosen model; spread over outer seeds, risk models fitted on inner seed 901)

- bse_low: only seed 901 was evaluated.
- bse_low+se_low: only seed 901 was evaluated.
- bse_low+se_low+bse_high: only seed 901 was evaluated.
- bse_low+bse_high: only seed 901 was evaluated.

## (d) Held-out regions, outer seed 901, chosen model

| State | Region | Estimate | Actual error (pp) | Predicted error (pp) | Accept | Correct? |
|---|---|---|---|---|---|---|
| bse_low | AsCast_Detail_Nital | 0.6822 | 6.17 | 1.53 | yes | no |
| bse_low | AsCast_Detail_Vilella | 0.4117 | 4.64 | 2.25 | yes | yes |
| bse_low | AsCast_Overview_Nital | 0.4097 | 0.15 | 0.50 | yes | yes |
| bse_low | AsCast_Overview_Vilella | 0.3513 | 2.59 | 2.16 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Nital | 0.4286 | 1.17 | 3.64 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Vilella | 0.4031 | 0.31 | 3.32 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Nital | 0.2358 | 1.75 | 3.09 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Vilella | 0.2800 | 1.46 | 3.25 | yes | yes |
| bse_low | Q980_9h_AC_Detail_Nital | 0.2349 | 4.35 | 9.32 | no | no |
| bse_low | Q980_9h_AC_Detail_Vilella | 0.1974 | 0.42 | 1.08 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Nital | 0.1624 | 4.62 | 1.25 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Vilella | 0.1767 | 3.97 | 2.14 | yes | yes |
| bse_low+se_low | AsCast_Detail_Nital | 0.6773 | 5.68 | 1.38 | yes | no |
| bse_low+se_low | AsCast_Detail_Vilella | 0.4527 | 0.54 | 1.28 | yes | yes |
| bse_low+se_low | AsCast_Overview_Nital | 0.4841 | 7.29 | 1.61 | yes | no |
| bse_low+se_low | AsCast_Overview_Vilella | 0.3318 | 0.63 | 1.49 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Nital | 0.4261 | 0.92 | 0.00 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Vilella | 0.4027 | 0.26 | 0.00 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Nital | 0.2231 | 0.48 | 0.00 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Vilella | 0.2769 | 1.15 | 0.00 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Detail_Nital | 0.2667 | 1.17 | 4.11 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Detail_Vilella | 0.1958 | 0.26 | 3.08 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Nital | 0.1698 | 3.88 | 3.50 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Vilella | 0.1842 | 3.21 | 3.19 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Nital | 0.6440 | 2.36 | 0.69 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Vilella | 0.4606 | 0.25 | 1.39 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Overview_Nital | 0.3897 | 2.15 | 0.00 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Overview_Vilella | 0.3326 | 0.72 | 0.25 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4263 | 0.94 | 1.50 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4018 | 0.18 | 1.15 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2259 | 0.76 | 1.04 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2755 | 1.00 | 1.56 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2766 | 0.18 | 3.33 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1957 | 0.25 | 3.73 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1705 | 3.82 | 3.54 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1928 | 2.35 | 3.67 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Nital | 0.6312 | 1.07 | 0.00 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Vilella | 0.4261 | 3.20 | 2.05 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Nital | 0.3947 | 1.65 | 0.00 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Vilella | 0.3411 | 1.57 | 1.68 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4281 | 1.12 | 2.42 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4017 | 0.16 | 2.39 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2332 | 1.48 | 2.38 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2768 | 1.13 | 2.40 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2800 | 0.16 | 2.33 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1963 | 0.31 | 1.74 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1664 | 4.23 | 1.81 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1919 | 2.44 | 1.85 | yes | yes |

## (e) Fusion modes per state (rows: single / pixel / fraction_mean)

| State | Calibration rows, all folds | Held-out rows, outer seed 901 | Held-out rows, all seeds [901] | Held-out rows with mode_rare, seed 901 |
|---|---|---|---|---|
| bse_low | 24 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 | 0 |
| bse_low+se_low | 0 / 22 / 2 | 0 / 12 / 0 | 0 / 12 / 0 | 0 |
| bse_low+se_low+bse_high | 0 / 22 / 2 | 0 / 12 / 0 | 0 / 12 / 0 | 0 |
| bse_low+bse_high | 0 / 24 / 0 | 0 / 12 / 0 | 0 / 12 / 0 | 0 |

mode_rare (heldout.csv): the held-out row's fusion mode occurs in fewer than 2 of that fold's 8 calibration rows at that state.
Calibration set of outer fold S (outer model trained on specimens A and B): the 8 cross-fitted regions, each region of A predicted by inner_B (trained on B only) and each region of B predicted by inner_A. The inner model of S and inner predictions on S's own regions are never used in fold S. Inner seed 901.
Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so calibration errors are probably larger than held-out errors and limits fitted on them are cautious.
Starter features are a comparison only and never selectable: the three ThresholdModel('fitted') features (stability, noise, contrast) of the region's bse_low image, cross-fitted as the starter's QualityGate.fit does (threshold model fitted on the fold's other training specimen for a calibration region, on both training specimens for a held-out region).
Ridge regression only (not the 'one score with a threshold' form of section 7): at most 2 standardised features, centre = mean and scale = max(population std, 1e-5) of the calibration regions, penalty 1 on each feature coefficient and 1e-6 on the intercept (the starter's QualityGate algebra); predicted error = max(0, x . coef) in pp. Accept if the predicted error is at most 5 pp.
Per fold and state, from its calibration regions only: candidates are every existing selectable feature alone and every pair; score = mean leave-one-region-out |predicted - actual| (refit, centre and scale included, on the other regions). Lowest score wins; ties (|difference| <= 1e-12) go to fewer features, then the fixed order (features numbered as listed, singles before pairs, pairs lexicographic). The winner is used only if strictly lower than the fallback: M0 (mean calibration error) at states without detector disagreement, disagree_frac alone otherwise. The chosen model is refitted on all calibration regions.
Map features (uncertain_share, thr_sens, boundary_len, sdc) use the state map: the fused map (mode pixel) or the single view's map (mode single). In mode fraction_mean (an alignment failed, no fused map) each is the mean of that feature over the state's own unshifted per-view maps.
Estimate: the preregistered fused fraction (PREREGISTRATION.md section 5) of the state's views, p > 0.5. Actual error = |estimate - reference| in pp; within tolerance means at most 5 pp. Correct = accepted and within, or rejected and outside.
Seeds other than 901: the same risk models applied to that outer seed's maps (spread over outer seeds, risk models fitted on inner seed 901).
Spearman: the within-fold value (mean over the three folds of the rank correlation of predicted and actual error among a fold's regions) is the ranking number, since each fold has its own risk model. The pooled value mixes the folds' different intercepts (between-fold level differences), so it is not a clean ranking measure. n/a when undefined (a constant prediction or actual error); the within-fold mean is n/a if any fold's value is undefined.
Coverage, MAE accepted and MAE all: regions within a specimen, then specimens (the starter's summarize()).
PREREGISTRATION.md sha256 b7463ae76e2e08d22d80a8cf04c9785eb891c8c75d1e11f0f26af3f69be740a1; evaluated 2026-12-15T02:47:18-05:00 (2026-12-15T07:47:18+00:00 UTC).
