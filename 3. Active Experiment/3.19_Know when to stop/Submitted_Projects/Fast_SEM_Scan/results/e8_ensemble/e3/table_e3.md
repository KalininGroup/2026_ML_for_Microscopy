# E3: reliability check (predicted error of the fused estimate), leave one specimen out

E8, post hoc extension, see logs/e8_choices_before_run.md. Seed 9012 below (outer and inner) is the ensemble of training seeds [0, 1, 2] (mean of their cached maps); tta_spread is the mean over the members of the per-member value. Seed features (seed_frac_spread, seed_pair_dice): on, last in the fixed order.

## (a) Model chosen per fold and state

Leave-one-region-out mean |predicted - actual error| (pp) over the fold's calibration regions. The chosen model's number is its selection score: the minimum over the N selectable models of that fold and state, so it is optimistic as an estimate of the chosen model's own error.

| Fold (held-out specimen) | State | Chosen | Fallback used | Selection score (pp; minimum over N candidates, optimistic) | N | LOO M0 | LOO disagree_frac | LOO starter |
|---|---|---|---|---|---|---|---|---|
| outer_AsCast (AsCast) | bse_low | sdc+seed_frac_spread | no | 0.984 | 29 | 1.944 | n/a | 2.414 |
| outer_AsCast (AsCast) | bse_low+se_low | uncertain_share+sdc | no | 0.654 | 45 | 1.351 | 1.038 | 1.251 |
| outer_AsCast (AsCast) | bse_low+se_low+bse_high | sdc+disagree_frac | no | 0.639 | 45 | 1.398 | 0.804 | 1.545 |
| outer_AsCast (AsCast) | bse_low+bse_high | sdc | no | 0.961 | 29 | 1.737 | n/a | 2.128 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low | sdc+seed_frac_spread | no | 1.594 | 29 | 5.952 | n/a | 6.240 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low | tta_spread+seed_pair_dice | no | 4.661 | 45 | 7.773 | 9.432 | 6.449 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low+bse_high | seed_pair_dice | no | 2.951 | 45 | 5.059 | 6.325 | 5.101 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+bse_high | seed_frac_spread | no | 1.733 | 29 | 1.839 | n/a | 1.393 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low | seed_frac_spread+seed_pair_dice | no | 1.592 | 29 | 3.450 | n/a | 3.777 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low | disagree_frac+seed_pair_dice | no | 1.782 | 45 | 4.333 | 5.078 | 3.622 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low+bse_high | thr_sens | no | 1.864 | 45 | 2.632 | 3.140 | 2.441 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+bse_high | tta_spread | no | 1.047 | 29 | 1.706 | n/a | 2.311 |

## (b) Held-out performance, outer seed 9012, 12 regions per state

| State | Model | Mean abs(pred - actual) (pp) | Spearman within-fold mean (ranking) | Spearman pooled (mixes folds) | Accepted, within | Accepted, outside (wrong accept) | Rejected, within | Rejected, outside | Coverage | MAE accepted (pp) | MAE all (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bse_low | chosen | 2.00 | 0.51 | -0.05 | 10 | 1 | 0 | 1 | 0.92 (11/12) | 2.68 | 2.94 |
| bse_low | starter features (3) | 4.44 | 0.33 | -0.20 | 4 | 1 | 6 | 1 | 0.42 (5/12) | 2.05 | 2.94 |
| bse_low | M0 | 2.95 | n/a | -0.50 | 6 | 2 | 4 | 0 | 0.67 (8/12) | 3.81 | 2.94 |
| bse_low+se_low | chosen | 2.83 | n/a | 0.54 | 9 | 2 | 1 | 0 | 0.92 (11/12) | 3.06 | 3.03 |
| bse_low+se_low | disagree_frac alone | 4.85 | -0.33 | -0.13 | 3 | 1 | 7 | 1 | 0.33 (4/12) | 3.26 | 3.03 |
| bse_low+se_low | starter features (3) | 5.74 | 0.33 | 0.18 | 4 | 2 | 6 | 0 | 0.50 (6/12) | 2.16 | 3.03 |
| bse_low+se_low | M0 | 4.57 | n/a | -0.38 | 6 | 2 | 4 | 0 | 0.67 (8/12) | 4.18 | 3.03 |
| bse_low+se_low+bse_high | chosen | 1.59 | 0.60 | 0.25 | 11 | 1 | 0 | 0 | 1.00 (12/12) | 2.11 | 2.11 |
| bse_low+se_low+bse_high | disagree_frac alone | 1.75 | 0.27 | 0.01 | 11 | 0 | 0 | 1 | 0.92 (11/12) | 1.38 | 2.11 |
| bse_low+se_low+bse_high | starter features (3) | 4.06 | -0.07 | -0.34 | 7 | 1 | 4 | 0 | 0.67 (8/12) | 2.08 | 2.11 |
| bse_low+se_low+bse_high | M0 | 3.02 | n/a | -0.38 | 7 | 1 | 4 | 0 | 0.67 (8/12) | 2.79 | 2.11 |
| bse_low+bse_high | chosen | 1.41 | 0.13 | -0.21 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.44 | 1.44 |
| bse_low+bse_high | starter features (3) | 2.16 | -0.20 | -0.38 | 10 | 0 | 2 | 0 | 0.83 (10/12) | 1.56 | 1.44 |
| bse_low+bse_high | M0 | 1.16 | n/a | -0.27 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.44 | 1.44 |

## (c) Spread over outer seeds [9012] (chosen model; spread over outer seeds, risk models fitted on inner seed 9012)

- bse_low: only seed 9012 was evaluated.
- bse_low+se_low: only seed 9012 was evaluated.
- bse_low+se_low+bse_high: only seed 9012 was evaluated.
- bse_low+bse_high: only seed 9012 was evaluated.

## (d) Held-out regions, outer seed 9012, chosen model

| State | Region | Estimate | Actual error (pp) | Predicted error (pp) | Accept | Correct? |
|---|---|---|---|---|---|---|
| bse_low | AsCast_Detail_Nital | 0.6856 | 6.51 | 0.00 | yes | no |
| bse_low | AsCast_Detail_Vilella | 0.4127 | 4.54 | 0.00 | yes | yes |
| bse_low | AsCast_Overview_Nital | 0.4252 | 1.40 | 0.00 | yes | yes |
| bse_low | AsCast_Overview_Vilella | 0.3520 | 2.66 | 2.42 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Nital | 0.4278 | 1.09 | 2.08 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Vilella | 0.4031 | 0.31 | 1.68 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Nital | 0.2377 | 1.94 | 2.77 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Vilella | 0.2806 | 1.51 | 2.12 | yes | yes |
| bse_low | Q980_9h_AC_Detail_Nital | 0.2164 | 6.20 | 7.40 | no | yes |
| bse_low | Q980_9h_AC_Detail_Vilella | 0.1974 | 0.42 | 0.68 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Nital | 0.1616 | 4.71 | 1.12 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Vilella | 0.1761 | 4.02 | 1.49 | yes | yes |
| bse_low+se_low | AsCast_Detail_Nital | 0.6817 | 6.12 | 2.30 | yes | no |
| bse_low+se_low | AsCast_Detail_Vilella | 0.4619 | 0.38 | 2.01 | yes | yes |
| bse_low+se_low | AsCast_Overview_Nital | 0.5769 | 16.57 | 2.45 | yes | no |
| bse_low+se_low | AsCast_Overview_Vilella | 0.3332 | 0.78 | 2.97 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Nital | 0.4253 | 0.84 | 0.00 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Vilella | 0.4024 | 0.24 | 0.00 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Nital | 0.2242 | 0.58 | 0.00 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Vilella | 0.2777 | 1.23 | 0.00 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Detail_Nital | 0.2575 | 2.09 | 7.78 | no | no |
| bse_low+se_low | Q980_9h_AC_Detail_Vilella | 0.1958 | 0.26 | 1.82 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Nital | 0.1677 | 4.09 | 2.95 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Vilella | 0.1847 | 3.17 | 2.21 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Nital | 0.6531 | 3.26 | 1.42 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Vilella | 0.4666 | 0.84 | 1.83 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Overview_Nital | 0.5160 | 10.48 | 4.82 | yes | no |
| bse_low+se_low+bse_high | AsCast_Overview_Vilella | 0.3346 | 0.92 | 2.55 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4262 | 0.93 | 1.78 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4020 | 0.20 | 1.58 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2265 | 0.81 | 1.95 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2761 | 1.06 | 1.82 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2753 | 0.31 | 1.05 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1957 | 0.25 | 0.43 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1695 | 3.91 | 1.21 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1931 | 2.32 | 1.11 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Nital | 0.6403 | 1.98 | 2.44 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Vilella | 0.4471 | 1.11 | 1.85 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Nital | 0.3991 | 1.21 | 3.78 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Vilella | 0.3426 | 1.72 | 1.40 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4283 | 1.14 | 1.88 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4021 | 0.20 | 1.84 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2340 | 1.57 | 1.89 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2772 | 1.17 | 1.84 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2799 | 0.14 | 3.50 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1964 | 0.32 | 0.07 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1659 | 4.27 | 0.41 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1915 | 2.48 | 0.47 | yes | yes |

## (e) Fusion modes per state (rows: single / pixel / fraction_mean)

| State | Calibration rows, all folds | Held-out rows, outer seed 9012 | Held-out rows, all seeds [9012] | Held-out rows with mode_rare, seed 9012 |
|---|---|---|---|---|
| bse_low | 24 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 | 0 |
| bse_low+se_low | 0 / 22 / 2 | 0 / 11 / 1 | 0 / 11 / 1 | 1 |
| bse_low+se_low+bse_high | 0 / 22 / 2 | 0 / 11 / 1 | 0 / 11 / 1 | 1 |
| bse_low+bse_high | 0 / 24 / 0 | 0 / 12 / 0 | 0 / 12 / 0 | 0 |

mode_rare (heldout.csv): the held-out row's fusion mode occurs in fewer than 2 of that fold's 8 calibration rows at that state.
Calibration set of outer fold S (outer model trained on specimens A and B): the 8 cross-fitted regions, each region of A predicted by inner_B (trained on B only) and each region of B predicted by inner_A. The inner model of S and inner predictions on S's own regions are never used in fold S. Inner seed 9012.
Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so calibration errors are probably larger than held-out errors and limits fitted on them are cautious.
Starter features are a comparison only and never selectable: the three ThresholdModel('fitted') features (stability, noise, contrast) of the region's bse_low image, cross-fitted as the starter's QualityGate.fit does (threshold model fitted on the fold's other training specimen for a calibration region, on both training specimens for a held-out region).
Ridge regression only (not the 'one score with a threshold' form of section 7): at most 2 standardised features, centre = mean and scale = max(population std, 1e-5) of the calibration regions, penalty 1 on each feature coefficient and 1e-6 on the intercept (the starter's QualityGate algebra); predicted error = max(0, x . coef) in pp. Accept if the predicted error is at most 5 pp.
Per fold and state, from its calibration regions only: candidates are every existing selectable feature alone and every pair; score = mean leave-one-region-out |predicted - actual| (refit, centre and scale included, on the other regions). Lowest score wins; ties (|difference| <= 1e-12) go to fewer features, then the fixed order (features numbered as listed, singles before pairs, pairs lexicographic). The winner is used only if strictly lower than the fallback: M0 (mean calibration error) at states without detector disagreement, disagree_frac alone otherwise. The chosen model is refitted on all calibration regions.
Map features (uncertain_share, thr_sens, boundary_len, sdc) use the state map: the fused map (mode pixel) or the single view's map (mode single). In mode fraction_mean (an alignment failed, no fused map) each is the mean of that feature over the state's own unshifted per-view maps.
Estimate: the preregistered fused fraction (PREREGISTRATION.md section 5) of the state's views, p > 0.5. Actual error = |estimate - reference| in pp; within tolerance means at most 5 pp. Correct = accepted and within, or rejected and outside.
Seeds other than 9012: the same risk models applied to that outer seed's maps (spread over outer seeds, risk models fitted on inner seed 9012).
Spearman: the within-fold value (mean over the three folds of the rank correlation of predicted and actual error among a fold's regions) is the ranking number, since each fold has its own risk model. The pooled value mixes the folds' different intercepts (between-fold level differences), so it is not a clean ranking measure. n/a when undefined (a constant prediction or actual error); the within-fold mean is n/a if any fold's value is undefined.
Coverage, MAE accepted and MAE all: regions within a specimen, then specimens (the starter's summarize()).
PREREGISTRATION.md sha256 b7463ae76e2e08d22d80a8cf04c9785eb891c8c75d1e11f0f26af3f69be740a1; evaluated 2026-12-15T02:44:05-05:00 (2026-12-15T07:44:05+00:00 UTC).
