# E3: reliability check (predicted error of the fused estimate), leave one specimen out

## (a) Model chosen per fold and state

Leave-one-region-out mean |predicted - actual error| (pp) over the fold's calibration regions. The chosen model's number is its selection score: the minimum over the N selectable models of that fold and state, so it is optimistic as an estimate of the chosen model's own error.

| Fold (held-out specimen) | State | Chosen | Fallback used | Selection score (pp; minimum over N candidates, optimistic) | N | LOO M0 | LOO disagree_frac | LOO starter |
|---|---|---|---|---|---|---|---|---|
| outer_AsCast (AsCast) | bse_low | thr_sens+sdc | no | 1.327 | 16 | 1.990 | n/a | 2.339 |
| outer_AsCast (AsCast) | bse_low+se_low | uncertain_share | no | 0.749 | 28 | 1.316 | 1.271 | 1.311 |
| outer_AsCast (AsCast) | bse_low+se_low+bse_high | sdc | no | 0.732 | 28 | 1.441 | 0.818 | 1.611 |
| outer_AsCast (AsCast) | bse_low+bse_high | boundary_len+sdc | no | 0.837 | 16 | 1.743 | n/a | 2.120 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low | sdc | no | 2.722 | 16 | 4.273 | n/a | 4.024 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low | sdc | no | 3.845 | 28 | 6.519 | 8.332 | 4.676 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+se_low+bse_high | uncertain_share+disagree_frac | no | 1.890 | 28 | 4.534 | 3.855 | 3.885 |
| outer_Q980_0h_WC (Q980_0h_WC) | bse_low+bse_high | sdc | no | 1.565 | 16 | 2.139 | n/a | 1.464 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low | sdc | no | 2.031 | 16 | 3.779 | n/a | 5.470 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low | sdc+disagree_pixels | no | 1.545 | 28 | 2.793 | 3.192 | 2.945 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+se_low+bse_high | thr_sens+tta_spread | no | 0.536 | 28 | 1.990 | 2.375 | 2.060 |
| outer_Q980_9h_AC (Q980_9h_AC) | bse_low+bse_high | tta_spread | no | 1.827 | 16 | 1.962 | n/a | 3.817 |

## (b) Held-out performance, outer seed 1, 12 regions per state

| State | Model | Mean abs(pred - actual) (pp) | Spearman within-fold mean (ranking) | Spearman pooled (mixes folds) | Accepted, within | Accepted, outside (wrong accept) | Rejected, within | Rejected, outside | Coverage | MAE accepted (pp) | MAE all (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bse_low | chosen | 1.98 | 0.40 | 0.13 | 10 | 1 | 0 | 1 | 0.92 (11/12) | 2.77 | 3.24 |
| bse_low | starter features (3) | 4.10 | 0.07 | -0.48 | 3 | 1 | 7 | 1 | 0.33 (4/12) | 3.87 | 3.24 |
| bse_low | M0 | 2.83 | n/a | -0.56 | 6 | 2 | 4 | 0 | 0.67 (8/12) | 4.21 | 3.24 |
| bse_low+se_low | chosen | 3.01 | 0.20 | 0.44 | 9 | 2 | 1 | 0 | 0.92 (11/12) | 3.02 | 3.20 |
| bse_low+se_low | disagree_frac alone | 3.39 | -0.07 | -0.15 | 10 | 1 | 0 | 1 | 0.92 (11/12) | 1.92 | 3.20 |
| bse_low+se_low | starter features (3) | 5.58 | 0.40 | -0.08 | 4 | 2 | 6 | 0 | 0.50 (6/12) | 2.36 | 3.20 |
| bse_low+se_low | M0 | 4.06 | n/a | -0.38 | 6 | 2 | 4 | 0 | 0.67 (8/12) | 4.41 | 3.20 |
| bse_low+se_low+bse_high | chosen | 2.03 | 0.07 | -0.06 | 11 | 1 | 0 | 0 | 1.00 (12/12) | 2.13 | 2.13 |
| bse_low+se_low+bse_high | disagree_frac alone | 1.24 | 0.33 | 0.21 | 11 | 0 | 0 | 1 | 0.92 (11/12) | 1.32 | 2.13 |
| bse_low+se_low+bse_high | starter features (3) | 3.75 | 0.00 | -0.01 | 8 | 1 | 3 | 0 | 0.75 (9/12) | 1.96 | 2.13 |
| bse_low+se_low+bse_high | M0 | 2.74 | n/a | -0.12 | 11 | 1 | 0 | 0 | 1.00 (12/12) | 2.13 | 2.13 |
| bse_low+bse_high | chosen | 1.37 | 0.33 | -0.10 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.58 | 1.58 |
| bse_low+bse_high | starter features (3) | 2.45 | -0.93 | -0.72 | 9 | 0 | 3 | 0 | 0.75 (9/12) | 1.73 | 1.58 |
| bse_low+bse_high | M0 | 1.23 | n/a | -0.44 | 12 | 0 | 0 | 0 | 1.00 (12/12) | 1.58 | 1.58 |

## (c) Spread over outer seeds [1] (chosen model; spread over outer seeds, risk models fitted on inner seed 1)

- bse_low: only seed 1 was evaluated.
- bse_low+se_low: only seed 1 was evaluated.
- bse_low+se_low+bse_high: only seed 1 was evaluated.
- bse_low+bse_high: only seed 1 was evaluated.

## (d) Held-out regions, outer seed 1, chosen model

| State | Region | Estimate | Actual error (pp) | Predicted error (pp) | Accept | Correct? |
|---|---|---|---|---|---|---|
| bse_low | AsCast_Detail_Nital | 0.6800 | 5.95 | 0.00 | yes | no |
| bse_low | AsCast_Detail_Vilella | 0.4116 | 4.66 | 0.42 | yes | yes |
| bse_low | AsCast_Overview_Nital | 0.4351 | 2.39 | 0.82 | yes | yes |
| bse_low | AsCast_Overview_Vilella | 0.3501 | 2.47 | 1.63 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Nital | 0.4317 | 1.48 | 2.30 | yes | yes |
| bse_low | Q980_0h_WC_Detail_Vilella | 0.4043 | 0.43 | 1.99 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Nital | 0.2356 | 1.72 | 4.08 | yes | yes |
| bse_low | Q980_0h_WC_Overview_Vilella | 0.2810 | 1.56 | 3.03 | yes | yes |
| bse_low | Q980_9h_AC_Detail_Nital | 0.1908 | 8.76 | 7.23 | no | yes |
| bse_low | Q980_9h_AC_Detail_Vilella | 0.1975 | 0.43 | 0.41 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Nital | 0.1617 | 4.70 | 2.82 | yes | yes |
| bse_low | Q980_9h_AC_Overview_Vilella | 0.1730 | 4.33 | 2.78 | yes | yes |
| bse_low+se_low | AsCast_Detail_Nital | 0.6821 | 6.16 | 2.87 | yes | no |
| bse_low+se_low | AsCast_Detail_Vilella | 0.4578 | 0.03 | 2.75 | yes | yes |
| bse_low+se_low | AsCast_Overview_Nital | 0.5908 | 17.96 | 2.66 | yes | no |
| bse_low+se_low | AsCast_Overview_Vilella | 0.3408 | 1.54 | 4.98 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Nital | 0.4282 | 1.13 | 1.44 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Detail_Vilella | 0.4040 | 0.40 | 1.00 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Nital | 0.2237 | 0.54 | 3.10 | yes | yes |
| bse_low+se_low | Q980_0h_WC_Overview_Vilella | 0.2763 | 1.08 | 2.35 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Detail_Nital | 0.2599 | 1.86 | 4.63 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Detail_Vilella | 0.1959 | 0.27 | 1.05 | yes | yes |
| bse_low+se_low | Q980_9h_AC_Overview_Nital | 0.1687 | 4.00 | 6.21 | no | no |
| bse_low+se_low | Q980_9h_AC_Overview_Vilella | 0.1819 | 3.44 | 2.60 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Nital | 0.6556 | 3.51 | 1.39 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Detail_Vilella | 0.4596 | 0.15 | 1.16 | yes | yes |
| bse_low+se_low+bse_high | AsCast_Overview_Nital | 0.5225 | 11.13 | 1.30 | yes | no |
| bse_low+se_low+bse_high | AsCast_Overview_Vilella | 0.3309 | 0.55 | 2.75 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4274 | 1.05 | 1.46 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4025 | 0.25 | 1.58 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2261 | 0.78 | 1.28 | yes | yes |
| bse_low+se_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2756 | 1.02 | 1.23 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2750 | 0.34 | 1.98 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1957 | 0.25 | 0.00 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1686 | 4.00 | 1.03 | yes | yes |
| bse_low+se_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1910 | 2.53 | 0.60 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Nital | 0.6383 | 1.78 | 2.66 | yes | yes |
| bse_low+bse_high | AsCast_Detail_Vilella | 0.4355 | 2.27 | 1.87 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Nital | 0.3918 | 1.94 | 4.17 | yes | yes |
| bse_low+bse_high | AsCast_Overview_Vilella | 0.3390 | 1.36 | 1.24 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Nital | 0.4290 | 1.21 | 1.05 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Detail_Vilella | 0.4021 | 0.21 | 0.92 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Nital | 0.2330 | 1.47 | 2.07 | yes | yes |
| bse_low+bse_high | Q980_0h_WC_Overview_Vilella | 0.2778 | 1.23 | 1.56 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Nital | 0.2789 | 0.05 | 4.69 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Detail_Vilella | 0.1964 | 0.32 | 0.00 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Nital | 0.1643 | 4.44 | 0.42 | yes | yes |
| bse_low+bse_high | Q980_9h_AC_Overview_Vilella | 0.1892 | 2.71 | 0.63 | yes | yes |

## (e) Fusion modes per state (rows: single / pixel / fraction_mean)

| State | Calibration rows, all folds | Held-out rows, outer seed 1 | Held-out rows, all seeds [1] | Held-out rows with mode_rare, seed 1 |
|---|---|---|---|---|
| bse_low | 24 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 | 0 |
| bse_low+se_low | 0 / 22 / 2 | 0 / 11 / 1 | 0 / 11 / 1 | 1 |
| bse_low+se_low+bse_high | 0 / 22 / 2 | 0 / 11 / 1 | 0 / 11 / 1 | 1 |
| bse_low+bse_high | 0 / 24 / 0 | 0 / 12 / 0 | 0 / 12 / 0 | 0 |

mode_rare (heldout.csv): the held-out row's fusion mode occurs in fewer than 2 of that fold's 8 calibration rows at that state.
Calibration set of outer fold S (outer model trained on specimens A and B): the 8 cross-fitted regions, each region of A predicted by inner_B (trained on B only) and each region of B predicted by inner_A. The inner model of S and inner predictions on S's own regions are never used in fold S. Inner seed 1.
Known mismatch (PREREGISTRATION.md section 7): inner models saw one specimen, outer models two, so calibration errors are probably larger than held-out errors and limits fitted on them are cautious.
Starter features are a comparison only and never selectable: the three ThresholdModel('fitted') features (stability, noise, contrast) of the region's bse_low image, cross-fitted as the starter's QualityGate.fit does (threshold model fitted on the fold's other training specimen for a calibration region, on both training specimens for a held-out region).
Ridge regression only (not the 'one score with a threshold' form of section 7): at most 2 standardised features, centre = mean and scale = max(population std, 1e-5) of the calibration regions, penalty 1 on each feature coefficient and 1e-6 on the intercept (the starter's QualityGate algebra); predicted error = max(0, x . coef) in pp. Accept if the predicted error is at most 5 pp.
Per fold and state, from its calibration regions only: candidates are every existing selectable feature alone and every pair; score = mean leave-one-region-out |predicted - actual| (refit, centre and scale included, on the other regions). Lowest score wins; ties (|difference| <= 1e-12) go to fewer features, then the fixed order (features numbered as listed, singles before pairs, pairs lexicographic). The winner is used only if strictly lower than the fallback: M0 (mean calibration error) at states without detector disagreement, disagree_frac alone otherwise. The chosen model is refitted on all calibration regions.
Map features (uncertain_share, thr_sens, boundary_len, sdc) use the state map: the fused map (mode pixel) or the single view's map (mode single). In mode fraction_mean (an alignment failed, no fused map) each is the mean of that feature over the state's own unshifted per-view maps.
Estimate: the preregistered fused fraction (PREREGISTRATION.md section 5) of the state's views, p > 0.5. Actual error = |estimate - reference| in pp; within tolerance means at most 5 pp. Correct = accepted and within, or rejected and outside.
Seeds other than 1: the same risk models applied to that outer seed's maps (spread over outer seeds, risk models fitted on inner seed 1).
Spearman: the within-fold value (mean over the three folds of the rank correlation of predicted and actual error among a fold's regions) is the ranking number, since each fold has its own risk model. The pooled value mixes the folds' different intercepts (between-fold level differences), so it is not a clean ranking measure. n/a when undefined (a constant prediction or actual error); the within-fold mean is n/a if any fold's value is undefined.
Coverage, MAE accepted and MAE all: regions within a specimen, then specimens (the starter's summarize()).
PREREGISTRATION.md sha256 b7463ae76e2e08d22d80a8cf04c9785eb891c8c75d1e11f0f26af3f69be740a1; evaluated 2026-12-15T02:34:14-05:00 (2026-12-15T07:34:14+00:00 UTC).
