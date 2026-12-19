# E13: simulated dwell time (exploratory, post hoc): validation failed, no dwell curve

Choices fixed before the run: `logs/e13_dwell_choices_before_run.md` (commit 48e3184, 15:13 EST). Code: `scripts/e13_dwell_sim.py` (noise model), `scripts/e13_dwell.py` (stages), `scripts/e13_dwell_verify.py` (independent check). Run once, validate stage only, 15:18-15:20 EST.

## Result

**The noise simulation did not reproduce the real fast scans well enough, so there is no dwell curve.** Per the pre-run note, the main stage was not run: no held-out field was simulated, no label was read, no outer model was run.

The question (how much dwell a fast BSE scan needs) stays open. On these fields dwell and etchant remain confounded.

## Validation (24 inner cross-fit rows, training specimens only)

Each training field's own fast dwell (0.3 or 0.5 µs) was simulated from its slow scan (3 realizations) with its fold's noise model, then segmented by the three inner models that never saw that specimen's labels. d = mean over seeds of |simulated − real fraction|; T = median real seed range over the 24 rows.

| Rows | Median d (pp) | T (pp) | Criterion 1: median d ≤ T | Median noise variance ratio (sim / real) | Criterion 2: in [0.8, 1.25] |
|---|---|---|---|---|---|
| All 24 | 1.50 | 1.46 | **fail** | 0.82 | pass |
| Nital (12) | 3.95 | 1.46 | fail | 1.20 | |
| Vilella (12) | 0.51 | 1.46 | pass | 0.80 | |

- Overall: fail (criterion 1 missed by 0.04 pp; it is a fail as written). Largest d 14.45 pp (Q980_9h_AC_Detail_Nital, read 26.2 % on the real fast scan and 11.7 % on the simulated ones). Mean signed difference −1.30 pp (simulated reads lower).
- Rows within T: 3 of 12 Nital, 9 of 12 Vilella.
- Description only: the simulated seed range follows the real one across rows (Spearman 0.79), so the simulation reproduces which fields are unstable, but not their fractions.
- The variance ratio of a perfect model is below 1 (0.94 at 0.3 µs, 0.90 at 0.5 µs), because the simulated residual lacks the slow scan's own noise.
- Pipeline check: the code reproduced all 72 cached real fast-scan fractions of the inner models exactly.

## Why it failed (noise statistics of the real fast scans)

1. **The noise is spatially correlated in both directions.** The lag-1 correlation of the real residual (fast minus matched slow) is 0.63-0.86 along rows and 0.45-0.65 across rows. As fixed before the run, only the excess along rows was modelled (time constant 1.15-1.30 µs), so the simulated noise has about 0.67-0.79 along rows and 0.00 across rows. The across-row part may come from resampling when the dataset's frames were registered, or from the scan itself; this data cannot tell which.
2. **No common law of variance against grey level.** Fitted field by field, the slope of variance against slow grey level runs from −2.2 to +2.1, and the average noise variance per unit dwell differs up to 5 times between fields at the same dwell (Nital 107-538, Vilella 199-655 grey² × µs). The pooled model per fold therefore misses individual fields by a factor of 0.5 to 2.2 in variance. Clipping is not the cause (no fast pixel at 0 or 255; slow scans of two Vilella Detail fields 2-9 %).
3. **The 1/dwell scaling does not hold across the two acquisition sessions.** Per unit dwell, the Vilella fields (0.5 µs, 6 mm working distance) are noisier than the Nital fields (0.3 µs, 8 mm): at grey level 128, 399-514 against 284-404 (grey² × µs, per-etchant fits, description). So at grey level 128 a Nital fast scan has about 1.25 times the noise variance of a Vilella fast scan, not the 1.6 times that dwell alone predicts. Something besides dwell (detector settings, working distance) differs between the sessions.
4. **Not Gamma-like here.** Skewness of the real residuals is −0.37 to +0.15. The Gaussian (Poisson-Gaussian) family was chosen in all three folds (mean KS 0.054-0.073, against 0.055-0.075 for Gamma).
- Per-line offsets: E_row is 1.2-2.5 (threshold 3), so they were not modelled.

## Per row

| Etchant | Fold | Field | Inner model | Dwell (µs) | Real (%) | Simulated (%) | Real range (pp) | Simulated range (pp) | d (pp) | Variance ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| Nital | AsCast | Q980_0h_WC_Detail_Nital | Q980_9h_AC | 0.3 | 41.3 | 41.7 | 0.60 | 1.57 | 0.54 | 2.20 |
| Nital | AsCast | Q980_0h_WC_Overview_Nital | Q980_9h_AC | 0.3 | 23.9 | 23.5 | 1.17 | 0.57 | 0.38 | 0.79 |
| Nital | AsCast | Q980_9h_AC_Detail_Nital | Q980_0h_WC | 0.3 | 26.2 | 11.7 | 2.87 | 8.55 | 14.45 | 0.85 |
| Nital | AsCast | Q980_9h_AC_Overview_Nital | Q980_0h_WC | 0.3 | 15.6 | 15.5 | 0.73 | 0.36 | 0.38 | 0.67 |
| Nital | Q980_0h_WC | AsCast_Detail_Nital | Q980_9h_AC | 0.3 | 63.0 | 58.4 | 2.34 | 1.89 | 4.66 | 2.15 |
| Nital | Q980_0h_WC | AsCast_Overview_Nital | Q980_9h_AC | 0.3 | 34.1 | 37.4 | 6.51 | 2.39 | 3.38 | 1.66 |
| Nital | Q980_0h_WC | Q980_9h_AC_Detail_Nital | AsCast | 0.3 | 10.9 | 9.1 | 19.60 | 2.56 | 6.86 | 0.63 |
| Nital | Q980_0h_WC | Q980_9h_AC_Overview_Nital | AsCast | 0.3 | 7.8 | 5.1 | 12.91 | 7.90 | 3.87 | 0.50 |
| Nital | Q980_9h_AC | AsCast_Detail_Nital | Q980_0h_WC | 0.3 | 59.6 | 55.0 | 3.60 | 0.58 | 4.62 | 2.03 |
| Nital | Q980_9h_AC | AsCast_Overview_Nital | Q980_0h_WC | 0.3 | 33.2 | 35.3 | 6.79 | 2.99 | 4.34 | 1.55 |
| Nital | Q980_9h_AC | Q980_0h_WC_Detail_Nital | AsCast | 0.3 | 41.2 | 37.4 | 6.02 | 2.98 | 4.02 | 1.71 |
| Nital | Q980_9h_AC | Q980_0h_WC_Overview_Nital | AsCast | 0.3 | 11.4 | 10.0 | 7.83 | 10.08 | 2.62 | 0.61 |
| Vilella | AsCast | Q980_0h_WC_Detail_Vilella | Q980_9h_AC | 0.5 | 39.3 | 39.5 | 0.27 | 0.20 | 0.28 | 0.60 |
| Vilella | AsCast | Q980_0h_WC_Overview_Vilella | Q980_9h_AC | 0.5 | 27.6 | 27.9 | 0.59 | 0.64 | 0.32 | 0.81 |
| Vilella | AsCast | Q980_9h_AC_Detail_Vilella | Q980_0h_WC | 0.5 | 19.4 | 19.3 | 0.06 | 0.07 | 0.03 | 1.13 |
| Vilella | AsCast | Q980_9h_AC_Overview_Vilella | Q980_0h_WC | 0.5 | 16.3 | 17.8 | 0.46 | 0.17 | 1.56 | 0.69 |
| Vilella | Q980_0h_WC | AsCast_Detail_Vilella | Q980_9h_AC | 0.5 | 41.5 | 41.0 | 0.55 | 0.60 | 0.50 | 0.83 |
| Vilella | Q980_0h_WC | AsCast_Overview_Vilella | Q980_9h_AC | 0.5 | 34.0 | 33.8 | 0.52 | 0.51 | 0.26 | 1.48 |
| Vilella | Q980_0h_WC | Q980_9h_AC_Detail_Vilella | AsCast | 0.5 | 20.3 | 19.3 | 0.15 | 0.96 | 0.95 | 0.87 |
| Vilella | Q980_0h_WC | Q980_9h_AC_Overview_Vilella | AsCast | 0.5 | 18.6 | 20.2 | 1.75 | 0.67 | 1.59 | 0.54 |
| Vilella | Q980_9h_AC | AsCast_Detail_Vilella | Q980_0h_WC | 0.5 | 42.0 | 42.4 | 4.35 | 5.72 | 0.53 | 0.78 |
| Vilella | Q980_9h_AC | AsCast_Overview_Vilella | Q980_0h_WC | 0.5 | 34.1 | 32.7 | 0.99 | 0.48 | 1.43 | 1.39 |
| Vilella | Q980_9h_AC | Q980_0h_WC_Detail_Vilella | AsCast | 0.5 | 41.0 | 40.6 | 0.20 | 0.24 | 0.45 | 0.49 |
| Vilella | Q980_9h_AC | Q980_0h_WC_Overview_Vilella | AsCast | 0.5 | 28.2 | 24.6 | 2.42 | 6.67 | 3.61 | 0.62 |

Real and simulated (%) are means over the three inner seeds (and the three realizations); ranges are max − min over seeds (simulated: mean over realizations).

## What a working simulation would need (not done)

A correlated-noise term in both directions; a noise model per field, which needs each field's own fast scan (the brief allowed training pairs only); or real scans of the same fields at several dwells. The last is the only one that separates dwell from etchant without a model.

## Files

- `validation.json`: the pass/fail numbers. `validation_rows.csv`: the 24 rows with every per-seed, per-realization fraction.
- `validation_noise.csv`: noise statistics per row and realization (variances, skewness, KS of residuals and grey levels, lag-1 correlations, row and column offsets). `validation_bins.csv`: variance and skewness per grey-level bin, real and simulated.
- `noise_models.json`: the three fold models (parameters, family choice and KS, line-structure medians, per-etchant fits) and every pair's fit (shift, linear map, bins, line statistics).
- `verify.md`: `scripts/e13_dwell_verify.py` recomputes the validation table from `validation_rows.csv` with plain pandas; all values match.
- Not produced, because validation failed: `runs.csv`, `dwell_curve.png`, the dwell table.
