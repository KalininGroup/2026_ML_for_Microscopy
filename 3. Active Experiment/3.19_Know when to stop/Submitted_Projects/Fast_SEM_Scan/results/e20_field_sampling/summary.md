# E20 (post hoc): how far may one field be from the whole metal?

Choices fixed before any number: `logs/e20_choices_before_run.md`. Estimator: ImageRep (Dahari et al. 2025, arXiv:2410.19568), re-implemented from the authors' code; nothing tuned. It uses held-out labels, so it is a look; it changes no rule and no headline.

## 1. Validation on the labels: **does not hold up**

Covered 19/23 (A, standard crop against the rest of its frame: 10/12; B, two edge crops of one frame: 9/11; Overview 10/12, Detail 9/11). RMS of z 1.51 (band 0.713-1.287). Fails if 4 or more misses (P = 0.026 at true 95 % coverage) or RMS z outside the band. Not estimable: 2.
Why: 4 misses (4 or more fail); RMS z 1.512 outside (0.713, 1.287). As fixed in advance, E20 stops here: no per-field table, no field count, no decision.

| Test | Field | Fraction A (%) | Fraction B (%) | A - B (pp) | Predicted SD of A - B (pp) | 95 % half-width (pp) | z | Covered | cls A (px) | r0 A (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| A | AsCast_Detail_Nital | 62.05 | 21.61 | +40.44 | 6.41 | 12.83 | +6.31 | NO | 120 | 100 |
| B | AsCast_Detail_Nital | 52.23 | 45.78 | +6.45 | 82.29 | 164.58 | +0.08 | yes | 1589 | 600 |
| A | AsCast_Detail_Vilella | 45.81 | 30.42 | +15.39 | 6.50 | 13.00 | +2.37 | NO | 118 | 100 |
| B | AsCast_Detail_Vilella | 50.15 | 39.62 | +10.53 | 60.20 | 120.40 | +0.17 | yes | 1120 | 600 |
| A | AsCast_Overview_Nital | 41.12 | 32.94 | +8.18 | 12.74 | 25.47 | +0.64 | yes | 239 | 400 |
| B | AsCast_Overview_Nital | 32.73 | 32.88 | -0.16 | nan | nan | +nan | NO | nan | 600 |
| A | AsCast_Overview_Vilella | 32.54 | 30.48 | +2.06 | 18.81 | 37.61 | +0.11 | yes | 370 | 600 |
| B | AsCast_Overview_Vilella | 27.51 | 29.72 | -2.21 | 4.72 | 9.44 | -0.47 | yes | 67 | 100 |
| A | Q980_0h_WC_Detail_Nital | 41.69 | 29.49 | +12.20 | 64.50 | 129.00 | +0.19 | yes | 1168 | 600 |
| B | Q980_0h_WC_Detail_Nital | 19.40 | 67.03 | -47.63 | 63.76 | 127.53 | -0.75 | yes | 1299 | 600 |
| A | Q980_0h_WC_Detail_Vilella | 40.00 | 28.12 | +11.88 | 57.19 | 114.38 | +0.21 | yes | 1063 | 600 |
| B | Q980_0h_WC_Detail_Vilella | 15.36 | 64.88 | -49.52 | 47.91 | 95.82 | -1.03 | yes | 1114 | 600 |
| A | Q980_0h_WC_Overview_Nital | 21.83 | 25.21 | -3.38 | 9.95 | 19.90 | -0.34 | yes | 221 | 400 |
| B | Q980_0h_WC_Overview_Nital | 22.05 | 17.57 | +4.48 | 37.34 | 74.68 | +0.12 | yes | 881 | 600 |
| A | Q980_0h_WC_Overview_Vilella | 26.55 | 23.61 | +2.93 | 35.68 | 71.37 | +0.08 | yes | 744 | 600 |
| B | Q980_0h_WC_Overview_Vilella | 21.34 | 17.24 | +4.10 | 37.13 | 74.26 | +0.11 | yes | 925 | 600 |
| A | Q980_9h_AC_Detail_Nital | 27.84 | 18.64 | +9.20 | 79.99 | 159.98 | +0.12 | yes | 1530 | 600 |
| A | Q980_9h_AC_Detail_Vilella | 19.32 | 22.11 | -2.79 | 21.54 | 43.07 | -0.13 | yes | 490 | 400 |
| B | Q980_9h_AC_Detail_Vilella | 25.64 | 36.08 | -10.44 | 90.99 | 181.99 | -0.11 | yes | 638 | 500 |
| A | Q980_9h_AC_Overview_Nital | 20.86 | 21.80 | -0.94 | 19.02 | 38.04 | -0.05 | yes | 432 | 600 |
| B | Q980_9h_AC_Overview_Nital | 21.72 | 25.33 | -3.61 | 20.13 | 40.27 | -0.18 | yes | 478 | 600 |
| A | Q980_9h_AC_Overview_Vilella | 21.63 | 25.26 | -3.63 | 29.52 | 59.03 | -0.12 | yes | 662 | 600 |
| B | Q980_9h_AC_Overview_Vilella | 26.01 | 24.89 | +1.12 | nan | nan | +nan | NO | 81 | 100 |

What the table shows (descriptive): the predicted half-width is wider than the observed difference in 19 of 21 estimable tests (median 11.4 times the observed difference) and narrower in 2; the cut-off r0 is at the largest ring (600 px) in 19 of 34 crops, so the carbide structure is not small against a 1024 crop, which the variance formula needs (field much larger than the integral range). Observed differences between two areas of one frame: Overview 0.2 to 8.2 pp, Detail 2.8 to 49.5 pp.

Limits: 23 tests from 12 frames of 3 specimens; tests of one frame share area and adjacent areas are positively correlated (z comes out smaller); the rest of a frame is not the bulk metal; the labels are the truth and carry their own errors (view-to-label offsets up to about 20 px).

## 2. The same estimator on predicted masks (no label at run time)

Median sigma from the predicted mask over sigma from the label mask, same standard crop, 12 fields x 3 trainings: fast 0.97, fused 0.99 (band 0.67-1.50): the predicted masks give about the same estimate as the label mask, so the failure in section 1 is the estimator's on these crops, not the segmentation's; with the validation failed, no run-time use follows. Fused masks that fell back to the slow mask: 0. Per field and seed: `masks.csv`.

![E20 validation](figure_e20.png)

Files: `validation.csv`, `masks.csv`, `numbers.json`, `figure_e20.png`.

---
Written 2026-12-16T04:32:01-05:00 by `scripts/e20_field_sampling.py`.
