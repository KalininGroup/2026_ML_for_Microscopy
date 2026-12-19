# E15 (post hoc): single-view error on the 12 held-out fields, trained with extra images

Each view alone, outer models of seeds 0, 1, 2. MAE: |predicted − reference| area fraction (pp), mean over the fields of a specimen, then over specimens (the starter's `summarize()`); shown as mean over seeds (min-max). Within 5 pp: fields, three seeds pooled (of 36). Starter-only: `results/e1_seeds012` (trained on the 48 starter images only, the comparison the challenge author asked for). E15: the same models' settings, trained with the fold's extra PFIB and Zeiss images as well (`logs/e15_choices_before_run.md`).

| View | Starter-only MAE (pp) | E15 MAE (pp) | Starter-only within 5 pp | E15 within 5 pp | Starter-only IoU | E15 IoU | E15 mean signed (pp) |
|---|---|---|---|---|---|---|---|
| fast BSE (`bse_low`) | 3.09 (2.43-3.60) | 2.13 (1.85-2.41) | 31/36 | 35/36 | 0.832 | 0.865 | -0.43 |
| slow BSE (`bse_high`) | 1.18 (0.98-1.29) | 1.54 (1.36-1.64) | 36/36 | 36/36 | 0.889 | 0.896 | -0.67 |
| fast SE (`se_low`) | 5.31 (3.25-6.49) | 4.99 (4.00-5.81) | 24/36 | 27/36 | 0.783 | 0.795 | +2.73 |
| slow SE (`se_high`) | 2.19 (1.97-2.43) | 3.03 (1.73-3.72) | 31/36 | 27/36 | 0.871 | 0.858 | +2.71 |

Per seed, fast BSE (pp): starter-only 2.43 / 3.24 / 3.60; E15 2.41 / 2.13 / 1.85.

Per specimen, fast BSE, mean over seeds (pp):

| Specimen | Starter-only | E15 |
|---|---|---|
| AsCast | 4.01 | 3.16 |
| Q980_0h_WC | 1.20 | 1.07 |
| Q980_9h_AC | 4.06 | 2.17 |

Per field, fast BSE, signed error, mean over seeds (pp):

| Field | Starter-only | E15 | E15 seed range (pp) |
|---|---|---|---|
| AsCast_Detail_Nital | +6.26 | +2.13 | 10.42 |
| AsCast_Detail_Vilella | -4.04 | -4.23 | 0.89 |
| AsCast_Overview_Nital | +1.97 | -1.98 | 1.09 |
| AsCast_Overview_Vilella | +2.66 | +1.88 | 0.47 |
| Q980_0h_WC_Detail_Nital | +1.03 | +1.02 | 0.32 |
| Q980_0h_WC_Detail_Vilella | +0.30 | +0.45 | 0.22 |
| Q980_0h_WC_Overview_Nital | +1.95 | +1.72 | 1.05 |
| Q980_0h_WC_Overview_Vilella | +1.52 | +1.08 | 0.29 |
| Q980_9h_AC_Detail_Nital | -7.11 | +0.09 | 0.58 |
| Q980_9h_AC_Detail_Vilella | +0.42 | +0.51 | 0.09 |
| Q980_9h_AC_Overview_Nital | -4.69 | -4.66 | 0.13 |
| Q980_9h_AC_Overview_Vilella | -4.00 | -3.21 | 0.46 |
