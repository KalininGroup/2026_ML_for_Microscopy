# Table E7 (H3): high-dwell rescue against where the low-dwell error lies

H3 (preregistered): "High dwell helps only regions whose low-dwell error comes from noise at phase boundaries, not regions with a contrast- or etchant-driven bias."

Per seed x region, single views of the outer models (E6 table). Rescue = |bse_low signed error| - |bse_high signed error| in pp (positive: bse_high is closer to the label fraction). Near / bulk: the bse_low signed error from pixels within / beyond k px of the other label class (they sum to the signed error); near share = |near| / (|near| + |bulk|).

## Seed 0, 12 regions

| Region | bse_low signed error (pp) | bse_high signed error (pp) | Rescue (pp) | near k2 (pp) | bulk k2 (pp) | near share k2 | near k5 (pp) | bulk k5 (pp) | near share k5 |
|---|---|---|---|---|---|---|---|---|---|
| AsCast_Detail_Nital | +4.26 | -0.61 | +3.65 | -0.25 | +4.50 | 0.05 | -0.65 | +4.90 | 0.12 |
| AsCast_Detail_Vilella | -4.62 | +0.28 | +4.33 | -0.90 | -3.72 | 0.19 | -2.29 | -2.33 | 0.50 |
| AsCast_Overview_Nital | -1.66 | -1.49 | +0.17 | +0.42 | -2.07 | 0.17 | +0.71 | -2.36 | 0.23 |
| AsCast_Overview_Vilella | +2.72 | +0.92 | +1.80 | +1.02 | +1.70 | 0.38 | +2.28 | +0.44 | 0.84 |
| Q980_0h_WC_Detail_Nital | +0.93 | +1.01 | -0.08 | +0.11 | +0.82 | 0.11 | +0.28 | +0.64 | 0.31 |
| Q980_0h_WC_Detail_Vilella | +0.17 | -0.01 | +0.16 | +0.19 | -0.02 | 0.92 | +0.33 | -0.15 | 0.68 |
| Q980_0h_WC_Overview_Nital | +1.77 | +1.81 | -0.04 | +0.13 | +1.64 | 0.07 | +0.51 | +1.26 | 0.29 |
| Q980_0h_WC_Overview_Vilella | +1.37 | +0.92 | +0.44 | +0.35 | +1.02 | 0.26 | +1.00 | +0.37 | 0.73 |
| Q980_9h_AC_Detail_Nital | -3.06 | +0.31 | +2.75 | +0.07 | -3.13 | 0.02 | +0.14 | -3.20 | 0.04 |
| Q980_9h_AC_Detail_Vilella | +0.41 | +0.27 | +0.13 | +0.19 | +0.21 | 0.48 | +0.36 | +0.05 | 0.88 |
| Q980_9h_AC_Overview_Nital | -4.56 | -2.90 | +1.67 | -0.74 | -3.82 | 0.16 | -1.93 | -2.64 | 0.42 |
| Q980_9h_AC_Overview_Vilella | -3.58 | -1.21 | +2.37 | -0.66 | -2.92 | 0.19 | -1.72 | -1.86 | 0.48 |

## Spearman rank correlation of near share against rescue

| Region-seeds | n | rho, k = 2 | rho, k = 5 |
|---|---|---|---|
| all seeds 0, 1, 2 | 36 | -0.446 | -0.399 |
| seed 0 | 12 | -0.182 | -0.182 |
| seed 1 | 12 | -0.413 | -0.266 |
| seed 2 | 12 | -0.769 | -0.776 |

The 36 region-seeds are 12 regions x 3 outer seeds (the same images and labels, three trained models), not independent regions. Spearman: scipy.stats.spearmanr, average ranks for ties.

## Region-seeds whose bse_low error exceeds 5 pp (5 of 36)

| Seed | Region | bse_low signed error (pp) | near k2 (pp) | bulk k2 (pp) | near share k2 | near k5 (pp) | bulk k5 (pp) | near share k5 | bse_high signed error (pp) | Rescue (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | AsCast_Detail_Nital | +5.95 | -0.35 | +6.30 | 0.05 | -0.92 | +6.87 | 0.12 | -2.81 | +3.14 |
| 1 | Q980_9h_AC_Detail_Nital | -8.76 | +0.03 | -8.79 | 0.00 | +0.03 | -8.79 | 0.00 | +0.21 | +8.56 |
| 2 | AsCast_Detail_Nital | +8.58 | -0.27 | +8.85 | 0.03 | -0.75 | +9.33 | 0.07 | -0.22 | +8.36 |
| 2 | AsCast_Overview_Nital | +5.17 | +0.99 | +4.18 | 0.19 | +2.16 | +3.01 | 0.42 | -1.29 | +3.89 |
| 2 | Q980_9h_AC_Detail_Nital | -9.49 | +0.02 | -9.51 | 0.00 | +0.01 | -9.50 | 0.00 | +0.34 | +9.15 |

---
Input: results/e6/region_summary.csv, sha256 dd1406f345f06c7302f66325797939e58251e59015bee77dcc1a390c7fcd86d4. Written 2026-12-15T01:36:10-05:00 (2026-12-15T06:36:10+00:00) by scripts/e7_dwell_rescue.py.
