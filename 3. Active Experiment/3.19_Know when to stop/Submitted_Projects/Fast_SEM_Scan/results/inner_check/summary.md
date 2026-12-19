# Inner-model check (seed 0)

Cross-fitted error on each fold's 8 training regions (what the reliability check is fitted on) next to the outer model's held-out error on that fold's 4 regions (E1). Plain means over regions, pp.

| Fold | View | Inner MAE (8) | Inner max | Inner >5 pp | Inner >2 pp | Outer MAE (4) | Outer max | Ratio inner/outer |
|---|---|---|---|---|---|---|---|---|
| outer_AsCast | bse_low | 2.41 | 5.61 | 2/8 | 4/8 | 3.31 | 4.62 | 0.7x |
| outer_AsCast | se_low | 1.37 | 4.40 | 0/8 | 2/8 | 7.08 | 18.59 | 0.2x |
| outer_AsCast | bse_high | 1.50 | 4.74 | 0/8 | 2/8 | 0.83 | 1.49 | 1.8x |
| outer_AsCast | se_high | 1.57 | 7.74 | 1/8 | 1/8 | 4.22 | 7.70 | 0.4x |
| outer_Q980_0h_WC | bse_low | 8.33 | 27.26 | 3/8 | 6/8 | 1.06 | 1.77 | 7.9x |
| outer_Q980_0h_WC | se_low | 13.25 | 27.64 | 6/8 | 7/8 | 0.70 | 1.25 | 19.0x |
| outer_Q980_0h_WC | bse_high | 1.79 | 3.53 | 0/8 | 3/8 | 0.94 | 1.81 | 1.9x |
| outer_Q980_0h_WC | se_high | 7.71 | 13.23 | 6/8 | 6/8 | 1.02 | 2.67 | 7.5x |
| outer_Q980_9h_AC | bse_low | 4.72 | 15.03 | 3/8 | 4/8 | 2.90 | 4.56 | 1.6x |
| outer_Q980_9h_AC | se_low | 17.32 | 35.69 | 7/8 | 7/8 | 1.99 | 4.58 | 8.7x |
| outer_Q980_9h_AC | bse_high | 1.96 | 5.70 | 1/8 | 3/8 | 1.17 | 2.90 | 1.7x |
| outer_Q980_9h_AC | se_high | 1.54 | 4.10 | 0/8 | 3/8 | 0.65 | 1.15 | 2.4x |

Per inner model, bse_low, signed error (pp):

- inner_AsCast: Q980_9h_AC_Detail_Nital -27.3, Q980_9h_AC_Detail_Vilella +0.9, Q980_9h_AC_Overview_Nital -19.9, Q980_9h_AC_Overview_Vilella -3.7, Q980_0h_WC_Detail_Nital +0.4, Q980_0h_WC_Detail_Vilella +1.0, Q980_0h_WC_Overview_Nital -15.0, Q980_0h_WC_Overview_Vilella +1.0
- inner_Q980_0h_WC: Q980_9h_AC_Detail_Nital -3.1, Q980_9h_AC_Detail_Vilella +0.0, Q980_9h_AC_Overview_Nital -5.6, Q980_9h_AC_Overview_Vilella -5.6, AsCast_Detail_Nital -4.8, AsCast_Detail_Vilella -5.3, AsCast_Overview_Nital -8.6, AsCast_Overview_Vilella +1.5
- inner_Q980_9h_AC: Q980_0h_WC_Detail_Nital -0.6, Q980_0h_WC_Detail_Vilella -0.8, Q980_0h_WC_Overview_Nital +2.3, Q980_0h_WC_Overview_Vilella +1.3, AsCast_Detail_Nital +2.1, AsCast_Detail_Vilella -4.1, AsCast_Overview_Nital -7.3, AsCast_Overview_Vilella +1.4
