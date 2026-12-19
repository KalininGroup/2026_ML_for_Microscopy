# WP7: hierarchy over f = kdig/kloss and decisions (v5)

Generated 2026-12-17T10:23:37Z, code c424df7+uncommitted, profiles ['v2c', 'v4p18'], base v4dec. Hyperparameters fitted on 150 movies (data/ + test/; the six examples are predicted, not fitted).

Empirical Bayes: π (P a class cleaves) = 0.9, μ0 = 0.00 (f = 0.50), s_μ = 0.25, τ = 0.35, ε (P f = 0 for a movie of a cleaving class) = 0.03; log marginal likelihood -75.25.

Classes:

| class   |   rel_lps_conc |   movies_in_fit |   p_zero |   log_bf_zero_vs_cleave |   mu_mean |   f_centre |   prior_f_median |
|:--------|---------------:|----------------:|---------:|------------------------:|----------:|-----------:|-----------------:|
| C01     |          1     |              10 |    0     |                -169.626 |    -0.18  |      0.455 |            0.45  |
| C02     |          1     |              10 |    0     |                -232.536 |     0.37  |      0.592 |            0.59  |
| C03     |          1     |              10 |    0.006 |                  -2.981 |     0.071 |      0.518 |            0.515 |
| C04     |          1     |              10 |    0     |                  -5.638 |     0.138 |      0.535 |            0.53  |
| C05     |          1     |              10 |    0     |                 -31.161 |     0.095 |      0.524 |            0.52  |
| C06     |          1     |              10 |    0     |                  -6.93  |     0.053 |      0.513 |            0.51  |
| C07     |          1     |              10 |    0.388 |                   1.74  |    -0.058 |      0.485 |            0.38  |
| C08     |          6     |              10 |    0     |               -1076.15  |     0.109 |      0.527 |            0.525 |
| C09     |          1     |              10 |    0     |                 -12.869 |    -0.03  |      0.493 |            0.49  |
| C10     |          1     |              10 |    0     |                  -6.64  |    -0.191 |      0.453 |            0.45  |
| C11     |          1     |              10 |    0     |                 -14.007 |    -0.144 |      0.464 |            0.46  |
| C12     |          1     |              10 |    0.998 |                   8.619 |    -0.309 |      0.423 |            0     |
| C13     |          1     |              10 |    0     |                -427.863 |    -0.153 |      0.462 |            0.46  |
| C14     |          1     |              10 |    0.117 |                   0.179 |    -0.005 |      0.499 |            0.475 |
| C15     |          0.167 |              10 |    0.145 |                   0.426 |    -0.036 |      0.491 |            0.465 |

Exact kdig = 0 answers: 13 (data: 5, examples_bonds: 1, examples_kinetics: 1, test: 6); by class: {'C09': 1, 'C12': 12}.

Bias correction (gate G7: |mean| > 2 se and one sign across twins):

| parameter   | group   |   n |   mean_log10 |      se |      sd | applied   | note                                 |
|:------------|:--------|----:|-------------:|--------:|--------:|:----------|:-------------------------------------|
| kon         | C01     |   5 |     -0.0252  | 0.01223 | 0.02734 | False     | profile pipeline, depletion twins    |
| kon         | C03     |   3 |     -0.00781 | 0.00993 | 0.0172  | False     | profile pipeline, depletion twins    |
| kon         | C05     |   3 |     -0.00326 | 0.00277 | 0.00479 | False     | profile pipeline, depletion twins    |
| kon         | C08     |   3 |      0.02901 | 0.00718 | 0.01243 | True      | profile pipeline, depletion twins    |
| kon         | C09     |  12 |     -0.00278 | 0.00435 | 0.01508 | False     | profile pipeline, depletion twins    |
| kon         | C10     |   5 |      0.00659 | 0.00596 | 0.01333 | False     | profile pipeline, depletion twins    |
| kon         | C11     |   3 |      0.06016 | 0.00987 | 0.0171  | True      | profile pipeline, depletion twins    |
| kon         | C12     |   3 |      0.02254 | 0.01928 | 0.03339 | False     | profile pipeline, depletion twins    |
| kon         | C13     |   6 |     -0.00498 | 0.01116 | 0.02734 | False     | profile pipeline, depletion twins    |
| kon         | C15     |   3 |     -0.0985  | 0.01921 | 0.03326 | True      | profile pipeline, depletion twins    |
| kloss       | C01     |   5 |     -0.00504 | 0.00586 | 0.01311 | False     | profile pipeline, depletion twins    |
| kloss       | C03     |   3 |      0.00546 | 0.00071 | 0.00124 | True      | profile pipeline, depletion twins    |
| kloss       | C05     |   3 |      0.00122 | 0.00069 | 0.00119 | False     | profile pipeline, depletion twins    |
| kloss       | C08     |   3 |      0.02172 | 0.00337 | 0.00584 | True      | profile pipeline, depletion twins    |
| kloss       | C09     |  12 |     -0.00741 | 0.00098 | 0.00339 | True      | profile pipeline, depletion twins    |
| kloss       | C10     |   5 |      0.01185 | 0.00431 | 0.00965 | True      | profile pipeline, depletion twins    |
| kloss       | C11     |   3 |      0.02654 | 0.00045 | 0.00077 | True      | profile pipeline, depletion twins    |
| kloss       | C12     |   3 |      0.00334 | 0.01326 | 0.02297 | False     | profile pipeline, depletion twins    |
| kloss       | C13     |   6 |      0.00043 | 0.00155 | 0.00379 | False     | profile pipeline, depletion twins    |
| kloss       | C15     |   3 |     -0.04423 | 0.0049  | 0.00848 | True      | profile pipeline, depletion twins    |
| D_anchor    | all     |  30 |     -0.00304 | 0.001   | 0.00546 | False     | WP4 twins; 5 of 6 templates negative |
| D_anchor    | C01     |   8 |     -0.01546 | 0.00308 | 0.00871 | False     | WP8 hard-setting twins (free-δ fit)  |
| D_anchor    | C03     |   8 |     -0.02354 | 0.00552 | 0.0156  | True      | WP8 hard-setting twins (free-δ fit)  |
| D_anchor    | C05     |   8 |     -0.00542 | 0.00193 | 0.00545 | False     | WP8 hard-setting twins (free-δ fit)  |
| D_anchor    | C09     |   3 |     -0.00279 | 0.00469 | 0.00812 | False     | WP8 hard-setting twins (free-δ fit)  |
| D_anchor    | C10     |   3 |     -0.0036  | 0.00128 | 0.00221 | True      | WP8 hard-setting twins (free-δ fit)  |
| D_anchor    | C11     |   3 |      0.00042 | 0.00578 | 0.01002 | False     | WP8 hard-setting twins (free-δ fit)  |
| D_anchor    | C15     |   8 |     -0.01402 | 0.00408 | 0.01154 | False     | WP8 hard-setting twins (free-δ fit)  |

Kinetics examples (scorer's log10 error; L_ref calibrated on SAUJ7P and X6BIQ3, in-sample):

| movie_id   |    kon |   koff |   kdig |   D_anchor |   kdig_pred |   kdig_true |   p_f0 | kdig_in_90   | koff_in_90   |
|:-----------|-------:|-------:|-------:|-----------:|------------:|------------:|-------:|:-------------|:-------------|
| FZKVZK     | 0.0006 | 0.0093 | 0      |     0.0055 |      0      |      0      | 0.9987 | True         | True         |
| SAUJ7P     | 0.0098 | 0.0584 | 0.0669 |     0.0031 |      0.0096 |      0.0112 | 0.0242 | True         | True         |
| X6BIQ3     | 0.0053 | 0.2635 | 0.1648 |     0.0035 |      0.0053 |      0.0077 | 0.0329 | False        | False        |

Mean: kon 0.005, koff 0.110, kdig 0.077, D_anchor 0.004; truth inside the 90 % interval: kdig 2/3, koff 2/3

Depletion twins answered with the real-data hyperparameters (L_ref posterior moved to each twin's true L0):

| twin             | class   |   kdig_true | counterfactual   |   kdig |   err_kdig |   err_koff |   err_kdig_interim |   err_koff_interim |   p_f0 | kdig_in_90   |
|:-----------------|:--------|------------:|:-----------------|-------:|-----------:|-----------:|-------------------:|-------------------:|-------:|:-------------|
| C08_strongT0     | C08     |      0.0075 | False            | 0.0073 |     0.0137 |     0.0637 |             0.0852 |             0.1156 | 0      | True         |
| C08_strongT1     | C08     |      0.0075 | False            | 0.0074 |     0.0088 |     0.0514 |             0.0786 |             0.1042 | 0      | True         |
| C08_strongT2     | C08     |      0.0075 | False            | 0.0079 |     0.0238 |     0.0066 |             0.0022 |             0.0321 | 0      | True         |
| C09_nullT0       | C09     |      0      | True             | 0.009  |     1.958  |     0.2603 |             0.6049 |             0.0129 | 0.0933 | True         |
| C09_nullT1       | C09     |      0      | True             | 0.01   |     2.0028 |     0.2933 |             1.9048 |             0.2163 | 0.0198 | False        |
| C09_nullT2       | C09     |      0      | True             | 0.0089 |     1.9537 |     0.2647 |             0.7777 |             0.0216 | 0.0874 | True         |
| C09_null_driftT0 | C09     |      0      | True             | 0.009  |     1.9598 |     0.2585 |             0.7035 |             0.0133 | 0.0909 | True         |
| C09_null_driftT1 | C09     |      0      | True             | 0.01   |     2.0047 |     0.2914 |             1.9229 |             0.2251 | 0.0187 | False        |
| C09_null_driftT2 | C09     |      0      | True             | 0.0089 |     1.9556 |     0.2627 |             0.9043 |             0.0241 | 0.0813 | True         |
| C09_refT0        | C09     |      0.0112 | False            | 0.0096 |     0.069  |     0.0477 |             0.3076 |             0.1909 | 0.03   | True         |
| C09_refT1        | C09     |      0.0112 | False            | 0.0098 |     0.0568 |     0.0427 |             0.113  |             0.0905 | 0.0172 | True         |
| C09_refT2        | C09     |      0.0112 | False            | 0.0107 |     0.022  |     0.0086 |             0.1389 |             0.297  | 0.0028 | True         |
| C09_ref_driftT0  | C09     |      0.0112 | False            | 0.0096 |     0.0679 |     0.0488 |             0.2913 |             0.186  | 0.0288 | True         |
| C09_ref_driftT1  | C09     |      0.0112 | False            | 0.01   |     0.0508 |     0.0401 |             0.087  |             0.0729 | 0.0156 | True         |
| C09_ref_driftT2  | C09     |      0.0112 | False            | 0.0107 |     0.0206 |     0.0101 |             0.146  |             0.3145 | 0.0025 | True         |
| C12_nullT0       | C12     |      0      | False            | 0      |     0      |     0.0131 |             0      |             0.0131 | 0.9997 | True         |
| C12_nullT1       | C12     |      0      | False            | 0      |     0      |     0.0059 |             1.3427 |             0.3483 | 0.9966 | True         |
| C12_nullT2       | C12     |      0      | False            | 0      |     0      |     0.0288 |             0.5856 |             0.0019 | 0.9992 | True         |
| C13_nullT0       | C13     |      0      | True             | 0      |     0      |     0.0015 |             0      |             0.0015 | 0.67   | True         |
| C13_nullT1       | C13     |      0      | True             | 0      |     0      |     0.0006 |             0      |             0.0006 | 0.9597 | True         |
| C13_nullT2       | C13     |      0      | True             | 0      |     0      |     0.0042 |             0      |             0.0042 | 0.92   | True         |
| C13_strongT0     | C13     |      0.0074 | False            | 0.0059 |     0.0933 |     0.0715 |             0.2737 |             0.1623 | 0.0069 | True         |
| C13_strongT1     | C13     |      0.0074 | False            | 0.007  |     0.0202 |     0.0313 |             0.0063 |             0.0063 | 0      | True         |
| C13_strongT2     | C13     |      0.0074 | False            | 0.0058 |     0.1048 |     0.0868 |             0.3775 |             0.2007 | 0.0198 | True         |

Mean log10 error: kdig 0.516 (interim prior 0.444), koff 0.091 (interim 0.111); kdig inside its 90 % interval in 22 of 24 twins.

Split: class-consistent twins against counterfactual ones (kdig = 0 inside a class that cleaves in the real data), the latter also by class:

| group               |   n |   err_kdig |   err_kdig_interim |   err_koff |   err_koff_interim | kdig_in_90   |
|:--------------------|----:|-----------:|-------------------:|-----------:|-------------------:|:-------------|
| class-consistent    |  15 |      0.037 |              0.256 |      0.037 |              0.142 | 15/15        |
| counterfactual C09  |   6 |      1.972 |              1.136 |      0.272 |              0.086 | 4/6          |
| counterfactual C13  |   3 |      0     |              0     |      0.002 |              0.002 | 3/3          |
| counterfactual, all |   9 |      1.315 |              0.758 |      0.182 |              0.058 | 7/9          |

