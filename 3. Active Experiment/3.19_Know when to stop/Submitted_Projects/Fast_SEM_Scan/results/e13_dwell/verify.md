# E13 validation: independent recomputation

`scripts/e13_dwell_verify.py` (plain pandas; reads only `validation_rows.csv` and `validation.json`).

| Quantity | Recomputed | E13 script |
|---|---|---|
| T_median_real_range_pp | 1.458263 | 1.458263 |
| median_d_pp | 1.495271 | 1.495271 |
| max_d_pp | 14.452288 | 14.452288 |
| median_var_ratio | 0.821776 | 0.821776 |
| mean_signed_diff_pp | -1.297903 | -1.297903 |
| criterion1_pass | False | False |
| criterion2_pass | True | True |
| pass | False | False |
| Nital_median_d_pp | 3.947984 | 3.947984 |
| Vilella_median_d_pp | 0.514391 | 0.514391 |
| Nital_pass | False | False |
| Vilella_pass | True | True |
| rows d_pp (largest abs diff) | 0.000000 | 0.000000 |
| rows real_range_pp (largest abs diff) | 0.000000 | 0.000000 |

Result: all match (floats to 1e-9).
