# Figure sources

CSV line numbers are one-based and include the header. The plot coordinates use the stored precision. Labels round only for display. Figures 1–3 use the `macro_3` rows in [results/metric_summary.csv](../results/metric_summary.csv) from commit `fccfb8b`.

## fig1_mae_by_policy.png

Each bar uses `mae_all_pp`. This is the mean of the three specimen-level all-ROI MAEs. The fixed-policy entries are identical at every cap. The figure uses their cap-zero rows.

| Bar | CSV policy | Cap | CSV line |
| --- | --- | ---: | ---: |
| Training mean | `training_mean` | 0 | 45 |
| Starter fitted threshold (low BSE) | `starter_low` | 0 | 37 |
| Starter always high BSE | `starter_high` | 0 | 33 |
| RF always low BSE | `rf_low` | 0 | 13 |
| RF always high BSE | `rf_high_bse` | 0 | 5 |
| RF always fuse high BSE + SE | `rf_high_pair` | 0 | 9 |
| RF sequential | `rf_sequential` | 0.75 | 153 |

## fig2_cost_vs_error.png

X is `cost_proxy_total` divided by one million. Y is `mae_all_pp`. RF random markers use the median, with vertical bars from `mae_all_pp_min` to `mae_all_pp_max`. The fixed markers use the six cap-zero rows listed for Figure 1. Some points share coordinates, so hollow fixed markers remain visible around the sweep markers.

| CSV policy | Line at cap 0 | Cap 0.25 | Cap 0.50 | Cap 0.75 | Cap 1.00 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rf_sequential` | 21 | 65 | 109 | 153 | 197 |
| `rf_random_matched` | 17 | 61 | 105 | 149 | 193 |
| `starter_gate` | 25 | 69 | 113 | 157 | 201 |

## fig3_acceptance.png

The three-specimen totals are `n_accepted` and `n_wrong` in the `rf_sequential` rows above (lines 21, 65, 109, 153 and 197 in cap order). `n_wrong` counts only accepted predictions whose absolute area error exceeded the frozen 5 pp tolerance.

## fig4_example_roi.png

The supplied second-stage artifact `results/roi_scores.csv` records the predictions and hashes (the per-ROI CSV is written by the evaluator and was supplied alongside the original repository). At cap 0, we compared `error_pp` across the Q980_0h_WC rows for `rf_low` (994–997) and `rf_high_pair` (1002–1005). `Q980_0h_WC_Overview_Nital` has the largest drop in absolute area error on fusion. Comparing with the starter thresholds (986–989) selects the same ROI.

| Panel from left to right | Source and fraction field | CSV line |
| --- | --- | ---: |
| Low BSE image | `images/Q980_0h_WC_Overview_Nital__bse_low.npy` under the processed data directory. Its pixels match the registered grayscale crop of source image `666.png`. Below the raw panel, the displayed fraction is the reference for that region (`reference_fraction`). | 988 |
| Starter threshold mask | Recovered with `ThresholdModel("fitted")` on the low BSE image. `starter_low`, `prediction_fraction`. | 988 |
| RF fused mask | Recovered with the frozen RF and high BSE plus high SE fusion. `rf_high_pair`, `prediction_fraction`. | 1004 |
| Reference mask | `labels/Q980_0h_WC_Overview_Nital.npy` under the processed data directory. Both policies record the same `reference_fraction`. | 988 and 1004 |

Both model masks were regenerated for display by fitting on the other two specimens with the existing implementation and unchanged configuration. Each mask matched its original `mask_sha256_packed_bits` and `prediction_fraction` exactly. The displayed fractions are mask means multiplied by 100, expressed on the 0–100 area scale. White in a binary mask marks eutectic carbide. The low BSE panel shows grayscale intensities over the original 8-bit range.

Source observations and reference from HCCI SEM v1 by Björn-Ivo Bachmann, Marie Stiefel, Martin Müller and Frank Thomas Mücklich, CC BY 4.0. The figure uses the starter's selected subset, registered central crop and binary carbide label. [Dataset DOI](https://doi.org/10.5281/zenodo.21931379) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
