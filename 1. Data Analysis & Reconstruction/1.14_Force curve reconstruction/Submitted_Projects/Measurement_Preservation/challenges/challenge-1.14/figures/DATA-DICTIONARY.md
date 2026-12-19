# Data dictionary — Challenge 1.14 figures and result tables

## Figure source data (`figures/source_data/`)
### Fig02_force_curves.csv
| Column | Meaning | Unit |
|---|---|---|
| panel | Panel label a–f | — |
| fraction_target | Target retained fraction (0.25, 0.10, 0.05) | fraction |
| sampling | Mask (`uniform` or `importance`) | — |
| method | `original`, `linear`, `pchip`, `cubic`, `pca` | — |
| sample_index | Position within the 166-sample wave period of test curve index 955 | index |
| time_us | Time from start of wave period (`sample_index / sampling_rate`) | µs |
| z_nm | Free-wave Z modulation (shared across pixels), shown for context | nm |
| force_nN | Calibrated force (original or reconstructed), test curve F01 Forward fold 0 | nN |
| is_retained_sample | 1 where this sample index was retained by the mask, else 0 | flag |

### Fig03_error_vs_fraction.csv
| Column | Meaning | Unit |
|---|---|---|
| fraction_target | Target retained fraction (0.50, 0.25, 0.10, 0.05) | fraction |
| sampling | `uniform` / `importance` | — |
| method | linear/pchip/cubic/pca | — |
| n_test_curves | Number of held-out curve evaluations pooled (73,728) | curves |
| retained_fraction_actual | Weighted mean actual k/S | fraction |
| k_retained | Weighted mean retained sample count (varies with S) | samples |
| rmse_mean | Pooled mean curve RMSE | nN |
| rmse_pooled_sd | Pooled within+between-stratum SD of curve RMSE | nN |
| stratum_sem_rmse | SEM of stratum means (72 strata; used as error bar) | nN |
| mae_mean | Pooled mean absolute curve error | nN |
| nrmse_pct_mean | Pooled mean RMSE as % of original curve range | % |
| r2_mean | Pooled mean coefficient of determination | — |

### Fig04_measurement_vs_fraction.csv
Same grouping columns as Fig03 plus:
`peak_mae_mean` (nN), `peak_mae_pct_mean` (%), `peak_rmse_nN`, `adh_mae_mean` (nN), `adh_mae_pct_mean` (%), `adh_rmse_nN`, `peak_bias_nN`, `adh_bias_nN`, `peak_corr_fisher`, `adh_corr_fisher` (Fisher-z pooled Pearson correlation). Physical definitions: peak = max force on approach samples 0..turn; adhesion magnitude = −min force on retract samples turn..S−1.

### Fig04_parity_peak.csv / Fig04_parity_adhesion.csv
Per-curve rows for F01 Forward, 4 folds, PCA + importance, 10% (n=4,096): `fold`, `rmse_nN`, `peak_abs_err_nN`, `adh_abs_err_nN`, `orig_peak_nN`, `pred_peak_nN`, `orig_adh_nN`, `pred_adh_nN`.

### Fig05_baseline_bars.csv
`panel` (a–d), `metric` (`rmse_mean`, `peak_mae_mean`, `adh_mae_mean`), `fraction_target` (0.1 or 0.05), `method`, `sampling`, `value` (nN), `unit`.

### Fig06_failure_cases.csv
`panel` (a–d), `bucket` (`worst_rmse`/`worst_adh_err`/`worst_peak_err`), `file_id` (F01–F09), `file_name`, `direction`, `fold`, `method`, `sampling`, `fraction_target`, `k_retained`, `flat_pixel_index` (row×nx+col), `sample_index`, `original_nN`, `reconstructed_nN`, `is_retained_sample`, `rmse_nN`, `peak_abs_err_nN`, `adh_abs_err_nN`, `metric_value`.

## Result tables (`results/`)
- `summary_method.csv`: pooled across 72 strata per fraction×sampling×method. Key columns: `rmse_mean`, `rmse_pooled_sd`, `stratum_sem_rmse`, `mae_mean`, `nrmse_pct_mean`, `r2_mean`, `peak_mae_mean`, `peak_mae_pct_mean`, `peak_rmse_nN`, `peak_bias_nN`, `peak_q95_abs_err_nN`, `adh_mae_mean`, `adh_mae_pct_mean`, `adh_rmse_nN`, `adh_bias_nN`, `adh_q95_abs_err_nN`, `orig_*_mean`, `pred_*_mean`, `runtime_ms_per_curve`, `retained_fraction_actual`, `k_retained`, correlation columns `peak_corr_fisher`, `adh_corr_fisher` (note: suffix `_fisher`).
- `summary_by_file.csv`: same metrics grouped by `file_id`+`file_name`, fraction, sampling, method.
- `eval_strata.csv`: one row per file×direction×fold×fraction×sampling×method (2,304 rows) with means/SDs, correlations, runtime, selected PCA `pca_rank`/`pca_ridge`/`pca_val_rmse_nN`, `explained_variance_cum_train`.
- `pca_hyperparameters.csv`: selected `rank`, `ridge`, `val_rmse_nN`, `val_select_sec`, `pca_fit_sec`, `explained_variance_cum_train`, `mask_indices` (semicolon-separated sample indices), `n_train_curves`, `n_val_curves`.
- `paired_comparisons_strata.csv` / `paired_comparisons.csv`: `method_a`, `method_b`, wins/ties/n and percentages (`pct_a_better`, `pct_b_better`, `pct_ties`).
- `data_size.csv`: per file/fraction; `raw_curves_bytes_both_scans` = n_curves × S × 2 bytes × scans; `retained_curves_bytes_both_scans` = n_curves × k × 2 × scans; `payload_reduction_pct`; `retained_pct_of_original_nhf_file`; `pca_mean_selected_rank`; `pca_model_bytes_float32_selected_avg`; `reduction_including_model_pct`.
- `failure_cases.csv`: long table with one row per tracked worst-case bucket/key; `failure_curves.npz`: keys `bucket|file_id|direction|method|sampling|fraction|orig|pred|metric`.
- `per_curve_representative.csv`: per-curve metrics and original/predicted measurements for F01 Forward test curves.
- `eval_metadata.json`: generated UTC, config, config hash, files evaluated with metadata, counts, runtime, library versions, SHA-256 per file.

## Naming notes
- `F01`–`F09`: sorted filename order: F01 = 2026-10-13 18 kHz SBS-PS; F02 = 2026-10-20 10 kHz SBS-PS; F03–F09 = seven fast_WNMA PS-LDPE files (see `docs/DATA_AUDIT.md`).
- `importance` = training-derived pivoted-QR D-optimal sample mask with endpoints (not uniform). `uniform` = evenly spaced retained samples including endpoints.
- 100% identity reference: `fraction_target=1.0` row in `data_size.csv`; identity errors are exactly zero and not plotted on log axes.
