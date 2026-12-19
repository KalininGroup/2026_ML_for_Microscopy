# Data Dictionary — result tables and figure source data

All height-like features are in **nanometres (nm)** (raw NHF Topography metres × 1e9). Scores are dimensionless on 0–100 (higher =
better). `Rq_T` is RMS roughness of the plane-detrended trace–retrace average inside the 12 px trimmed interior. One pixel = 2 nm
nominal lateral (1 µm / 500 px). `x` = column index (fast scan), `y` = row index (slow scan).

## `results/real_scores.csv` (40 rows; also `figures/data/fig04_source.csv` adds orientation columns)

| Column | Unit | Meaning |
|---|---|---|
| `file`, `session`, `file_index` | – | NHF filename, prefix session (Albert/Bob/Clara/Diana), alphabetical index 0–39 |
| `score` | 0–100 | Total quality score Q (weighted geometric mean of four sub-scores) |
| `sub_detail`, `sub_noise`, `sub_line`, `sub_consistency` | 0–100 | Sub-scores (Detail, Noise, Line/Artifact, Trace–retrace Consistency) |
| `genuine_detail_nm` | nm | sqrt(coh_mid² + coh_coarse²) (combined diagnostic amplitude) |
| `coh_mid_nm` | nm | Coherent reproducible RMS in mid DoG band (σ 1–4 px) |
| `coh_coarse_nm` | nm | Coherent reproducible RMS in coarse DoG band (σ 4–12 px) |
| `noise_sigma_nm` | nm | Robust σ_n = 1.4826·MAD of half-difference after row/column-median removal (interior) |
| `row_offset_excess_nm` | nm | Direction-specific row-offset excess over white-noise sampling (σ_row,ex) |
| `col_offset_excess_nm` | nm | Direction-specific column-offset excess (σ_col,ex) |
| `spike_fraction` | fraction | Fraction of interior pixels with |H_hp| > 6σ_n |
| `n_spike_pixels` | count | Number of such pixels |
| `n_trim_pixels` | count | Interior pixel count (226,576 for 500×500, margin 12) |
| `max_abs_h_sigma` | σ units | max |H_hp| / σ_n |
| `ncc_mid` | – | Zero-mean NCC of mid-band Forward vs Backward |
| `ncc_coarse` | – | Zero-mean NCC of coarse-band Forward vs Backward |
| `ncc_full_detrended` | – | Full-band zero-mean NCC of plane-detrended F vs B |
| `rms_T_mid_nm`, `rms_H_mid_nm`, `rms_T_coarse_nm`, `rms_H_coarse_nm` | nm | RMS in T=(F+B)/2 and H=(F−B)/2 per band |
| `rms_F_mid_nm` etc. (corruption runs only) | nm | RMS in individual directions |
| `row_offset_total_nm`, `col_offset_total_nm` | nm | Robust RMS of row/column medians of H including noise sampling |
| `row_mean_T_std_nm`, `col_mean_T_std_nm` | nm | std of row/column means of T (reproducible banding / shading diagnostics) |
| `Rq_T_nm`, `Rq_F_nm` | nm | RMS roughness of T and Forward (interior) — baseline |
| `lapvar_T_nm2` | nm² | Variance of discrete Laplacian of T (interior) — sharpness baseline |
| `brenner_T_nm2` | nm² | Mean squared 2-px horizontal gradient of T — sharpness baseline |
| `snr_Rq` | – | Rq_T / σ_n — SNR baseline |
| `raw_<metric>`, `oriented_<metric>` | mixed | Baselines raw and oriented so higher = presumed better: `Rq_smoothness` (raw = Rq_T, oriented = −Rq_T), `SNR_Rq`, `Laplacian_variance`, `Brenner_gradient`, `Proposed_Q` (both = score) |
| `warnings` | – | Semicolon-joined warning codes |
| `meta_created`, `meta_item_name`, `meta_probe_model`, `meta_probe_k`, `meta_setpoint`, `meta_wavemode_amplitude`, `meta_resonance_frequency`, `meta_scan_line_rate`, `meta_scan_direction`, `meta_rect_axis_range`, `meta_raw_unit` | – | NHF metadata recorded with the score (`meta_raw_unit` = "m"; `meta_rect_axis_range` = [1e-6, 1e-6]) |

## `results/orientation_audit.csv` (40 rows)

`corr_detrended_{same,flip_rows,flip_cols,flip_both,transpose}`: Pearson r of plane-detrended Forward vs transformed Backward.
`ncc_mid_*`: mid-band NCC for each transform. `best_orientation_by_band`, `best_orientation_by_detrended`: argmax transform.

## `results/corruption_runs.csv` (1,480 rows = 40 scans × 37 levels)

Identifiers: `file`, `session`, `file_index`, `corruption` (noise, row_offsets, row_gain, spikes_density, spikes_amplitude, blur,
shared_stripe), `level` (numeric severity), `level_index`, `level_name` (definition text), `seed` (deterministic RNG seed; blank for
blur), `rq_ref_nm` (clean Rq used for scaling), `is_diagnostic` (true only for shared_stripe). Then all score/sub-score/feature/baseline
columns as above, plus reference-based distortion metrics vs clean T (trimmed):

| Column | Unit | Meaning |
|---|---|---|
| `rmse_T_nm` | nm | RMSE of corrupted T vs clean T |
| `corr_T` | – | Pearson correlation of corrupted vs clean T |
| `ssim_full` | – | SSIM of full-band T (computed for blur, shared_stripe; NaN otherwise) |
| `ssim_mid` | – | SSIM of mid-band DoG(1,4) fields (same availability) |
| `midband_rms_ratio` | – | std(mid(T_cor))/std(mid(T_clean)) |
| `midband_corr` | – | Pearson correlation of mid-band T_cor vs T_clean |
| `param_*` | mixed | Corruption parameters: `alpha`, `beta`, `gamma`, `density`, `amplitude_rq`, `sigma_px`, `n_spikes`, added σ / row-offset σ / spike amplitude in nm |

## Summary tables

- **`corruption_summary.csv`** (37 rows): keys `corruption`, `level`, `level_index`, `level_name`, `is_diagnostic`, `n`; `score_median`,
  `score_mean`, `score_std`, `score_p05`, `score_p25`, `score_p75`, `score_p95`, `score_min`, `score_max`; `delta_median`
  = median(Q_corr − Q_clean, paired per scan); `rel_delta_median_pct` = median(100·(Q_corr − Q_clean)/Q_clean) paired;
  `frac_clean_gt_corrupted` = fraction of scans with Q_clean > Q_corr; `frac_drop_gt_10pct` = fraction with Q_corr < 0.9·Q_clean;
  `sub_{detail,noise,line,consistency}_median`, `sub_*_delta_median` (paired).
- **`corruption_summary_by_session.csv`**: `corruption`, `level`, `session`, `n`, `score_median`, `rel_delta_median_pct`,
  `frac_clean_gt_corrupted`.
- **`corruption_metric_summary.csv`** (185 rows = 37 × 5): `corruption`, `level`, `metric` (Proposed_Q, Rq_smoothness, SNR_Rq,
  Laplacian_variance, Brenner_gradient), `n`, `oriented_median`, `oriented_delta_median`, `oriented_rel_delta_median_pct`,
  `frac_clean_gt_corrupted`, `is_diagnostic`. Oriented metrics: higher = presumed better (`oriented_Rq_smoothness = −Rq_T`).
  Note: relative percentage for `Rq_smoothness` can be misleading (oriented value is negative); use `frac_clean_gt_corrupted`.
- **`metric_severity_correlation.csv`** (35 rows = 7 corruptions incl. diagnostic shared_stripe × 5 metrics):
  `corruption`, `metric`, `n_images`, `median_rho`, `mean_rho`, `p05_rho`, `p95_rho`, `frac_rho_negative`,
  `frac_rho_le_minus_0_8`, `frac_rho_le_minus_0_95`. `rho` = Spearman rank correlation across severity `[0 (clean)] + levels` per scan;
  ideal = −1. **`metric_severity_correlation_per_image.csv`**: `corruption`, `metric`, `file`, `session`, `rho`.
- **`detail_preservation.csv`** (400 rows = 40 scans × σ ∈ {0, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8}): `file`, `session`, `sigma_px`,
  `score`, sub-scores, `coh_mid_nm`, `coh_coarse_nm`, `noise_sigma_nm`, `ncc_mid`, `Rq_T_nm`, `lapvar_T_nm2`, `brenner_T_nm2`,
  `snr_Rq`, distortion metrics (`rmse_T_nm`, `corr_T`, `ssim_full`, `ssim_mid`, `midband_rms_ratio`, `midband_corr`; at σ=0 set to
  0/1 identity), `oriented_*` metrics.
- **`feature_summary.csv`**: `feature`, `n`, `mean`, `std`, `min`, `p05`, `p25`, `median`, `p75`, `p95`, `max` over 40 clean scans.
- **`session_summary.csv`**: per session median/min/max for score, sub-scores, key features and baselines.
- **`cases.json`**: `extremes` (best_score, worst_score, highest_detail, lowest_detail, noisiest, quietest, lowest_consistency,
  highest_row_artifact), `named`, `adversarial_shared_stripe.levels`, `baseline_failure_examples`.
- **`summary.json`**: headline numbers (calibration, weights, real score quantiles, session medians, orientation, per-family levels,
  blur trajectories, baseline severity matrix, run info).

## `figures/data/` plot-ready source files

| File | Rows | Content / link to results |
|---|---|---|
| `fig01_source.csv` | 4 | Subset of `real_scores.csv` for the four displayed scans |
| `fig02_parameters.json` | – | Scoring parameters and calibration constants shown in the schematic |
| `fig03_source.csv` | 8 | Conditions shown in Figure 3 (Bob_A_19 clean + 7 corruptions) with score, sub-scores, key features |
| `fig04_source.csv` | 40 | `real_scores.csv` + orientation audit columns |
| `fig05_pooled_source.csv` | 37 | Copy of `corruption_summary.csv` |
| `fig05_session_source.csv` | 148 | Copy of `corruption_summary_by_session.csv` |
| `fig06_source.csv` | 30 | 5 metrics × 6 primary families: `median_rho`, `frac_clean_gt_at_max_level`, `max_level` |
| `fig07_source.csv` | 400 | Copy of `detail_preservation.csv` |
| `fig08_source.csv` | 6 | Panels (a)–(f): file, condition, level, score, sub-scores, key features, distortion metrics, note |
