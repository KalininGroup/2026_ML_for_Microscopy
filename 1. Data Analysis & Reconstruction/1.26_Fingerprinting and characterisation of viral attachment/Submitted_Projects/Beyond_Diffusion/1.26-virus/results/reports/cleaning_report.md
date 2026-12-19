# Trajectory cleaning, quality control and dataset preparation

*Generated 2026-12-15 18:57 — single-virus tracking ML hackathon (SARS-CoV-2 surface dynamics).*

This report documents **data cleaning, QC and dataset preparation only**. No fingerprint extraction, dimensionality reduction or clustering was performed.

## 1. Configuration

All thresholds are centralised in `config/cleaning_config.json` and can be changed to re-run the pipeline unmodified.

```python
MIN_SPOTS                = 20
MIN_DURATION_S           = 0.25
MAX_GAP_FRAC             = 0.2
MAX_UNCLASSIFIED_FRAC    = 0.0

LOCAL_WINDOW_S           = 0.5
BAD_WINDOW_GAP_THRESHOLD = 0.3
MAX_BAD_WINDOW_FRAC      = 0.1
```

The local window size is computed **per movie** as `W = max(1, round(0.5 / frame_interval_s))`. Observed values: W=1 (703 tracks), W=10 (90 tracks), W=15 (5,688 tracks), W=21 (35,691 tracks), W=25 (56,666 tracks).

## 2. Technical data validation

Validation was performed at all three data levels **before** applying the cleaning thresholds. Every check is stored as its own Boolean column in `qc/trajectory_qc.parquet`; ambiguous inconsistencies are flagged, never silently corrected.

### 2.1 Checks that cause exclusion (`pass_technical_validation`)

| check | N_failing_all | N_failing_QC_passed | Pct_of_QC_passed |
|---|---|---|---|
| tech_track_id_unique | 0 | 0 | 0.00 |
| tech_frame_interval_valid | 0 | 0 | 0.00 |
| tech_frames_valid | 0 | 0 | 0.00 |
| tech_duration_nonneg | 0 | 0 | 0.00 |
| tech_duration_consistent | 0 | 0 | 0.00 |
| tech_min_two_spots | 0 | 0 | 0.00 |
| tech_spots_present | 0 | 0 | 0.00 |
| tech_n_spots_match | 0 | 0 | 0.00 |
| tech_no_duplicate_frames | 0 | 0 | 0.00 |
| tech_xy_finite | 0 | 0 | 0.00 |
| tech_time_finite | 0 | 0 | 0.00 |
| tech_time_ordered | 0 | 0 | 0.00 |
| tech_expected_frames_valid | 0 | 0 | 0.00 |
| tech_frac_in_range | 0 | 0 | 0.00 |
| tech_frac_sums_to_one | 1 | 1 | 0.00 |
| tech_segments_present | 0 | 0 | 0.00 |
| tech_segment_classes_valid | 1 | 1 | 0.00 |
| tech_segment_coverage | 0 | 0 | 0.00 |
| tech_segment_npoints_consistent | 0 | 0 | 0.00 |
| tech_segment_frames_match_spots | 0 | 0 | 0.00 |

### 2.2 Advisory checks (reported, never cause exclusion)

| check | N_failing_all | N_failing_QC_passed | Pct_of_QC_passed |
|---|---|---|---|
| adv_n_gaps_matches_metadata | 0 | 0 | 0.00 |
| adv_start_end_frame_match_spots | 0 | 0 | 0.00 |
| adv_time_matches_frame_times | 0 | 0 | 0.00 |
| adv_spot_order_sorted_in_file | 0 | 0 | 0.00 |
| adv_n_segments_matches_metadata | 0 | 0 | 0.00 |
| adv_frac_unclassified_matches_segments | 19 | 19 | 0.02 |
| adv_frac_had_nan | 3,246 | 3,246 | 3.31 |

### 2.3 Detected inconsistencies

- **1 QC-passed trajectory failed essential technical validation.** Failing checks: `tech_frac_sums_to_one` (1), `tech_segment_classes_valid` (1)
- **1 `All` segment(s) carry an invalid `class_final` label** (['not_in_resu']), affecting 1 trajectory(ies) (e.g. `Calu3_D2_W1_30min_m03_t00064`). These come from the known reclassification-matching failure noted by the organisers for movie `Calu3_D2_W1_30min_m03`. The affected trajectories have all state occupancy fractions equal to 0, fail `tech_frac_sums_to_one` and `tech_segment_classes_valid`, and are excluded. They are flagged, not corrected.
- **3,246 QC-passed trajectories have NaN in at least one `frac_*` column.** For every one of them the remaining fractions sum to exactly 1.0, so NaN encodes *state absent* rather than a missing measurement. With `treat_nan_frac_as_zero = True` these NaNs are read as 0.0. 1,565 of them have NaN specifically in `frac_unclassified`; this is the single largest source of divergence from the provisional reference counts (see section 4.1).
- **Independent recomputation of the unclassified fraction** from the `All` segment table (point-interval weighted) agrees with the organisers' `frac_unclassified` within 0.02 for 98,116 / 98,135 QC-passed trajectories (19 divergent).
- **Fluorescence**: intensity/SNR/quality columns are absent or partial for the movies flagged `qc_intensity = none/partial` by the organisers. Missing fluorescence never causes exclusion (it is not used by the motion-based fingerprint) and all original fluorescence columns are preserved in the exported spot files.
- **All 275 spot files were read successfully**; no file-reading error occurred and no movie was skipped.

## 3. Missing-frame analysis

Missing detections are absent from the spot tables (they are **not** NaN rows). For every trajectory the gap quantities were recomputed independently from the actual frame sequence and compared with the organisers' `n_gaps` column:

```python
expected_frames = end_frame - start_frame + 1
missing_frames  = expected_frames - n_spots
gap_fraction    = missing_frames / expected_frames
```

- Recomputed `missing_frames` agrees with the organisers' `n_gaps` for 98,135 / 98,135 QC-passed trajectories (0 discrepancies).
- First/last detected frame recomputed from the spot sequence agrees with `start_frame`/`end_frame` for 98,135 / 98,135 trajectories.
- `n_spots` agrees with the actual number of spot rows for 98,135 / 98,135 trajectories.
- Global gap fraction (QC-passed): median 0.0541, mean 0.0819, p90 0.2105; 20,228 trajectories (20.61%) are completely gap-free.
- Retained per-trajectory QC metrics: `expected_frames`, `n_spots_obs`, `missing_frames`, `gap_fraction`, `max_consec_missing`, `max_step_s`, `n_gap_events`, `longest_run_frames`, `longest_run_s`, `n_valid_pairs`, `n_valid_triplets` (all in `qc/trajectory_qc.parquet`). No additional filtering threshold was applied to these.

### 3.1 Local gap density

For each trajectory the complete expected frame sequence between first and last detection is built as `0 = detected`, `1 = missing`. A window of `W` frames is slid **one frame at a time**; only complete windows are evaluated. A window is *bad* when `local_gap_fraction > 0.3`.

| local_gap_status | N_QC_passed | Pct_of_QC_passed | N_retained | passes_local_gap_criterion |
|---|---|---|---|---|
| evaluated | 93,578 | 95.36 | 75,688 | if bad_window_fraction <= 0.1 |
| too_short | 4,557 | 4.64 | 1,496 | yes (not evaluable) |
| no_spot_data | 0 | 0.00 | 0 | no |
| invalid_spot_data | 0 | 0.00 | 0 | no |

Trajectories with `expected_frames < W` cannot be evaluated. These are marked `local_gap_status == 'too_short'`, receive NaN local-gap metrics, and are **allowed to pass** the local-gap criterion (to avoid introducing a second duration threshold). Trajectories whose local-gap computation failed because of missing or invalid spot data (`no_spot_data` / `invalid_spot_data`) are **not** auto-accepted.

## 4. Overall retention

| metric | value | note |
|---|---|---|
| total original trajectories | 98,838 |  |
| passing organisers' QC | 98,135 | 99.29% of original |
| retained after all cleaning | 77,184 | 78.09% of original | 78.65% of QC-passed |
| excluded | 21,654 | 21.91% of original |
| retained landing trajectories | 69,822 | 90.46% of retained |
| retained non-landing trajectories | 7,362 | 9.54% of retained |
| retained DC-MSS segments (All) | 163,849 |  |
| retained DC-MSS segments (Land) | 104,923 |  |
| retained detected positions (spots) | 19,948,158 |  |
| movies with exported spots | 274 |  |
| spot files that errored | 0 |  |

### 4.1 Comparison with the provisional reference counts

| quantity | reference (provisional) | this pipeline | difference | relative difference |
|---|---|---|---|---|
| QC-passed trajectories before additional cleaning | 98,135 | 98,135 | 0 | +0.00% |
| retained trajectories | 75,808 | 77,184 | 1,376 | +1.82% |
| retained landing trajectories | 68,536 | 69,822 | 1,286 | +1.88% |
| retained non-landing trajectories | 7,272 | 7,362 | 90 | +1.24% |

- **The difference is fully explained by the handling of NaN `frac_unclassified`.** The reference counts were produced with a *strict* test in which a NaN `frac_unclassified` fails the criterion. Re-running this pipeline with that strict rule (`treat_nan_frac_as_zero: false`, verified by an actual re-run) reproduces the reference counts to within 0.01%:

| quantity | reference (provisional) | strict-NaN re-run | difference |
|---|---|---|---|
| retained trajectories | 75,808 | 75,815 | 7 |
| retained landing trajectories | 68,536 | 68,544 | 8 |
| retained non-landing trajectories | 7,272 | 7,271 | -1 |

- The 1,369 affected trajectories have NaN in `frac_unclassified` while their remaining occupancy fractions already sum to exactly 1.0 — they contain no unclassified points at all. We therefore keep `treat_nan_frac_as_zero = True`: the NaN demonstrably encodes *state absent*, not *not measured*, and the strict rule would silently discard fully classified trajectories. Set `treat_nan_frac_as_zero: false` in the config to reproduce the strict behaviour exactly.
- The residual difference of a handful of trajectories comes from the essential technical-validation step and the independently verified gap quantities, neither of which was part of the provisional exploratory count. No implementation detail was tuned to hit the reference numbers.

### 4.2 Impact of individual cleaning criteria

Sequential filtering order (also used for the primary exclusion reason): `pass_qc` → `pass_technical_validation` → `pass_min_spots` → `pass_min_duration` → `pass_global_gap` → `pass_unclassified` → `pass_local_gap`.

| order | criterion | description | N_failing_independently | Pct_failing_independently | N_remaining_after_sequential | Cumulative_retention_pct_of_original | Cumulative_retention_pct_of_qc_passed |
|---|---|---|---|---|---|---|---|
| 1 | pass_qc | organiser QC (qc_pass == False) | 703 | 0.71 | 98,135 | 99.29 | 100.00 |
| 2 | pass_technical_validation | failed essential technical validation | 1 | 0.00 | 98,134 | 99.29 | 100.00 |
| 3 | pass_min_spots | fewer than MIN_SPOTS detected positions | 4,131 | 4.18 | 94,003 | 95.11 | 95.79 |
| 4 | pass_min_duration | observation duration below MIN_DURATION_S | 194 | 0.20 | 94,003 | 95.11 | 95.79 |
| 5 | pass_global_gap | global missing-frame fraction above MAX_GAP_FRAC | 10,943 | 11.07 | 84,469 | 85.46 | 86.07 |
| 6 | pass_unclassified | unclassified motion fraction above MAX_UNCLASSIFIED_FRAC | 8,200 | 8.30 | 80,645 | 81.59 | 82.18 |
| 7 | pass_local_gap | bad-window fraction above MAX_BAD_WINDOW_FRAC (or local gap not computable) | 11,545 | 11.68 | 77,184 | 78.09 | 78.65 |

A trajectory can fail several criteria at once; `qc/trajectory_qc.parquet` stores **all** applicable reasons in `exclusion_reasons`, the count in `n_failed_criteria` and the first failure in the documented order in `primary_exclusion_reason`.

| criterion | N_failing_any | description | N_primary | Pct_of_excluded_primary |
|---|---|---|---|---|
| pass_qc | 703 | organiser QC (qc_pass == False) | 703 | 3.25 |
| pass_technical_validation | 1 | failed essential technical validation | 1 | 0.00 |
| pass_min_spots | 4,131 | fewer than MIN_SPOTS detected positions | 4,131 | 19.08 |
| pass_min_duration | 194 | observation duration below MIN_DURATION_S | 0 | 0.00 |
| pass_global_gap | 10,943 | global missing-frame fraction above MAX_GAP_FRAC | 9,534 | 44.03 |
| pass_unclassified | 8,200 | unclassified motion fraction above MAX_UNCLASSIFIED_FRAC | 3,824 | 17.66 |
| pass_local_gap | 11,545 | bad-window fraction above MAX_BAD_WINDOW_FRAC (or local gap not computable) | 3,461 | 15.98 |

### 4.3 Retention by well

See `qc/retention_by_well.csv` and `reports/figures/retention_by_well_qc.png`.

| well_id | cell_line | variant | virus_state | replicate | N_original | N_qc_passed | N_retained | N_excluded | Retained_pct_original | Retained_pct_qc | N_landing | N_non_landing | Landing_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Calu3_D1_W1 | Calu-3 | Wuhan (ancestral) | na | D1 | 2,929 | 2,929 | 2,635 | 294 | 89.96 | 89.96 | 2,428 | 207 | 92.14 |
| Calu3_D1_W2 | Calu-3 | Wuhan (ancestral) | na | D1 | 5,492 | 5,492 | 4,542 | 950 | 82.70 | 82.70 | 4,289 | 253 | 94.43 |
| Calu3_D1_W3 | Calu-3 | NL63 | inactive | D1 | 2,419 | 2,419 | 2,087 | 332 | 86.28 | 86.28 | 1,998 | 89 | 95.74 |
| Calu3_D1_W4 | Calu-3 | NL63 | inactive | D1 | 2,362 | 2,362 | 1,704 | 658 | 72.14 | 72.14 | 1,565 | 139 | 91.84 |
| Calu3_D1_W5 | Calu-3 | NL63 | active | D1 | 2,462 | 2,462 | 1,883 | 579 | 76.48 | 76.48 | 1,818 | 65 | 96.55 |
| Calu3_D1_W6 | Calu-3 | NL63 | active | D1 | 3,138 | 3,138 | 2,491 | 647 | 79.38 | 79.38 | 2,426 | 65 | 97.39 |
| Calu3_D1_W7 | Calu-3 | Omicron BA.1 | na | D1 | 4,117 | 4,117 | 3,611 | 506 | 87.71 | 87.71 | 3,472 | 139 | 96.15 |
| Calu3_D1_W8 | Calu-3 | Omicron BA.1 | na | D1 | 2,867 | 2,867 | 2,526 | 341 | 88.11 | 88.11 | 2,441 | 85 | 96.63 |
| Calu3_D2_W1 | Calu-3 | Wuhan (ancestral) | na | D2 | 5,927 | 5,927 | 5,204 | 723 | 87.80 | 87.80 | 4,563 | 641 | 87.68 |
| Calu3_D2_W2 | Calu-3 | Wuhan (ancestral) | na | D2 | 3,135 | 3,135 | 2,800 | 335 | 89.31 | 89.31 | 2,405 | 395 | 85.89 |
| Calu3_D2_W3 | Calu-3 | NL63 | inactive | D2 | 3,882 | 3,882 | 3,077 | 805 | 79.26 | 79.26 | 2,863 | 214 | 93.05 |
| Calu3_D2_W4 | Calu-3 | NL63 | inactive | D2 | 2,333 | 2,333 | 1,736 | 597 | 74.41 | 74.41 | 1,646 | 90 | 94.82 |
| Calu3_D2_W5 | Calu-3 | NL63 | active | D2 | 4,628 | 4,628 | 3,550 | 1,078 | 76.71 | 76.71 | 3,253 | 297 | 91.63 |
| Calu3_D2_W6 | Calu-3 | NL63 | active | D2 | 2,465 | 2,465 | 1,943 | 522 | 78.82 | 78.82 | 1,808 | 135 | 93.05 |
| Calu3_D2_W7 | Calu-3 | Omicron BA.1 | na | D2 | 4,896 | 4,896 | 3,795 | 1,101 | 77.51 | 77.51 | 3,488 | 307 | 91.91 |
| Calu3_D2_W8 | Calu-3 | Omicron BA.1 | na | D2 | 1,949 | 1,949 | 1,459 | 490 | 74.86 | 74.86 | 1,354 | 105 | 92.80 |
| LLC_D1_W1 | LLC | Wuhan (ancestral) | na | D1 | 13,067 | 12,364 | 10,668 | 2,399 | 81.64 | 86.28 | 9,028 | 1,640 | 84.63 |
| LLC_D1_W2 | LLC | Wuhan (ancestral) | na | D1 | 6,587 | 6,587 | 5,826 | 761 | 88.45 | 88.45 | 4,954 | 872 | 85.03 |
| LLC_D1_W3 | LLC | Wuhan (ancestral) | na | D1 | 3,883 | 3,883 | 3,340 | 543 | 86.02 | 86.02 | 2,694 | 646 | 80.66 |
| LLC_D1_W4 | LLC | NL63 | active | D1 | 7,191 | 7,191 | 3,704 | 3,487 | 51.51 | 51.51 | 3,336 | 368 | 90.06 |
| LLC_D1_W6 | LLC | NL63 | inactive | D1 | 5,673 | 5,673 | 3,621 | 2,052 | 63.83 | 63.83 | 3,335 | 286 | 92.10 |
| LLC_D1_W7 | LLC | NL63 | inactive | D1 | 3,644 | 3,644 | 2,337 | 1,307 | 64.13 | 64.13 | 2,133 | 204 | 91.27 |
| LLC_D1_W8 | LLC | NL63 | active | D1 | 3,792 | 3,792 | 2,645 | 1,147 | 69.75 | 69.75 | 2,525 | 120 | 95.46 |

- Retention (% of QC-passed) ranges from **51.5% (LLC_D1_W4, NL63/active)** to **90.0% (Calu3_D1_W1, Wuhan (ancestral))**, median 79.3%, spread 38.5 percentage points.
- Because well-to-well retention is not uniform, any later between-condition comparison should be checked against the well-to-well spread rather than pooled across wells.

### 4.4 Retention by experimental condition

| cell_line | variant | virus_state | N_original | N_qc_passed | N_retained | N_excluded | Retained_pct_original | Retained_pct_qc | N_landing | N_non_landing | Landing_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Calu-3 | NL63 | active | 12,693 | 12,693 | 9,867 | 2,826 | 77.74 | 77.74 | 9,305 | 562 | 94.30 |
| Calu-3 | NL63 | inactive | 10,996 | 10,996 | 8,604 | 2,392 | 78.25 | 78.25 | 8,072 | 532 | 93.82 |
| Calu-3 | Omicron BA.1 | na | 13,829 | 13,829 | 11,391 | 2,438 | 82.37 | 82.37 | 10,755 | 636 | 94.42 |
| Calu-3 | Wuhan (ancestral) | na | 17,483 | 17,483 | 15,181 | 2,302 | 86.83 | 86.83 | 13,685 | 1,496 | 90.15 |
| LLC | NL63 | active | 10,983 | 10,983 | 6,349 | 4,634 | 57.81 | 57.81 | 5,861 | 488 | 92.31 |
| LLC | NL63 | inactive | 9,317 | 9,317 | 5,958 | 3,359 | 63.95 | 63.95 | 5,468 | 490 | 91.78 |
| LLC | Wuhan (ancestral) | na | 23,537 | 22,834 | 19,834 | 3,703 | 84.27 | 86.86 | 16,676 | 3,158 | 84.08 |

### 4.5 Retention by other strata

**retention by experiment day**

| experiment | cell_line | replicate | N_original | N_qc_passed | N_retained | N_excluded | Retained_pct_original | Retained_pct_qc | N_landing | N_non_landing | Landing_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 240228_LLC_D1 | LLC | D1 | 43,837 | 43,134 | 32,141 | 11,696 | 73.32 | 74.51 | 28,005 | 4,136 | 87.13 |
| 240305_Calu3_D1 | Calu-3 | D1 | 25,786 | 25,786 | 21,479 | 4,307 | 83.30 | 83.30 | 20,437 | 1,042 | 95.15 |
| 240313_Calu3_D2 | Calu-3 | D2 | 29,215 | 29,215 | 23,564 | 5,651 | 80.66 | 80.66 | 21,380 | 2,184 | 90.73 |

**retention by acq window**

| acq_window | N_original | N_qc_passed | N_retained | N_excluded | Retained_pct_original | Retained_pct_qc | N_landing | N_non_landing | Landing_pct |
|---|---|---|---|---|---|---|---|---|---|
| 30min | 20,229 | 20,229 | 14,775 | 5,454 | 73.04 | 73.04 | 12,854 | 1,921 | 87.00 |
| 60min | 4,074 | 4,074 | 3,504 | 570 | 86.01 | 86.01 | 2,923 | 581 | 83.42 |
| t0 | 74,535 | 73,832 | 58,905 | 15,630 | 79.03 | 79.78 | 54,045 | 4,860 | 91.75 |

**retention by frame interval**

| frame_interval_ms_rounded | N_original | N_qc_passed | N_retained | N_excluded | Retained_pct_original | Retained_pct_qc | N_landing | N_non_landing | Landing_pct |
|---|---|---|---|---|---|---|---|---|---|
| 20.00 | 56,666 | 56,666 | 42,579 | 14,087 | 75.14 | 75.14 | 37,635 | 4,944 | 88.39 |
| 24.00 | 35,691 | 35,691 | 29,916 | 5,775 | 83.82 | 83.82 | 27,846 | 2,070 | 93.08 |
| 33.00 | 5,688 | 5,688 | 4,642 | 1,046 | 81.61 | 81.61 | 4,311 | 331 | 92.87 |
| 50.00 | 90 | 90 | 47 | 43 | 52.22 | 52.22 | 30 | 17 | 63.83 |
| 1000.00 | 703 | 0 | 0 | 703 | 0.00 |  | 0 | 0 |  |

**retention by motion state**

| dominant_state | N_original | N_qc_passed | N_retained | N_excluded | Retained_pct_original | Retained_pct_qc | N_landing | N_non_landing | Landing_pct |
|---|---|---|---|---|---|---|---|---|---|
| confined | 13,919 | 13,904 | 11,491 | 2,428 | 82.56 | 82.65 | 10,874 | 617 | 94.63 |
| directed | 1,159 | 1,158 | 1,099 | 60 | 94.82 | 94.91 | 1,075 | 24 | 97.82 |
| free | 42,219 | 42,125 | 38,870 | 3,349 | 92.07 | 92.27 | 37,908 | 962 | 97.53 |
| immobile | 37,388 | 36,796 | 25,724 | 11,664 | 68.80 | 69.91 | 19,965 | 5,759 | 77.61 |
| none | 1 | 1 | 0 | 1 | 0.00 | 0.00 | 0 | 0 |  |
| unclassified | 4,152 | 4,151 | 0 | 4,152 | 0.00 | 0.00 | 0 | 0 |  |

**retention by landing status**

| in_land_analysis | N_original | N_qc_passed | N_retained | N_excluded | Retained_pct_original | Retained_pct_qc | N_landing | N_non_landing | Landing_pct |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 9,631 | 9,417 | 7,362 | 2,269 | 76.44 | 78.18 | 0 | 7,362 | 0.00 |
| 1 | 89,207 | 88,718 | 69,822 | 19,385 | 78.27 | 78.70 | 69,822 | 0 | 100.00 |

Per-movie retention is in `qc/retention_by_movie.csv` (275 rows).

### 4.6 Distributions before vs after cleaning

See `reports/figures/before_after_distributions.png`.

| variable | label | population | n | mean | std | min | p25 | median | p75 | p90 | p99 | max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n_spots | number of detected positions | before (QC-passed) | 98,135 | 263.68 | 628.31 | 2.00 | 34.00 | 57.00 | 116.00 | 548.00 | 2994.00 | 2994.00 |
| n_spots | number of detected positions | after (retained) | 77,184 | 258.45 | 599.18 | 20.00 | 38.00 | 62.00 | 125.00 | 538.00 | 2994.00 | 2994.00 |
| duration_s | observation duration (s) | before (QC-passed) | 98,135 | 5.75 | 13.16 | 0.02 | 0.84 | 1.38 | 2.72 | 11.97 | 59.77 | 59.92 |
| duration_s | observation duration (s) | after (retained) | 77,184 | 5.64 | 12.63 | 0.38 | 0.88 | 1.46 | 2.90 | 11.76 | 59.77 | 59.92 |
| gap_fraction | global missing-frame fraction | before (QC-passed) | 98,135 | 0.08 | 0.09 | 0.00 | 0.01 | 0.05 | 0.13 | 0.21 | 0.35 | 0.53 |
| gap_fraction | global missing-frame fraction | after (retained) | 77,184 | 0.06 | 0.05 | 0.00 | 0.00 | 0.04 | 0.09 | 0.14 | 0.19 | 0.20 |
| max_consec_missing | maximum consecutive missing frames | before (QC-passed) | 98,135 | 2.09 | 1.48 | 0.00 | 1.00 | 2.00 | 3.00 | 4.00 | 4.00 | 4.00 |
| max_consec_missing | maximum consecutive missing frames | after (retained) | 77,184 | 1.86 | 1.42 | 0.00 | 1.00 | 2.00 | 3.00 | 4.00 | 4.00 | 4.00 |
| max_local_gap_density | maximum local gap density | before (QC-passed) | 93,578 | 0.17 | 0.14 | 0.00 | 0.04 | 0.14 | 0.28 | 0.36 | 0.52 | 0.73 |
| max_local_gap_density | maximum local gap density | after (retained) | 75,688 | 0.13 | 0.11 | 0.00 | 0.04 | 0.12 | 0.20 | 0.29 | 0.43 | 0.70 |
| bad_window_fraction | bad-window fraction | before (QC-passed) | 93,578 | 0.05 | 0.17 | 0.00 | 0.00 | 0.00 | 0.00 | 0.16 | 1.00 | 1.00 |
| bad_window_fraction | bad-window fraction | after (retained) | 75,688 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.08 | 0.10 |
| frac_unclassified_used | unclassified fraction | before (QC-passed) | 98,135 | 0.05 | 0.20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| frac_unclassified_used | unclassified fraction | after (retained) | 77,184 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| n_segments_all | number of DC-MSS segments (All) | before (QC-passed) | 98,135 | 2.31 | 4.01 | 1.00 | 1.00 | 1.00 | 2.00 | 4.00 | 23.00 | 43.00 |
| n_segments_all | number of DC-MSS segments (All) | after (retained) | 77,184 | 2.12 | 3.34 | 1.00 | 1.00 | 1.00 | 2.00 | 3.00 | 19.00 | 34.00 |
| in_land_analysis | landing status | before (QC-passed) | 98,135 | 0.90 |  | 0.00 |  |  |  |  |  | 1.00 |
| in_land_analysis | landing status | after (retained) | 77,184 | 0.90 |  | 0.00 |  |  |  |  |  | 1.00 |

## 5. Segment-level quality control

The original DC-MSS segmentation is **preserved unchanged**. No segmentation, diffusion coefficient or classification was recomputed; no coordinate was interpolated; no trajectory was split, merged or truncated. Both `class_dcmss` and `class_final` are kept, with `class_final` as the default state representation, and consecutive same-state segments are left unmerged.

Per-segment gap metrics were computed for **both** the `All` and `Land` segmentations and stored in `qc/segment_qc.parquet`. **No segment is excluded on a gap threshold** — the metrics are retained for feature-specific QC later.

| segmentation | N_segments | N_with_missing_frames | Pct_with_missing_frames | median_gap_fraction | p90_gap_fraction | median_max_consec_missing | N_local_gap_evaluable |
|---|---|---|---|---|---|---|---|
| All | 231,288 | 98,093 | 42.41 | 0.00 | 0.15 | 0.00 | 206,371 |
| Land | 137,148 | 88,614 | 64.61 | 0.04 | 0.20 | 1.00 | 123,603 |
| All (retained tracks only) | 163,849 | 73,829 | 45.06 | 0.00 | 0.12 | 0.00 | 153,560 |

## 6. Landing trajectories and the All vs Land segmentation

| metric | value | note |
|---|---|---|
| original landing trajectories | 89,207 | 90.26% of all original |
| QC-passed landing trajectories | 88,718 |  |
| retained landing trajectories (Dataset B / C) | 69,822 | 78.27% of original landing | 78.70% of QC-passed landing |
| original non-landing trajectories | 9,631 | 9.74% of all original |
| retained non-landing trajectories | 7,362 |  |
| landing tracks with both All and Land segmentation | 89,207 | 100.00% of landing |
| landing tracks missing a Land segmentation | 0 |  |
| landing tracks with IDENTICAL All vs Land segmentation | 83,312 | 93.39% of those with both |
| landing tracks with DIFFERING All vs Land segmentation | 5,895 | 6.61% of those with both |
| landing tracks where the unclassified fraction differs | 0 |  |

### 6.1 All vs Land comparison

For every landing trajectory the `All` and `Land` segmentations were compared on segment count, boundaries (`start_idx`, `end_idx`, `start_frame`, `end_frame`, `n_points`), both classifications, `D`, `conf_radius`, `mss_slope`, `duration_s`, segment centres and all generalised moments, with relative tolerance 1e-06 / absolute tolerance 1e-12.

| comparison | N | Pct_of_comparable |
|---|---|---|
| class_final differs | 5,895 | 6.61 |
| gen_D_moment3 differs | 1 | 0.00 |
| scaling_power_moment5 differs | 1 | 0.00 |
| scaling_power_moment4 differs | 1 | 0.00 |
| scaling_power_moment3 differs | 1 | 0.00 |
| scaling_power_moment2 differs | 1 | 0.00 |
| scaling_power_moment1 differs | 1 | 0.00 |
| gen_D_moment6 differs | 1 | 0.00 |
| gen_D_moment5 differs | 1 | 0.00 |
| gen_D_moment4 differs | 1 | 0.00 |
| scaling_power_moment6 differs | 1 | 0.00 |
| gen_D_moment2 differs | 1 | 0.00 |
| gen_D_moment1 differs | 1 | 0.00 |
| center_y differs | 1 | 0.00 |
| center_x differs | 1 | 0.00 |
| mss_slope differs | 1 | 0.00 |
| conf_radius differs | 1 | 0.00 |
| D differs | 1 | 0.00 |
| class_dcmss differs | 1 | 0.00 |
| segment count differs | 0 | 0.00 |

- 89,207 landing trajectories have both segmentations; 83,312 (93.39%) are identical within tolerance and 5,895 (6.61%) differ in at least one compared quantity.
- **The difference is almost entirely in `class_final`, not in the underlying DC-MSS result.** Segment boundaries and counts are identical for every comparable trajectory; `class_final` differs for 5,895 trajectories while `class_dcmss` differs for only 1 and `D` for only 1. Every discrepancy is a confined <-> immobile swap, i.e. it originates in the organisers' reclassification step ("confined segments with D below a threshold are relabelled immobile"), not in DC-MSS itself.
- That reclassification threshold is **data-driven and applied per movie *and* per analysis**: within a movie the boundary is clean (max D of reclassified segments < min D of kept-confined segments) for 254/254 movies in `All` and 206/206 in `Land`, but its effective level differs between the two analyses: 69.7% of DC-MSS-confined segments are relabelled immobile under `All` versus only 23.8% under `Land`, with identical D values. Because the Land analysis contains a different track population, the derived threshold shifts.
- **Consequence:** `class_final` from the `Land` segmentation is *not* directly comparable with `class_final` from `All`. This is a strong practical reason to use `All` as the common reference, and any future landing-specific analysis that uses `segments_land.parquet` should either stay internally consistent or fall back on `class_dcmss`.
- 0 landing trajectories have a different unclassified fraction under the two segmentations (the reclassification never creates or removes unclassified segments). This is recorded in `qc/all_vs_land_comparison.csv` and flagged, and it did **not** change the membership of the cleaned landing population.
- The two segmentations must therefore not be assumed interchangeable.

**Reclassification diagnostics (confined -> immobile, by analysis):**

| analysis | N_confined_dcmss | N_reclassified_to_immobile | Pct_reclassified | median_per_movie_reclassified_pct | N_movies_with_both_classes | N_movies_with_clean_D_boundary | global_max_D_reclassified | global_min_D_kept_confined |
|---|---|---|---|---|---|---|---|---|
| All | 71,780 | 50,026 | 69.6935 | 48.2993 | 254 | 254 | 0.00862913 | 0.000431746 |
| Land | 36,730 | 8,749 | 23.8198 | 15.1042 | 206 | 206 | 0.00858258 | 2.74422e-05 |

The **`All` segmentation is the common reference** for all primary cleaned datasets, so that the general and landing populations stay comparable. The original `Land` segmentation is preserved separately in `datasets/landing/segments_land.parquet` for landing-specific and sensitivity analyses. Landing membership was **not** changed by any difference between the two segmentations.

## 7. Final datasets

| dataset | population | N_tracks | N_segments | segmentation | file |
|---|---|---|---|---|---|
| A - general | all trajectories passing cleaning | 77,184 | 163,849 | All | datasets/all/ |
| B - landing subset of A | A & in_land_analysis == True | 69,822 | 104,923 | All (same as A) | datasets/manifests/dataset_B_track_ids.parquet |
| C - landing-specific | cleaned landing trajectories | 69,822 | 104,923 | All (reference) + Land (preserved) | datasets/landing/ |
| complementary - non-landing | A & in_land_analysis == False | 7,362 | 58,926 | All | datasets/manifests/non_landing_track_ids.parquet |

```text
cleaned_data/
    config/
        cleaning_config.json  (1 kB)
    datasets/
        all/
            segments.parquet  (33.0 MB)
            tracks.parquet  (11.6 MB)
        landing/
            segments_all.parquet  (21.9 MB)
            segments_land.parquet  (21.9 MB)
            tracks.parquet  (10.5 MB)
        manifests/
            dataset_A_track_ids.parquet  (1.1 MB)
            dataset_B_track_ids.parquet  (953 kB)
            dataset_C_track_ids.parquet  (953 kB)
            non_landing_track_ids.parquet  (157 kB)
    qc/
        all_vs_land_comparison.csv  (21.4 MB)
        before_after_distributions.csv  (3 kB)
        cleaning_summary.csv  (1 kB)
        criterion_impact.csv  (1 kB)
        exclusion_reasons.csv  (1 kB)
        landing_summary.csv  (1 kB)
        reclassification_diagnostics.csv  (0 kB)
        retention_by_acq_window.csv  (0 kB)
        retention_by_condition.csv  (1 kB)
        retention_by_experiment_day.csv  (0 kB)
        retention_by_frame_interval.csv  (1 kB)
        retention_by_landing_status.csv  (0 kB)
        retention_by_motion_state.csv  (1 kB)
        retention_by_movie.csv  (36 kB)
        retention_by_well.csv  (3 kB)
        segment_qc.parquet  (16.8 MB)
        spot_export_manifest.csv  (14 kB)
        trajectory_qc.parquet  (15.1 MB)
    reports/
        figures/
            before_after_distributions.png  (176 kB)
            criterion_impact.png  (135 kB)
            gap_diagnostics.png  (70 kB)
            retention_by_condition.png  (36 kB)
            retention_by_well_original.png  (192 kB)
            retention_by_well_qc.png  (195 kB)
            segment_gap_qc.png  (83 kB)
    spots/
        <274 per-movie spot files>  (1098.6 MB total)
```

### 7.1 Internal consistency verification

- OK   Dataset A track_ids are unique (77,184).
- OK   Dataset B is an exact subset of Dataset A (69,822 of 77,184).
- OK   Dataset C has the same trajectory population as Dataset B (69,822).
- OK   Landing (69,822) + non-landing (7,362) partition Dataset A exactly.
- OK   Every Dataset A trajectory has >=1 All segment and every segment maps to a Dataset A trajectory.
- OK   Every preserved Land segment belongs to a cleaned landing trajectory (69,822 tracks).
- OK   Dataset A/B segments all come from the 'All' reference segmentation.
- OK   segments_land.parquet contains only the original 'Land' segmentation.
- OK   Exported spot files cover exactly the Dataset A trajectories (77,184 track_ids, 19,948,158 spots).
- OK   Exported spot counts match `n_spots` for every retained trajectory.
- OK   `time_since_first_detection_s` is 0 at first detection and never negative.
- OK   No spot file errored during export (275 movies processed).
- OK   The trajectory QC table contains every original trajectory (98,838 rows, retained and excluded).

## 8. Methodological limitations

1. The selected thresholds are provisional exploratory thresholds, not experimentally validated measurement-reliability limits. They are centralised in `config/cleaning_config.json` and are intended to be varied in the planned sensitivity analysis.
2. The handling of missing detections in the original MATLAB DC-MSS implementation is unknown: we do not know whether actual elapsed times were used, whether successive detected positions were treated as equally spaced, whether missing coordinates were interpolated, or whether a gap-aware MSD was used.
3. The existing diffusion coefficients exhibit a positive association with the missing-frame fraction. This may reflect computational bias, tracking errors, localisation uncertainty or genuine physical differences. The original D values must not be assumed unbiased or treated as physical ground truth.
4. Short trajectories may provide insufficient information for certain future physical descriptors; the retained population still contains trajectories close to the 20-point minimum.
5. Trajectory duration and the number of DC-MSS segments are strongly associated, so segment-count-based descriptors are confounded by observation duration.
6. Strict minimum-length filtering disproportionately excludes NL63 trajectories, which is why permissive length thresholds were chosen.
7. Restrictive gap filtering can change the representation of different motion states (immobile- and confined-dominant trajectories are affected most).
8. Different acquisition frame intervals (≈0.020, 0.024, 0.033, 0.050 s) can affect physical motion descriptors and the DC-MSS classification itself.
9. Motion states during missing observations are not experimentally known; segments are allowed to span missing frames and no state is assigned to those frames.
10. Trajectory duration is an observation duration, not necessarily the true virus-cell interaction duration (photobleaching, defocusing and tracking breaks truncate it).
11. Landing events represent first detection during recording and do not necessarily correspond to confirmed molecular attachment.
12. Cell line and experimental day are confounded: LLC was imaged in one experiment, Calu-3 in two others.
13. Individual trajectories from the same movie or well are not statistically independent; well-level or movie-level aggregation is required for inference.
14. Trajectories shorter than the local-gap window (expected_frames < W) are retained without local-gap evaluation if they pass all other criteria; they are explicitly flagged with `local_gap_status == 'too_short'`.

## 9. Next steps (not performed here)

Fingerprint extraction, feature scaling, PCA/UMAP, clustering and biological interpretation are deliberately **out of scope** of this stage. The sensitivity grid reserved for the next stage is stored in `vtclean/config.py` (`SENSITIVITY_GRID`).
