# Stage 1 - full-dataset feature extraction report

## Population

| | |
|---|---|
| Trajectories | **77,184** |
| Detected positions | **19,948,158** |
| Movies | 274 |
| Wells | 23 |
| Experimental sessions | 3 |
| Extraction errors | **0** |
| State classification | `class_final`, analysis "All" |

### Single-state versus multi-state (measured, not extrapolated)

| | n | % |
|---|---:|---:|
| Single-state | 63,565 | 82.36 |
| **Multi-state** | **13,619** | **17.64** |

The pilot's 5,000-trajectory sample gave 18.16% multi-state; the full dataset
gives 17.64%.  The proportion is close, but the *absolute*
multi-state population grows from 908 to **13,619** trajectories, which is the
single largest analytical gain of the full dataset.

Multi-state prevalence by condition (itself a biological quantity):

                                              n_tracks  n_multistate  pct_multistate
cell_condition                                                                      
Calu-3 | NL63 | NL63 | active                     9867          1087           11.02
Calu-3 | NL63 | NL63 | inactive                   8604           950           11.04
Calu-3 | SARS-CoV-2 | Omicron BA.1 | na          11391          1915           16.81
Calu-3 | SARS-CoV-2 | Wuhan (ancestral) | na     15181          3557           23.43
LLC | NL63 | NL63 | active                        6349           450            7.09
LLC | NL63 | NL63 | inactive                      5958           496            8.32
LLC | SARS-CoV-2 | Wuhan (ancestral) | na        19834          5164           26.04

Occupied-state sets (top 12):

occupied_state_set
free                      33321
immobile                  21149
confined                   8277
confined+free              4136
immobile+free              3278
immobile+confined          3159
free+directed              1789
directed                    818
immobile+confined+free      668
confined+free+directed      214
immobile+free+directed      191
confined+directed           122

## Verification of the optimised extractor

The full-dataset extractor computes only the agreed manifest, reusing one MSD
table, one displacement array and one merged state sequence per trajectory.
Before any full run it was checked against the saved pilot feature tables on
633 trajectories drawn from 12 movies spanning every frame interval,
both cell lines and both replicates.

| | |
|---|---|
| Columns compared | **60** |
| Columns reproducing the pilot exactly | **60** |
| Maximum absolute difference | **0.000e+00** |
| Missing-value patterns identical | True |

Numerical values, missing-value patterns, support flags, units and track
identifiers all agree. Tolerance was rtol 1e-9, atol 1e-12.

## Runtime

Benchmark on 11 complete movies spanning short and long
trajectories, every frame interval, both cell lines and single- and
multi-state particles:

| | |
|---|---|
| Trajectories | 4,974 |
| Positions | 1,745,169 |
| Wall time | 159.0 s |
| Throughput | **31.3 trajectories/s**, 10,974 positions/s |
| I/O fraction | 0.8% |
| Bottleneck | **feature computation**, not I/O |
| Peak RSS (one worker) | ~350 MB |

Full run: 263 movies, 72,210
trajectories, 43.6 worker-minutes with 4 workers.

## Outputs

| File | Contents |
|---|---|
| `features/F1_primary.parquet` | 6 state-independent physical descriptors |
| `features/F2_primary.parquet` | 7 state-based descriptors |
| `features/F3_primary.parquet` | 5 temporal descriptors |
| `features/temporal_supplementary.parquet` | 103 supplementary temporal descriptors |
| `features/feature_QC.parquet` | 46 support, quality and localisation diagnostics |
| `features/trajectory_metadata.parquet` | 37 metadata fields |
| `features/feature_availability*.csv` | availability overall and by condition / well / session |
| `features/feature_correlations.csv` | Spearman matrix over 115 numeric descriptors |
| `features/feature_QC_correlations.csv` | every descriptor against every QC variable |
| `features/extraction_verification.csv` | the 60-column pilot reproduction check |
| `features/extraction_benchmark.csv`, `extraction_timing.csv` | runtime |
| `features/feature_extraction_errors.csv` | **empty - no trajectory failed** |

All tables are indexed by `track_id` and were checked for index equality
before assembly; row-position alignment is never used.

## Conventions preserved

* positions in um, time in s, D in um^2/s;
* `duration_s = (end_frame - start_frame) * frame_interval_s`;
* segment `start_idx`/`end_idx` are 1-based inclusive indices into the detected
  points, and adjacent segments share their boundary point;
* a lag-k displacement uses only pairs whose frame difference is exactly k;
  gaps may be spanned, coordinates are never interpolated;
* occupancies use elapsed observation time, and a run crossing an early/late
  boundary has its duration allocated between the windows by overlap;
* an undefined quantity stays missing.  A genuine zero count stays zero.  A
  conditional transition probability is missing when its denominator is zero.
  A trajectory with no observed immobilisation keeps a missing event time and
  an explicit `first_immobile_observed = False` flag rather than an invented
  time.

## Known limitation carried forward

`half_mobility_change_normalized`, the primary F3 mobility-change descriptor,
had the weakest perturbation reliability of any primary descriptor in the pilot
(RMSE/IQR 0.881).  It is retained here for comparability with the pilot, and
every result that depends on it should be read with that in mind.

Environment: {'python': '3.11.5', 'numpy': '1.26.4', 'pandas': '2.1.4', 'scipy': '1.12.0', 'sklearn': '1.2.2', 'hdbscan': 'unavailable', 'pyarrow': '14.0.2'}
