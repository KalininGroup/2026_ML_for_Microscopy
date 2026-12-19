# Challenge 2.4 (L2 / calibration_dev / pinned_oracle) Run Summary

> Digital-twin disclosure (B-8): Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin ColumnOracle simulator (or FakeSentinelColumnOracle in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

- **Commit:** `b7134f1a9790b2d9ce336aba6924cfa52c2ae2bd`
- **Command:** `python scripts/run_column_2_4.py --manifest manifest_l2_calibration_dev.json --level L2 --seeds 120 121 122 123 124 125 126 127 128 129 --arms nominal_design l2_rk4_fixed_sweep l2_rk4_static_fisher --max-acquisitions 140 --exposure-s 0.01 --numba-threads 4 --workers 10 --timeout-s 1800 --policy-path src/mic_agent/policies/column_l2_rk4.py --expected-policy-sha256 839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e --freeze-record freeze_record_l2.json --gate-g1-reviewer 'gpt-6.3-astra + claude-fable-5-2 (A-015)' --gate-g1-approved-at 2026-12-16T10:59:00+09:00 --seed-order-rng 20261215 --out 2026-12-16-l2-calibration-dev`
- **Policy SHA-256:** `839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e`
- **Manifest SHA-256:** `dc65be26d9ff25b186a0e7cb620dd698f4cbe16387f7e6b9e8156b3db4255d36`
- **Numba threads / Workers / Exposure:** `4` / `10` / `0.01` s (`binning=8`, `140` max acq/run, `stress_s1=False`)
- **`/dev/shm/mic_column_*` clean after (shared_active=False, leaked=0):** `True`
- **Gate M1 5-pair (10-run) projection:** serial `56.06 min`, 2-worker parallel `28.03 min` (cap `60.0 min`)
- **Integrity counts:** `failed=0`, `exceptions=0`, `incomplete_budget=0`, `missing_params=0`

## Arm Aggregates

| Arm | N (Comp/Conv) | Total | Acc | Int | Axial z MAE (mm) | Cov (±2σ) | Min Cov | Mean 4s/p | χ²/valid | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_design` | 10 (10/10) | 0.4114 | 0.3576 | 0.4920 | 1.7739 | 0.958 | 0.909 | 4.000 | NA | 11.43 |
| `l2_rk4_fixed_sweep` | 10 (10/4) | 0.8423 | 0.8515 | 0.8285 | 0.7855 | 0.712 | 0.424 | 0.323 | 5.434 | 503.56 |
| `l2_rk4_static_fisher` | 10 (10/6) | 0.8617 | 0.8668 | 0.8541 | 0.6974 | 0.764 | 0.455 | 0.350 | 4.907 | 494.10 |

## Paired Comparison vs `l2_rk4_fixed_sweep`

| Arm | Pairs (Wins) | Mean Δz (mm) | Rel Δz (%) | 95% CI (mm) | ΔTotal | ΔInterval | ΔCov | H3 Blocked | H3 Pass | Dropped |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `nominal_design` | 10/10 (0/10) | -0.9884 | -125.8% | [-1.3376, -0.6061] | -0.4309 | -0.3364 | +0.245 | `False` | `False` | 0 |
| `l2_rk4_static_fisher` | 10/10 (6/10) | +0.0881 | +11.2% | [-0.2305, +0.4258] | +0.0195 | +0.0256 | +0.052 | `False` | `False` | 0 |

## Calibration Lock (`calibration_dev`, Nearest-Rank 95th Percentile `c`)

| Arm | N | `inf` `r_i` | `c` (Lockable) | LOO `[min, max]` | Cal Total | Cal Int | Cal Cov (Min) | Cal Ident (W/C/N) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `nominal_design` | 10 | 0 | `1.0000` (`True`) | [1.0000, 1.0000] | 0.4114 | 0.4920 | 0.958 (0.909) | 0.0/0.0/33.0 |
| `l2_rk4_fixed_sweep` | 10 | 0 | `3.2301` (`True`) | [2.3200, 3.4266] | 0.8349 | 0.8101 | 0.952 (0.758) | 18.7/6.8/7.5 |
| `l2_rk4_static_fisher` | 10 | 0 | `2.9135` (`True`) | [1.6501, 3.1457] | 0.8470 | 0.8173 | 0.952 (0.758) | 18.8/6.4/7.8 |

## Runs

| Pair | Seed | Arm | Status | Acq | Total | Accuracy | Interval | Axial z MAE (mm) | Coverage (±2σ) | Nom Total | Nom z MAE (mm) | Compile (s) | Acquire (s) | Design (s) | Solve (s) | Wall (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pair_00 | 120 | `nominal_design` | `completed` | 0 | 0.4258 | 0.3844 | 0.4878 | 1.9180 | 0.939 | 0.4258 | 1.9180 | 7.90 | 0.00 | 0.00 | 0.00 | 9.25 |
| pair_01 | 121 | `nominal_design` | `completed` | 0 | 0.4182 | 0.3782 | 0.4784 | 1.9002 | 0.909 | 0.4182 | 1.9002 | 8.13 | 0.00 | 0.00 | 0.00 | 9.38 |
| pair_02 | 122 | `nominal_design` | `completed` | 0 | 0.3928 | 0.3214 | 0.5000 | 1.7905 | 1.000 | 0.3928 | 1.7905 | 7.87 | 0.00 | 0.00 | 0.00 | 9.22 |
| pair_03 | 123 | `nominal_design` | `completed` | 0 | 0.3792 | 0.3072 | 0.4871 | 1.7544 | 0.939 | 0.3792 | 1.7544 | 7.68 | 0.00 | 0.00 | 0.00 | 8.62 |
| pair_04 | 124 | `nominal_design` | `completed` | 0 | 0.4535 | 0.4274 | 0.4926 | 1.8464 | 0.970 | 0.4535 | 1.8464 | 9.83 | 0.00 | 0.00 | 0.00 | 11.17 |
| pair_05 | 125 | `nominal_design` | `completed` | 0 | 0.3810 | 0.3017 | 0.5000 | 1.7857 | 1.000 | 0.3810 | 1.7857 | 9.66 | 0.00 | 0.00 | 0.00 | 10.79 |
| pair_06 | 126 | `nominal_design` | `completed` | 0 | 0.3942 | 0.3286 | 0.4926 | 1.6149 | 0.970 | 0.3942 | 1.6149 | 19.89 | 0.00 | 0.00 | 0.00 | 22.39 |
| pair_07 | 127 | `nominal_design` | `completed` | 0 | 0.3846 | 0.3098 | 0.4969 | 2.0517 | 0.970 | 0.3846 | 2.0517 | 12.19 | 0.00 | 0.00 | 0.00 | 13.24 |
| pair_08 | 128 | `nominal_design` | `completed` | 0 | 0.4341 | 0.3953 | 0.4923 | 1.4645 | 0.939 | 0.4341 | 1.4645 | 9.49 | 0.00 | 0.00 | 0.00 | 10.58 |
| pair_09 | 129 | `nominal_design` | `completed` | 0 | 0.4504 | 0.4222 | 0.4928 | 1.6124 | 0.939 | 0.4504 | 1.6124 | 8.56 | 0.00 | 0.00 | 0.00 | 9.71 |
| pair_00 | 120 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9200 | 0.9268 | 0.9098 | 0.3847 | 0.848 | 0.4258 | 1.9180 | 7.96 | 496.02 | 24.10 | 17.62 | 549.19 |
| pair_01 | 121 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.6919 | 0.6808 | 0.7087 | 1.8194 | 0.424 | 0.4182 | 1.9002 | 8.18 | 454.69 | 24.42 | 17.19 | 507.78 |
| pair_02 | 122 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8494 | 0.8756 | 0.8101 | 0.6261 | 0.697 | 0.3928 | 1.7905 | 8.18 | 539.74 | 24.26 | 35.60 | 611.26 |
| pair_03 | 123 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8740 | 0.8636 | 0.8895 | 0.7226 | 0.848 | 0.3792 | 1.7544 | 7.71 | 510.86 | 24.03 | 21.40 | 567.65 |
| pair_04 | 124 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8877 | 0.8736 | 0.9088 | 0.6146 | 0.939 | 0.4535 | 1.8464 | 7.98 | 507.53 | 27.37 | 43.96 | 591.00 |
| pair_05 | 125 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8835 | 0.9048 | 0.8517 | 0.5042 | 0.636 | 0.3810 | 1.7857 | 9.69 | 376.58 | 18.60 | 17.27 | 425.51 |
| pair_06 | 126 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9486 | 0.9655 | 0.9233 | 0.0994 | 0.939 | 0.3942 | 1.6149 | 16.14 | 347.56 | 35.80 | 19.69 | 422.11 |
| pair_07 | 127 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9076 | 0.9163 | 0.8946 | 0.3255 | 0.818 | 0.3846 | 2.0517 | 19.29 | 413.26 | 19.12 | 26.48 | 481.39 |
| pair_08 | 128 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.7513 | 0.7796 | 0.7090 | 1.2187 | 0.545 | 0.4341 | 1.4645 | 12.12 | 377.54 | 19.28 | 26.05 | 438.23 |
| pair_09 | 129 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.7086 | 0.7282 | 0.6791 | 1.5401 | 0.424 | 0.4504 | 1.6124 | 9.50 | 377.55 | 20.69 | 30.79 | 441.47 |
| pair_00 | 120 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9388 | 0.9541 | 0.9159 | 0.1701 | 0.939 | 0.4258 | 1.9180 | 7.92 | 530.62 | 27.34 | 31.01 | 600.92 |
| pair_01 | 121 | `l2_rk4_static_fisher` | `completed` | 140 | 0.7544 | 0.7741 | 0.7247 | 1.2138 | 0.455 | 0.4182 | 1.9002 | 8.18 | 379.88 | 27.02 | 14.88 | 434.02 |
| pair_02 | 122 | `l2_rk4_static_fisher` | `completed` | 140 | 0.8918 | 0.8899 | 0.8946 | 0.5543 | 0.939 | 0.3928 | 1.7905 | 8.16 | 519.28 | 27.15 | 26.91 | 585.16 |
| pair_03 | 123 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9202 | 0.9188 | 0.9223 | 0.4003 | 1.000 | 0.3792 | 1.7544 | 7.73 | 475.24 | 24.08 | 12.66 | 522.67 |
| pair_04 | 124 | `l2_rk4_static_fisher` | `completed` | 140 | 0.7995 | 0.8388 | 0.7406 | 0.8719 | 0.455 | 0.4535 | 1.8464 | 13.32 | 528.36 | 23.90 | 21.17 | 590.03 |
| pair_05 | 125 | `l2_rk4_static_fisher` | `completed` | 140 | 0.7868 | 0.7716 | 0.8094 | 1.2683 | 0.576 | 0.3810 | 1.7857 | 9.01 | 395.32 | 25.73 | 24.73 | 458.07 |
| pair_06 | 126 | `l2_rk4_static_fisher` | `completed` | 140 | 0.8620 | 0.8914 | 0.8180 | 0.5878 | 0.576 | 0.3942 | 1.6149 | 12.67 | 352.94 | 37.72 | 27.51 | 433.94 |
| pair_07 | 127 | `l2_rk4_static_fisher` | `completed` | 140 | 0.8857 | 0.8771 | 0.8986 | 0.6084 | 0.818 | 0.3846 | 2.0517 | 18.73 | 402.89 | 19.81 | 29.42 | 474.15 |
| pair_08 | 128 | `l2_rk4_static_fisher` | `completed` | 140 | 0.8572 | 0.8268 | 0.9028 | 0.9192 | 0.879 | 0.4341 | 1.4645 | 8.65 | 362.36 | 21.68 | 19.25 | 415.11 |
| pair_09 | 129 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9209 | 0.9258 | 0.9136 | 0.3799 | 1.000 | 0.4504 | 1.6124 | 10.09 | 363.45 | 22.56 | 27.46 | 426.89 |

## Required `must_report` lines

- `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
- `[P-7] control quarter_exposure_stress is reported only and does not block`
