# Challenge 2.4 (L3 / calibration_dev / pinned_oracle) Run Summary

> Digital-twin disclosure (B-8): Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin ColumnOracle simulator (or FakeSentinelColumnOracle in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

- **Commit:** `9453eb0e3f716afcd4e890dc95b48675850f2122`
- **Command:** `python scripts/run_column_2_4.py --manifest runs/column_2_4/manifest_l3_calibration_dev.json --level L3 --seeds 220 221 222 223 224 225 226 227 228 229 --arms nominal_design l3_rk4_fixed_sweep l3_rk4_static_fisher --max-acquisitions 150 --exposure-s 0.01 --numba-threads 6 --workers 4 --timeout-s 2400 --policy-path src/mic_agent/policies/column_l3.py --expected-policy-sha256 af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653 --freeze-record runs/column_2_4/freeze_record_l3_af7704c5.json --gate-g1-reviewer member2 --gate-g1-approved-at 2026-12-17T03:35:00+09:00 --seed-order-rng 20261215 --out runs/column_2_4/2026-12-17-l3-calibration`
- **Policy SHA-256:** `af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653`
- **Manifest SHA-256:** `b70d65b50ee18920a9001e171f77115a27af397757996f84be84a66ade806411`
- **Numba threads / Workers / Exposure:** `6` / `4` / `0.01` s (`binning=8`, `150` max acq/run, `stress_s1=False`)
- **`/dev/shm/mic_column_*` clean after (shared_active=False, leaked=0):** `True`
- **Gate M1 5-pair (10-run) projection:** serial `79.71 min`, 2-worker parallel `39.85 min` (cap `60.0 min`)
- **Integrity counts:** `failed=0`, `exceptions=0`, `incomplete_budget=0`, `missing_params=0`

## Arm Aggregates

| Arm | N (Comp/Conv) | Total | Acc | Int | Axial z MAE (mm) | Cov (±2σ) | Min Cov | Mean 4s/p | χ²/valid | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_design` | 10 (10/10) | 0.3884 | 0.3269 | 0.4805 | 1.5016 | 0.921 | 0.846 | 4.000 | NA | 9.99 |
| `l3_rk4_fixed_sweep` | 10 (10/10) | 0.8054 | 0.8019 | 0.8106 | 0.8055 | 0.948 | 0.865 | 1.056 | 2.401 | 688.06 |
| `l3_rk4_static_fisher` | 10 (10/10) | 0.7852 | 0.7870 | 0.7826 | 1.0770 | 0.838 | 0.500 | 0.945 | 2.763 | 736.66 |

## L3 Hysteresis & Upstream Summary

| Arm | Hyst MAE | Upstream norm MAE |
| --- | ---: | ---: |
| `nominal_design` | 0.00275 | 0.7522 |
| `l3_rk4_fixed_sweep` | 0.00065 | 0.3253 |
| `l3_rk4_static_fisher` | 0.00055 | 0.4741 |

## Paired Comparison vs `l3_rk4_fixed_sweep`

| Arm | Pairs (Wins) | Mean Δz (mm) | Rel Δz (%) | 95% CI (mm) | ΔTotal | ΔInterval | ΔCov | H3 Blocked | H3 Pass | Dropped |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `nominal_design` | 10/10 (1/10) | -0.6961 | -86.4% | [-1.0039, -0.3860] | -0.4170 | -0.3300 | -0.027 | `False` | `False` | 0 |
| `l3_rk4_static_fisher` | 10/10 (3/10) | -0.2715 | -33.7% | [-0.6596, +0.0478] | -0.0201 | -0.0279 | -0.110 | `False` | `False` | 0 |

## Calibration Lock (`calibration_dev`, Nearest-Rank 95th Percentile `c`)

| Arm | N | `inf` `r_i` | `c` (Lockable) | LOO `[min, max]` | Cal Total | Cal Int | Cal Cov (Min) | Cal Ident (W/C/N) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `nominal_design` | 10 | 0 | `1.1025` (`True`) | [1.0512, 1.1177] | 0.3833 | 0.4679 | 0.950 (0.885) | 0.0/0.0/52.0 |
| `l3_rk4_fixed_sweep` | 10 | 0 | `1.0067` (`True`) | [1.0000, 1.0652] | 0.8052 | 0.8101 | 0.950 (0.865) | 22.3/18.4/11.3 |
| `l3_rk4_static_fisher` | 10 | 0 | `1.5886` (`True`) | [1.4367, 1.6372] | 0.7784 | 0.7655 | 0.950 (0.750) | 19.6/15.5/16.9 |

## Runs

| Pair | Seed | Arm | Status | Acq | Total | Accuracy | Interval | Axial z MAE (mm) | Coverage (±2σ) | Nom Total | Nom z MAE (mm) | Compile (s) | Acquire (s) | Design (s) | Solve (s) | Wall (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pair_00 | 220 | `nominal_design` | `completed` | 0 | 0.3902 | 0.3352 | 0.4726 | 1.3335 | 0.904 | 0.3902 | 1.3335 | 7.61 | 0.00 | 0.00 | 0.00 | 8.61 |
| pair_01 | 221 | `nominal_design` | `completed` | 0 | 0.4087 | 0.3552 | 0.4888 | 1.0009 | 0.962 | 0.4087 | 1.0009 | 7.30 | 0.00 | 0.00 | 0.00 | 8.33 |
| pair_02 | 222 | `nominal_design` | `completed` | 0 | 0.3746 | 0.3114 | 0.4695 | 1.6950 | 0.885 | 0.3746 | 1.6950 | 8.75 | 0.00 | 0.00 | 0.00 | 9.71 |
| pair_03 | 223 | `nominal_design` | `completed` | 0 | 0.3458 | 0.2510 | 0.4880 | 2.0345 | 0.942 | 0.3458 | 2.0345 | 8.87 | 0.00 | 0.00 | 0.00 | 10.31 |
| pair_04 | 224 | `nominal_design` | `completed` | 0 | 0.4059 | 0.3707 | 0.4586 | 1.2841 | 0.846 | 0.4059 | 1.2841 | 8.85 | 0.00 | 0.00 | 0.00 | 9.88 |
| pair_05 | 225 | `nominal_design` | `completed` | 0 | 0.3716 | 0.2948 | 0.4868 | 1.6563 | 0.904 | 0.3716 | 1.6563 | 8.80 | 0.00 | 0.00 | 0.00 | 9.80 |
| pair_06 | 226 | `nominal_design` | `completed` | 0 | 0.3809 | 0.3101 | 0.4870 | 1.7438 | 0.962 | 0.3809 | 1.7438 | 10.45 | 0.00 | 0.00 | 0.00 | 12.30 |
| pair_07 | 227 | `nominal_design` | `completed` | 0 | 0.3995 | 0.3544 | 0.4672 | 1.5375 | 0.865 | 0.3995 | 1.5375 | 9.07 | 0.00 | 0.00 | 0.00 | 10.12 |
| pair_08 | 228 | `nominal_design` | `completed` | 0 | 0.4301 | 0.3835 | 0.5000 | 0.8296 | 1.000 | 0.4301 | 0.8296 | 8.74 | 0.00 | 0.00 | 0.00 | 9.73 |
| pair_09 | 229 | `nominal_design` | `completed` | 0 | 0.3766 | 0.3031 | 0.4868 | 1.9009 | 0.942 | 0.3766 | 1.9009 | 10.03 | 0.00 | 0.00 | 0.00 | 11.16 |
| pair_00 | 220 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.7578 | 0.7464 | 0.7749 | 0.9685 | 0.865 | 0.3902 | 1.3335 | 7.38 | 238.02 | 21.23 | 272.84 | 542.42 |
| pair_01 | 221 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.7837 | 0.7647 | 0.8122 | 1.0572 | 0.962 | 0.4087 | 1.0009 | 7.41 | 239.42 | 21.58 | 311.27 | 582.27 |
| pair_02 | 222 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8111 | 0.8113 | 0.8107 | 0.5947 | 0.923 | 0.3746 | 1.6950 | 10.47 | 227.98 | 30.32 | 263.76 | 535.19 |
| pair_03 | 223 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8222 | 0.8274 | 0.8144 | 0.5689 | 0.962 | 0.3458 | 2.0345 | 9.14 | 285.52 | 25.22 | 307.09 | 629.72 |
| pair_04 | 224 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8190 | 0.8101 | 0.8324 | 0.8555 | 1.000 | 0.4059 | 1.2841 | 8.71 | 231.65 | 25.05 | 210.78 | 478.77 |
| pair_05 | 225 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8537 | 0.8776 | 0.8178 | 0.4383 | 0.981 | 0.3716 | 1.6563 | 8.97 | 208.13 | 24.80 | 309.91 | 555.18 |
| pair_06 | 226 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8187 | 0.8259 | 0.8079 | 0.6293 | 0.962 | 0.3809 | 1.7438 | 11.51 | 1070.28 | 42.85 | 191.68 | 1324.46 |
| pair_07 | 227 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8100 | 0.8155 | 0.8018 | 0.7296 | 0.981 | 0.3995 | 1.5375 | 26.91 | 741.28 | 141.86 | 247.96 | 1171.06 |
| pair_08 | 228 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8287 | 0.8245 | 0.8350 | 0.7885 | 0.981 | 0.4301 | 0.8296 | 8.98 | 209.47 | 26.57 | 258.39 | 506.25 |
| pair_09 | 229 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.7491 | 0.7159 | 0.7989 | 1.4245 | 0.865 | 0.3766 | 1.9009 | 9.90 | 219.81 | 25.25 | 297.58 | 555.31 |
| pair_00 | 220 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8120 | 0.8200 | 0.8000 | 0.5672 | 0.923 | 0.3902 | 1.3335 | 7.63 | 240.66 | 41.22 | 165.43 | 457.58 |
| pair_01 | 221 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8144 | 0.8076 | 0.8246 | 0.8493 | 0.962 | 0.4087 | 1.0009 | 7.34 | 238.51 | 42.43 | 345.87 | 637.01 |
| pair_02 | 222 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8253 | 0.8406 | 0.8024 | 0.7937 | 0.904 | 0.3746 | 1.6950 | 8.73 | 233.05 | 46.72 | 229.47 | 521.53 |
| pair_03 | 223 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8320 | 0.8312 | 0.8332 | 0.7575 | 0.981 | 0.3458 | 2.0345 | 10.36 | 262.51 | 50.59 | 402.46 | 728.65 |
| pair_04 | 224 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8462 | 0.8611 | 0.8237 | 0.7285 | 0.962 | 0.4059 | 1.2841 | 10.36 | 216.42 | 52.15 | 225.77 | 507.77 |
| pair_05 | 225 | `l3_rk4_static_fisher` | `completed` | 150 | 0.6635 | 0.6707 | 0.6525 | 1.9839 | 0.500 | 0.3716 | 1.6563 | 8.98 | 637.87 | 48.47 | 621.57 | 1324.94 |
| pair_06 | 226 | `l3_rk4_static_fisher` | `completed` | 150 | 0.7140 | 0.7107 | 0.7191 | 1.7603 | 0.673 | 0.3809 | 1.7438 | 8.70 | 1104.29 | 47.89 | 371.05 | 1539.09 |
| pair_07 | 227 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8078 | 0.8051 | 0.8118 | 0.9067 | 0.942 | 0.3995 | 1.5375 | 8.23 | 214.03 | 46.60 | 302.48 | 573.87 |
| pair_08 | 228 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8216 | 0.8098 | 0.8394 | 0.9826 | 0.962 | 0.4301 | 0.8296 | 8.79 | 221.90 | 48.46 | 294.09 | 575.85 |
| pair_09 | 229 | `l3_rk4_static_fisher` | `completed` | 150 | 0.7157 | 0.7130 | 0.7197 | 1.4402 | 0.577 | 0.3766 | 1.9009 | 8.70 | 208.28 | 47.67 | 233.13 | 500.31 |

## Required `must_report` lines

- `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
- `[P-7] control quarter_exposure_stress is reported only and does not block`
