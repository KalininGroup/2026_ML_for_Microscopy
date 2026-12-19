# Challenge 2.4 (L2 / internal_holdback / pinned_oracle) Run Summary

> Digital-twin disclosure (B-8): Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin ColumnOracle simulator (or FakeSentinelColumnOracle in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

- **Commit:** `b7134f1a9790b2d9ce336aba6924cfa52c2ae2bd`
- **Command:** `python scripts/run_column_2_4.py --manifest manifest_l2_internal_holdback.json --level L2 --seeds 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 146 147 148 149 --arms nominal_design l2_rk4_fixed_sweep l2_rk4_static_fisher --max-acquisitions 140 --exposure-s 0.01 --numba-threads 4 --workers 10 --timeout-s 1800 --policy-path src/mic_agent/policies/column_l2_rk4.py --expected-policy-sha256 839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e --freeze-record freeze_record_l2_locked_c.json --calibration-c-receipt calibration_c_receipt.json --gate-g1-reviewer 'gpt-6.3-astra + claude-fable-5-2 (A-015)' --gate-g1-approved-at 2026-12-16T10:59:00+09:00 --seed-order-rng 20261215 --out 2026-12-16-l2-internal-holdback`
- **Policy SHA-256:** `839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e`
- **Manifest SHA-256:** `1b4fb2dfdf6f40240ff038a9134166bd152c68d7a7adab9b1eca733d6c2c57cb`
- **Numba threads / Workers / Exposure:** `4` / `10` / `0.01` s (`binning=8`, `140` max acq/run, `stress_s1=False`)
- **`/dev/shm/mic_column_*` clean after (shared_active=False, leaked=0):** `True`
- **Gate M1 5-pair (10-run) projection:** serial `52.69 min`, 2-worker parallel `26.34 min` (cap `60.0 min`)
- **Integrity counts:** `failed=0`, `exceptions=0`, `incomplete_budget=0`, `missing_params=0`

## Arm Aggregates

| Arm | N (Comp/Conv) | Total | Acc | Int | Axial z MAE (mm) | Cov (±2σ) | Min Cov | Mean 4s/p | χ²/valid | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_design` | 20 (20/20) | 0.4333 | 0.3926 | 0.4943 | 1.4802 | 0.971 | 0.939 | 4.000 | NA | 13.72 |
| `l2_rk4_fixed_sweep` | 20 (20/12) | 0.8761 | 0.8835 | 0.8649 | 0.6137 | 0.756 | 0.364 | 0.344 | 5.081 | 469.65 |
| `l2_rk4_static_fisher` | 20 (20/13) | 0.8991 | 0.9024 | 0.8942 | 0.4973 | 0.841 | 0.364 | 0.338 | 4.873 | 465.01 |

## Paired Comparison vs `l2_rk4_fixed_sweep`

| Arm | Pairs (Wins) | Mean Δz (mm) | Rel Δz (%) | 95% CI (mm) | ΔTotal | ΔInterval | ΔCov | H3 Blocked | H3 Pass | Dropped |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `nominal_design` | 20/20 (0/20) | -0.8665 | -141.2% | [-1.0487, -0.6878] | -0.4428 | -0.3707 | +0.215 | `False` | `False` | 0 |
| `l2_rk4_static_fisher` | 20/20 (13/20) | +0.1164 | +19.0% | [-0.1402, +0.3460] | +0.0231 | +0.0293 | +0.085 | `False` | `False` | 0 |

## Calibrated Holdback Scores (Locked `c`, Amendment 3 §6.1 Identifiability)

| Arm | Locked `c` | Cal Total | Cal Acc | Cal Int | Cal Cov (Min) | Cal Ident (W/C/N) | Raw Ident (W/C/N) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `nominal_design` | 1.0000 | 0.4333 | 0.3926 | 0.4943 | 0.971 (0.939) | 0.0/0.0/33.0 | 0.0/0.0/33.0 |
| `l2_rk4_fixed_sweep` | 3.2301 | 0.8570 | 0.8835 | 0.8173 | 0.982 (0.727) | 18.1/6.4/8.5 | 22.4/10.7/0.0 |
| `l2_rk4_static_fisher` | 2.9135 | 0.8771 | 0.9024 | 0.8391 | 0.997 (0.939) | 18.1/6.7/8.2 | 22.1/10.9/0.0 |

## Runs

| Pair | Seed | Arm | Status | Acq | Total | Accuracy | Interval | Axial z MAE (mm) | Coverage (±2σ) | Nom Total | Nom z MAE (mm) | Compile (s) | Acquire (s) | Design (s) | Solve (s) | Wall (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pair_00 | 130 | `nominal_design` | `completed` | 0 | 0.4898 | 0.4900 | 0.4896 | 1.8799 | 0.970 | 0.4898 | 1.8799 | 7.66 | 0.00 | 0.00 | 0.00 | 8.95 |
| pair_01 | 131 | `nominal_design` | `completed` | 0 | 0.4290 | 0.3816 | 0.5000 | 1.3712 | 1.000 | 0.4290 | 1.3712 | 7.63 | 0.00 | 0.00 | 0.00 | 8.90 |
| pair_02 | 132 | `nominal_design` | `completed` | 0 | 0.3668 | 0.2879 | 0.4852 | 2.0916 | 0.939 | 0.3668 | 2.0916 | 7.78 | 0.00 | 0.00 | 0.00 | 9.02 |
| pair_03 | 133 | `nominal_design` | `completed` | 0 | 0.4537 | 0.4229 | 0.5000 | 1.3328 | 1.000 | 0.4537 | 1.3328 | 7.41 | 0.00 | 0.00 | 0.00 | 8.39 |
| pair_04 | 134 | `nominal_design` | `completed` | 0 | 0.4181 | 0.3695 | 0.4910 | 1.4004 | 0.939 | 0.4181 | 1.4004 | 19.42 | 0.00 | 0.00 | 0.00 | 22.31 |
| pair_05 | 135 | `nominal_design` | `completed` | 0 | 0.4461 | 0.4102 | 0.5000 | 1.1374 | 1.000 | 0.4461 | 1.1374 | 22.45 | 0.00 | 0.00 | 0.00 | 23.82 |
| pair_06 | 136 | `nominal_design` | `completed` | 0 | 0.4256 | 0.3815 | 0.4918 | 1.1980 | 0.939 | 0.4256 | 1.1980 | 12.89 | 0.00 | 0.00 | 0.00 | 14.72 |
| pair_07 | 137 | `nominal_design` | `completed` | 0 | 0.4145 | 0.3641 | 0.4900 | 1.3233 | 0.939 | 0.4145 | 1.3233 | 16.13 | 0.00 | 0.00 | 0.00 | 17.46 |
| pair_08 | 138 | `nominal_design` | `completed` | 0 | 0.4123 | 0.3568 | 0.4956 | 1.0603 | 0.939 | 0.4123 | 1.0603 | 14.21 | 0.00 | 0.00 | 0.00 | 15.30 |
| pair_09 | 139 | `nominal_design` | `completed` | 0 | 0.4339 | 0.3996 | 0.4854 | 1.8276 | 0.939 | 0.4339 | 1.8276 | 10.49 | 0.00 | 0.00 | 0.00 | 12.05 |
| pair_10 | 140 | `nominal_design` | `completed` | 0 | 0.3749 | 0.2962 | 0.4931 | 1.4558 | 0.970 | 0.3749 | 1.4558 | 8.87 | 0.00 | 0.00 | 0.00 | 10.04 |
| pair_11 | 141 | `nominal_design` | `completed` | 0 | 0.4783 | 0.4689 | 0.4924 | 1.3108 | 0.970 | 0.4783 | 1.3108 | 14.38 | 0.00 | 0.00 | 0.00 | 16.00 |
| pair_12 | 142 | `nominal_design` | `completed` | 0 | 0.4189 | 0.3649 | 0.5000 | 1.4509 | 1.000 | 0.4189 | 1.4509 | 18.02 | 0.00 | 0.00 | 0.00 | 19.48 |
| pair_13 | 143 | `nominal_design` | `completed` | 0 | 0.4412 | 0.4020 | 0.5000 | 1.3736 | 1.000 | 0.4412 | 1.3736 | 13.06 | 0.00 | 0.00 | 0.00 | 14.26 |
| pair_14 | 144 | `nominal_design` | `completed` | 0 | 0.4002 | 0.3336 | 0.5000 | 1.7133 | 1.000 | 0.4002 | 1.7133 | 8.92 | 0.00 | 0.00 | 0.00 | 10.06 |
| pair_15 | 145 | `nominal_design` | `completed` | 0 | 0.4616 | 0.4428 | 0.4898 | 1.6369 | 0.970 | 0.4616 | 1.6369 | 9.43 | 0.00 | 0.00 | 0.00 | 10.81 |
| pair_16 | 146 | `nominal_design` | `completed` | 0 | 0.4400 | 0.4051 | 0.4922 | 1.4931 | 0.970 | 0.4400 | 1.4931 | 10.42 | 0.00 | 0.00 | 0.00 | 11.64 |
| pair_17 | 147 | `nominal_design` | `completed` | 0 | 0.4630 | 0.4384 | 0.5000 | 1.6062 | 1.000 | 0.4630 | 1.6062 | 14.98 | 0.00 | 0.00 | 0.00 | 16.78 |
| pair_18 | 148 | `nominal_design` | `completed` | 0 | 0.4538 | 0.4230 | 0.5000 | 1.3602 | 1.000 | 0.4538 | 1.3602 | 11.98 | 0.00 | 0.00 | 0.00 | 13.29 |
| pair_19 | 149 | `nominal_design` | `completed` | 0 | 0.4439 | 0.4138 | 0.4890 | 1.5815 | 0.939 | 0.4439 | 1.5815 | 9.79 | 0.00 | 0.00 | 0.00 | 11.14 |
| pair_00 | 130 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.7648 | 0.7713 | 0.7549 | 1.2799 | 0.455 | 0.4898 | 1.8799 | 7.60 | 421.52 | 23.18 | 21.02 | 477.28 |
| pair_01 | 131 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9308 | 0.9436 | 0.9116 | 0.2285 | 1.000 | 0.4290 | 1.3712 | 7.79 | 490.98 | 23.48 | 27.24 | 552.77 |
| pair_02 | 132 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9336 | 0.9463 | 0.9145 | 0.2806 | 0.879 | 0.3668 | 2.0916 | 7.63 | 502.84 | 23.56 | 26.29 | 563.95 |
| pair_03 | 133 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8723 | 0.8452 | 0.9128 | 0.8560 | 1.000 | 0.4537 | 1.3328 | 7.59 | 495.73 | 23.31 | 22.44 | 552.59 |
| pair_04 | 134 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8401 | 0.8722 | 0.7921 | 0.6417 | 0.576 | 0.4181 | 1.4004 | 7.41 | 430.42 | 24.45 | 43.13 | 508.64 |
| pair_05 | 135 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8378 | 0.8384 | 0.8369 | 0.8994 | 0.636 | 0.4461 | 1.1374 | 21.10 | 384.08 | 30.19 | 24.29 | 462.87 |
| pair_06 | 136 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9402 | 0.9610 | 0.9092 | 0.1330 | 1.000 | 0.4256 | 1.1980 | 13.78 | 313.08 | 29.17 | 15.68 | 374.84 |
| pair_07 | 137 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9484 | 0.9739 | 0.9101 | 0.0718 | 0.939 | 0.4145 | 1.3233 | 14.49 | 354.71 | 27.99 | 16.71 | 417.38 |
| pair_08 | 138 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8891 | 0.8815 | 0.9006 | 0.5964 | 0.788 | 0.4123 | 1.0603 | 13.67 | 391.63 | 20.06 | 26.85 | 455.92 |
| pair_09 | 139 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8904 | 0.8925 | 0.8871 | 0.5654 | 0.636 | 0.4339 | 1.8276 | 9.91 | 389.34 | 20.87 | 31.14 | 454.27 |
| pair_10 | 140 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9470 | 0.9750 | 0.9051 | 0.0957 | 0.939 | 0.3749 | 1.4558 | 12.53 | 395.07 | 25.41 | 14.83 | 451.44 |
| pair_11 | 141 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9073 | 0.9012 | 0.9163 | 0.5184 | 1.000 | 0.4783 | 1.3108 | 9.80 | 409.42 | 30.53 | 19.91 | 472.94 |
| pair_12 | 142 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8645 | 0.8539 | 0.8804 | 0.7696 | 0.697 | 0.4189 | 1.4509 | 16.70 | 408.95 | 19.89 | 27.63 | 477.46 |
| pair_13 | 143 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9136 | 0.9097 | 0.9194 | 0.4737 | 0.818 | 0.4412 | 1.3736 | 16.58 | 400.45 | 19.54 | 34.25 | 474.29 |
| pair_14 | 144 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8274 | 0.8080 | 0.8564 | 1.0080 | 0.636 | 0.4002 | 1.7133 | 8.72 | 402.78 | 20.71 | 27.70 | 463.47 |
| pair_15 | 145 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.9452 | 0.9493 | 0.9390 | 0.2244 | 0.909 | 0.4616 | 1.6369 | 9.05 | 394.02 | 21.43 | 22.17 | 449.50 |
| pair_16 | 146 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8297 | 0.8673 | 0.7733 | 0.7387 | 0.545 | 0.4400 | 1.4931 | 9.98 | 385.09 | 36.02 | 16.78 | 450.88 |
| pair_17 | 147 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8693 | 0.8900 | 0.8383 | 0.5976 | 0.606 | 0.4630 | 1.6062 | 21.60 | 403.26 | 24.42 | 27.02 | 479.63 |
| pair_18 | 148 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.8663 | 0.8605 | 0.8750 | 0.7543 | 0.697 | 0.4538 | 1.3602 | 12.23 | 373.65 | 20.80 | 21.23 | 431.44 |
| pair_19 | 149 | `l2_rk4_fixed_sweep` | `completed` | 140 | 0.7035 | 0.7289 | 0.6655 | 1.5418 | 0.364 | 0.4439 | 1.5815 | 9.80 | 358.31 | 20.79 | 28.89 | 421.46 |
| pair_00 | 130 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9383 | 0.9439 | 0.9298 | 0.2868 | 0.879 | 0.4898 | 1.8799 | 7.52 | 452.37 | 25.19 | 33.68 | 521.98 |
| pair_01 | 131 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9150 | 0.9214 | 0.9055 | 0.3365 | 0.970 | 0.4290 | 1.3712 | 7.60 | 466.39 | 25.56 | 30.39 | 533.39 |
| pair_02 | 132 | `l2_rk4_static_fisher` | `completed` | 140 | 0.8267 | 0.8121 | 0.8485 | 0.9900 | 0.606 | 0.3668 | 2.0916 | 7.76 | 443.73 | 25.70 | 40.36 | 520.66 |
| pair_03 | 133 | `l2_rk4_static_fisher` | `completed` | 140 | 0.8786 | 0.8570 | 0.9110 | 0.7698 | 0.939 | 0.4537 | 1.3328 | 7.44 | 426.21 | 24.65 | 29.64 | 491.54 |
| pair_04 | 134 | `l2_rk4_static_fisher` | `completed` | 140 | 0.8807 | 0.8683 | 0.8994 | 0.5581 | 0.879 | 0.4181 | 1.4004 | 14.00 | 414.65 | 24.49 | 41.90 | 499.17 |
| pair_05 | 135 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9356 | 0.9448 | 0.9218 | 0.2361 | 0.939 | 0.4461 | 1.1374 | 14.80 | 406.39 | 33.37 | 9.91 | 468.07 |
| pair_06 | 136 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9431 | 0.9421 | 0.9445 | 0.2984 | 0.970 | 0.4256 | 1.1980 | 14.73 | 333.66 | 32.35 | 14.49 | 398.38 |
| pair_07 | 137 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9275 | 0.9343 | 0.9173 | 0.2866 | 0.970 | 0.4145 | 1.3233 | 16.87 | 362.07 | 23.58 | 21.39 | 427.96 |
| pair_08 | 138 | `l2_rk4_static_fisher` | `completed` | 140 | 0.8872 | 0.8782 | 0.9008 | 0.6597 | 0.848 | 0.4123 | 1.0603 | 13.53 | 394.18 | 21.24 | 29.38 | 462.09 |
| pair_09 | 139 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9114 | 0.9056 | 0.9201 | 0.4919 | 0.939 | 0.4339 | 1.8276 | 9.84 | 397.89 | 22.59 | 20.01 | 453.79 |
| pair_10 | 140 | `l2_rk4_static_fisher` | `completed` | 140 | 0.8893 | 0.8775 | 0.9070 | 0.6581 | 0.970 | 0.3749 | 1.4558 | 10.69 | 407.49 | 24.21 | 12.17 | 457.79 |
| pair_11 | 141 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9500 | 0.9685 | 0.9223 | 0.1213 | 0.970 | 0.4783 | 1.3108 | 11.25 | 413.65 | 33.97 | 18.79 | 480.75 |
| pair_12 | 142 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9066 | 0.9212 | 0.8848 | 0.3864 | 0.818 | 0.4189 | 1.4509 | 9.43 | 384.29 | 35.31 | 12.19 | 444.55 |
| pair_13 | 143 | `l2_rk4_static_fisher` | `completed` | 140 | 0.6711 | 0.6776 | 0.6615 | 1.9272 | 0.364 | 0.4412 | 1.3736 | 10.80 | 401.76 | 20.65 | 32.43 | 468.76 |
| pair_14 | 144 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9287 | 0.9495 | 0.8975 | 0.2171 | 0.848 | 0.4002 | 1.7133 | 9.98 | 416.86 | 22.53 | 15.67 | 468.63 |
| pair_15 | 145 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9563 | 0.9618 | 0.9482 | 0.1479 | 0.879 | 0.4616 | 1.6369 | 12.02 | 393.31 | 20.36 | 21.08 | 450.43 |
| pair_16 | 146 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9254 | 0.9397 | 0.9038 | 0.2863 | 0.727 | 0.4400 | 1.4931 | 11.83 | 396.17 | 25.42 | 15.11 | 451.67 |
| pair_17 | 147 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9645 | 0.9748 | 0.9490 | 0.0704 | 0.939 | 0.4630 | 1.6062 | 13.61 | 400.51 | 22.74 | 24.37 | 464.25 |
| pair_18 | 148 | `l2_rk4_static_fisher` | `completed` | 140 | 0.9338 | 0.9450 | 0.9172 | 0.2538 | 0.909 | 0.4538 | 1.3602 | 13.40 | 367.17 | 23.59 | 10.67 | 418.39 |
| pair_19 | 149 | `l2_rk4_static_fisher` | `completed` | 140 | 0.8126 | 0.8249 | 0.7941 | 0.9635 | 0.455 | 0.4439 | 1.5815 | 9.91 | 366.27 | 22.04 | 16.29 | 418.05 |

## Required `must_report` lines

- `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
- `[P-7] control quarter_exposure_stress is reported only and does not block`
