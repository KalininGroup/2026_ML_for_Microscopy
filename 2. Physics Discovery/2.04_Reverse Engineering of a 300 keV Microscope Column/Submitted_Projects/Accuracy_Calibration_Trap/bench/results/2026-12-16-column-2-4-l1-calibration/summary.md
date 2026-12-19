# Challenge 2.4 (L1 / calibration_dev / pinned_oracle) Run Summary

> Digital-twin disclosure (B-8): Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin ColumnOracle simulator (or FakeSentinelColumnOracle in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

- **Commit:** `ab861aa19e3c37389cfe73ad08980d8cdf8ced06`
- **Policy SHA-256:** `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f`
- **Manifest SHA-256:** `442442b95611a7937ba425be116546080556f6dccee29060a15c9a52fcc80f47`
- **Numba threads / Workers / Exposure:** `4` / `10` / `0.01` s (`binning=8`, `112` max acq/run, `stress_s1=False`)
- **`/dev/shm/mic_column_*` clean after (shared_active=False, leaked=0):** `True`
- **Gate M1 5-pair (10-run) projection:** serial `79.74 min`, 2-worker parallel `39.87 min` (cap `60.0 min`)
- **Integrity counts:** `failed=0`, `exceptions=0`, `incomplete_budget=0`, `missing_params=0`

## Arm Aggregates

| Arm | N (Comp/Conv) | Total | Acc | Int | Axial z MAE (mm) | Cov (±2σ) | Min Cov | Mean 4s/p | χ²/valid | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_design` | 10 (10/10) | 0.4321 | 0.3918 | 0.4926 | 1.6320 | 0.972 | 0.944 | 4.000 | NA | 10.39 |
| `gauss_newton_fixed_sweep` | 10 (10/8) | 0.8935 | 0.9097 | 0.8693 | 0.4949 | 0.756 | 0.167 | 0.242 | 0.405 | 611.15 |
| `gauss_newton_static_fisher_order` | 10 (10/7) | 0.9005 | 0.9197 | 0.8718 | 0.4262 | 0.744 | 0.056 | 0.181 | 0.507 | 621.40 |
| `gauss_newton_active_a_optimal` | 10 (10/6) | 0.8606 | 0.8817 | 0.8289 | 0.6549 | 0.700 | 0.000 | 0.161 | 198.755 | 670.80 |

## Paired Comparison vs `gauss_newton_fixed_sweep`

| Arm | Pairs (Wins) | Mean Δz (mm) | Rel Δz (%) | 95% CI (mm) | ΔTotal | ΔInterval | ΔCov | H3 Blocked | H3 Pass | Dropped |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `nominal_design` | 10/10 (1/10) | -1.1372 | -229.8% | [-1.5267, -0.6637] | -0.4614 | -0.3767 | +0.217 | `False` | `False` | 0 |
| `gauss_newton_static_fisher_order` | 10/10 (4/10) | +0.0686 | +13.9% | [-0.2277, +0.3879] | +0.0070 | +0.0025 | -0.011 | `False` | `False` | 0 |
| `gauss_newton_active_a_optimal` | 10/10 (6/10) | -0.1600 | -32.3% | [-1.0081, +0.3845] | -0.0329 | -0.0404 | -0.056 | `False` | `True` | 0 |

## Calibration Lock (`calibration_dev`, Nearest-Rank 95th Percentile `c`)

| Arm | N | `inf` `r_i` | `c` (Lockable) | LOO `[min, max]` | Cal Total | Cal Int | Cal Cov (Min) | Cal Ident (W/C/N) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `nominal_design` | 10 | 0 | `1.0000` (`True`) | [1.0000, 1.0000] | 0.4321 | 0.4926 | 0.972 (0.944) | 0.0/0.0/18.0 |
| `gauss_newton_fixed_sweep` | 10 | 0 | `3.0436` (`True`) | [1.3984, 3.9533] | 0.8857 | 0.8498 | 0.950 (0.500) | 11.8/3.3/2.9 |
| `gauss_newton_static_fisher_order` | 10 | 0 | `3.3190` (`True`) | [2.3197, 3.3398] | 0.8989 | 0.8678 | 0.950 (0.500) | 12.1/4.3/1.6 |
| `gauss_newton_active_a_optimal` | 10 | 0 | `23.8359` (`True`) | [3.7108, 25.3622] | 0.7847 | 0.6393 | 0.950 (0.500) | 0.8/10.8/6.4 |

## Runs

| Pair | Seed | Arm | Status | Acq | Total | Accuracy | Interval | Axial z MAE (mm) | Coverage (±2σ) | Nom Total | Nom z MAE (mm) | Compile (s) | Acquire (s) | Design (s) | Solve (s) | Wall (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pair_00 | 20 | `nominal_design` | `completed` | 0 | 0.5016 | 0.5109 | 0.4878 | 2.0122 | 0.944 | 0.5016 | 2.0122 | 10.80 | 0.00 | 0.00 | 0.00 | 12.76 |
| pair_01 | 21 | `nominal_design` | `completed` | 0 | 0.4135 | 0.3558 | 0.5000 | 1.6147 | 1.000 | 0.4135 | 1.6147 | 9.76 | 0.00 | 0.00 | 0.00 | 12.15 |
| pair_02 | 22 | `nominal_design` | `completed` | 0 | 0.5309 | 0.5515 | 0.5000 | 0.8742 | 1.000 | 0.5309 | 0.8742 | 8.58 | 0.00 | 0.00 | 0.00 | 9.97 |
| pair_03 | 23 | `nominal_design` | `completed` | 0 | 0.3396 | 0.2392 | 0.4903 | 2.5088 | 0.944 | 0.3396 | 2.5088 | 8.40 | 0.00 | 0.00 | 0.00 | 9.42 |
| pair_04 | 24 | `nominal_design` | `completed` | 0 | 0.4844 | 0.4740 | 0.5000 | 1.1378 | 1.000 | 0.4844 | 1.1378 | 8.03 | 0.00 | 0.00 | 0.00 | 8.97 |
| pair_05 | 25 | `nominal_design` | `completed` | 0 | 0.3970 | 0.3399 | 0.4826 | 1.9281 | 0.944 | 0.3970 | 1.9281 | 8.19 | 0.00 | 0.00 | 0.00 | 9.40 |
| pair_06 | 26 | `nominal_design` | `completed` | 0 | 0.3737 | 0.2895 | 0.5000 | 1.9249 | 1.000 | 0.3737 | 1.9249 | 9.14 | 0.00 | 0.00 | 0.00 | 10.37 |
| pair_07 | 27 | `nominal_design` | `completed` | 0 | 0.4248 | 0.3859 | 0.4830 | 1.6238 | 0.944 | 0.4248 | 1.6238 | 8.75 | 0.00 | 0.00 | 0.00 | 9.85 |
| pair_08 | 28 | `nominal_design` | `completed` | 0 | 0.4407 | 0.4011 | 0.5000 | 1.2229 | 1.000 | 0.4407 | 1.2229 | 8.74 | 0.00 | 0.00 | 0.00 | 9.90 |
| pair_09 | 29 | `nominal_design` | `completed` | 0 | 0.4146 | 0.3697 | 0.4820 | 1.4731 | 0.944 | 0.4146 | 1.4731 | 9.54 | 0.00 | 0.00 | 0.00 | 11.12 |
| pair_00 | 20 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.8224 | 0.8374 | 0.8000 | 0.9031 | 0.389 | 0.5016 | 2.0122 | 10.08 | 670.36 | 11.99 | 39.30 | 734.90 |
| pair_01 | 21 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9114 | 0.8943 | 0.9370 | 0.5867 | 1.000 | 0.4135 | 1.6147 | 10.04 | 676.02 | 11.94 | 35.89 | 737.02 |
| pair_02 | 22 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.6769 | 0.7190 | 0.6139 | 1.5826 | 0.167 | 0.5309 | 0.8742 | 9.79 | 657.49 | 12.49 | 30.78 | 713.63 |
| pair_03 | 23 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.8698 | 0.8733 | 0.8646 | 0.7046 | 0.611 | 0.3396 | 2.5088 | 8.85 | 429.18 | 11.21 | 52.15 | 504.14 |
| pair_04 | 24 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9736 | 0.9899 | 0.9491 | 0.0426 | 1.000 | 0.4844 | 1.1378 | 8.45 | 536.13 | 11.22 | 54.36 | 612.81 |
| pair_05 | 25 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9707 | 0.9898 | 0.9421 | 0.0383 | 1.000 | 0.3970 | 1.9281 | 8.41 | 539.54 | 12.41 | 38.12 | 601.12 |
| pair_06 | 26 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9728 | 0.9947 | 0.9401 | 0.0141 | 1.000 | 0.3737 | 1.9249 | 9.77 | 513.61 | 12.76 | 39.02 | 578.01 |
| pair_07 | 27 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.8247 | 0.8582 | 0.7744 | 0.7864 | 0.444 | 0.4248 | 1.6238 | 8.77 | 454.98 | 11.68 | 66.04 | 544.21 |
| pair_08 | 28 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9568 | 0.9714 | 0.9349 | 0.1265 | 0.944 | 0.4407 | 1.2229 | 8.65 | 487.88 | 12.49 | 36.98 | 548.74 |
| pair_09 | 29 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9559 | 0.9687 | 0.9368 | 0.1639 | 1.000 | 0.4146 | 1.4731 | 8.90 | 478.85 | 12.01 | 34.48 | 536.92 |
| pair_00 | 20 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9766 | 0.9882 | 0.9591 | 0.0421 | 0.944 | 0.5016 | 2.0122 | 10.51 | 654.38 | 18.13 | 35.57 | 721.65 |
| pair_01 | 21 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9747 | 0.9886 | 0.9538 | 0.0523 | 1.000 | 0.4135 | 1.6147 | 10.33 | 672.96 | 18.20 | 33.73 | 738.26 |
| pair_02 | 22 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.7052 | 0.7744 | 0.6014 | 1.1894 | 0.056 | 0.5309 | 0.8742 | 9.57 | 642.39 | 18.21 | 31.00 | 704.44 |
| pair_03 | 23 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.7342 | 0.7808 | 0.6645 | 1.1930 | 0.167 | 0.3396 | 2.5088 | 7.97 | 537.72 | 18.36 | 61.93 | 628.48 |
| pair_04 | 24 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9542 | 0.9519 | 0.9577 | 0.2591 | 1.000 | 0.4844 | 1.1378 | 8.35 | 507.10 | 18.38 | 40.86 | 577.59 |
| pair_05 | 25 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9420 | 0.9303 | 0.9597 | 0.3649 | 0.889 | 0.3970 | 1.9281 | 8.32 | 520.14 | 18.85 | 45.89 | 595.84 |
| pair_06 | 26 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9754 | 0.9923 | 0.9501 | 0.0368 | 1.000 | 0.3737 | 1.9249 | 9.57 | 512.90 | 19.14 | 44.14 | 588.48 |
| pair_07 | 27 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9688 | 0.9826 | 0.9481 | 0.0484 | 0.833 | 0.4248 | 1.6238 | 8.58 | 510.49 | 18.64 | 30.63 | 571.02 |
| pair_08 | 28 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9419 | 0.9432 | 0.9401 | 0.3065 | 1.000 | 0.4407 | 1.2229 | 8.64 | 479.87 | 19.04 | 35.02 | 545.31 |
| pair_09 | 29 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.8321 | 0.8648 | 0.7832 | 0.7699 | 0.556 | 0.4146 | 1.4731 | 9.21 | 476.66 | 19.38 | 35.25 | 542.88 |
| pair_00 | 20 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9522 | 0.9460 | 0.9615 | 0.2979 | 1.000 | 0.5016 | 2.0122 | 9.60 | 627.17 | 74.01 | 33.33 | 747.14 |
| pair_01 | 21 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9694 | 0.9759 | 0.9595 | 0.1296 | 1.000 | 0.4135 | 1.6147 | 9.52 | 653.06 | 75.45 | 36.02 | 777.43 |
| pair_02 | 22 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.8012 | 0.8674 | 0.7018 | 0.7031 | 0.167 | 0.5309 | 0.8742 | 9.77 | 628.10 | 69.82 | 32.57 | 743.82 |
| pair_03 | 23 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9324 | 0.9208 | 0.9499 | 0.4239 | 0.611 | 0.3396 | 2.5088 | 9.85 | 618.86 | 70.50 | 30.19 | 732.63 |
| pair_04 | 24 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9803 | 0.9935 | 0.9605 | 0.0192 | 1.000 | 0.4844 | 1.1378 | 8.23 | 532.51 | 73.38 | 37.99 | 654.88 |
| pair_05 | 25 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9613 | 0.9590 | 0.9647 | 0.2022 | 0.889 | 0.3970 | 1.9281 | 8.96 | 502.90 | 73.62 | 56.44 | 644.76 |
| pair_06 | 26 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9706 | 0.9848 | 0.9492 | 0.0719 | 1.000 | 0.3737 | 1.9249 | 10.25 | 451.54 | 69.38 | 43.04 | 577.20 |
| pair_07 | 27 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.7882 | 0.8443 | 0.7039 | 0.8561 | 0.389 | 0.4248 | 1.6238 | 8.78 | 492.02 | 72.60 | 30.67 | 606.74 |
| pair_08 | 28 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9678 | 0.9825 | 0.9458 | 0.0664 | 0.944 | 0.4407 | 1.2229 | 8.55 | 475.25 | 75.88 | 34.30 | 596.47 |
| pair_09 | 29 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.2826 | 0.3428 | 0.1925 | 3.7788 | 0.000 | 0.4146 | 1.4731 | 9.66 | 442.28 | 74.73 | 97.73 | 626.88 |

## Required `must_report` lines

- `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
- `[P-7] control quarter_exposure_stress is reported only and does not block`
