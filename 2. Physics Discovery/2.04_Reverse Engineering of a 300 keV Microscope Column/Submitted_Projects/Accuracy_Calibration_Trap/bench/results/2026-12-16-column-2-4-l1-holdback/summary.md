# Challenge 2.4 (L1 / internal_holdback / pinned_oracle) Run Summary

> Digital-twin disclosure (B-8): Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin ColumnOracle simulator (or FakeSentinelColumnOracle in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

- **Commit:** `ab861aa19e3c37389cfe73ad08980d8cdf8ced06`
- **Policy SHA-256:** `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f`
- **Manifest SHA-256:** `c450e7b63cb5e051d834a10ec4022a1a8474632f7afa753f05abbbdf1a435261`
- **Numba threads / Workers / Exposure:** `4` / `10` / `0.01` s (`binning=8`, `112` max acq/run, `stress_s1=False`)
- **`/dev/shm/mic_column_*` clean after (shared_active=False, leaked=0):** `True`
- **Gate M1 5-pair (10-run) projection:** serial `84.67 min`, 2-worker parallel `42.33 min` (cap `60.0 min`)
- **Integrity counts:** `failed=0`, `exceptions=0`, `incomplete_budget=0`, `missing_params=0`

## Arm Aggregates

| Arm | N (Comp/Conv) | Total | Acc | Int | Axial z MAE (mm) | Cov (±2σ) | Min Cov | Mean 4s/p | χ²/valid | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_design` | 20 (20/20) | 0.4018 | 0.3406 | 0.4935 | 1.6830 | 0.969 | 0.889 | 4.000 | NA | 10.80 |
| `gauss_newton_fixed_sweep` | 20 (20/12) | 0.8874 | 0.8997 | 0.8691 | 0.5714 | 0.725 | 0.111 | 0.223 | 0.509 | 643.77 |
| `gauss_newton_static_fisher_order` | 20 (20/11) | 0.9007 | 0.9155 | 0.8786 | 0.4473 | 0.711 | 0.000 | 0.167 | 1.412 | 655.38 |
| `gauss_newton_active_a_optimal` | 20 (20/13) | 0.9186 | 0.9363 | 0.8921 | 0.3251 | 0.769 | 0.056 | 0.149 | 1.796 | 722.07 |

## Paired Comparison vs `gauss_newton_fixed_sweep`

| Arm | Pairs (Wins) | Mean Δz (mm) | Rel Δz (%) | 95% CI (mm) | ΔTotal | ΔInterval | ΔCov | H3 Blocked | H3 Pass | Dropped |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `nominal_design` | 20/20 (2/20) | -1.1116 | -194.6% | [-1.4348, -0.7580] | -0.4857 | -0.3756 | +0.244 | `False` | `False` | 0 |
| `gauss_newton_static_fisher_order` | 20/20 (10/20) | +0.1240 | +21.7% | [-0.1161, +0.3531] | +0.0133 | +0.0095 | -0.014 | `False` | `False` | 0 |
| `gauss_newton_active_a_optimal` | 20/20 (15/20) | +0.2463 | +43.1% | [+0.0486, +0.4495] | +0.0312 | +0.0230 | +0.044 | `False` | `False` | 0 |

## Calibrated Holdback Scores (Locked `c`, Amendment 3 §6.1 Identifiability)

| Arm | Locked `c` | Cal Total | Cal Acc | Cal Int | Cal Cov (Min) | Cal Ident (W/C/N) | Raw Ident (W/C/N) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `nominal_design` | 1.0000 | 0.4018 | 0.3406 | 0.4935 | 0.969 (0.889) | 0.0/0.0/18.0 | NA |
| `gauss_newton_fixed_sweep` | 3.0436 | 0.8834 | 0.8997 | 0.8591 | 0.944 (0.222) | 11.8/3.9/2.4 | 14.2/3.9/0.0 |
| `gauss_newton_static_fisher_order` | 3.3190 | 0.8954 | 0.9155 | 0.8654 | 0.925 (0.222) | 12.1/4.6/1.3 | 14.9/3.1/0.0 |
| `gauss_newton_active_a_optimal` | 23.8359 | 0.8311 | 0.9363 | 0.6732 | 0.997 (0.944) | 1.1/10.6/6.3 | 15.6/2.4/0.0 |

## Runs

| Pair | Seed | Arm | Status | Acq | Total | Accuracy | Interval | Axial z MAE (mm) | Coverage (±2σ) | Nom Total | Nom z MAE (mm) | Compile (s) | Acquire (s) | Design (s) | Solve (s) | Wall (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pair_00 | 30 | `nominal_design` | `completed` | 0 | 0.3952 | 0.3253 | 0.5000 | 1.5498 | 1.000 | 0.3952 | 1.5498 | 7.79 | 0.00 | 0.00 | 0.00 | 9.14 |
| pair_01 | 31 | `nominal_design` | `completed` | 0 | 0.4111 | 0.3518 | 0.5000 | 1.2462 | 1.000 | 0.4111 | 1.2462 | 7.97 | 0.00 | 0.00 | 0.00 | 9.20 |
| pair_02 | 32 | `nominal_design` | `completed` | 0 | 0.4540 | 0.4268 | 0.4948 | 2.1067 | 0.944 | 0.4540 | 2.1067 | 7.83 | 0.00 | 0.00 | 0.00 | 8.75 |
| pair_03 | 33 | `nominal_design` | `completed` | 0 | 0.3869 | 0.3114 | 0.5000 | 1.7451 | 1.000 | 0.3869 | 1.7451 | 8.82 | 0.00 | 0.00 | 0.00 | 10.03 |
| pair_04 | 34 | `nominal_design` | `completed` | 0 | 0.3900 | 0.3281 | 0.4827 | 1.4576 | 0.944 | 0.3900 | 1.4576 | 9.19 | 0.00 | 0.00 | 0.00 | 10.35 |
| pair_05 | 35 | `nominal_design` | `completed` | 0 | 0.2935 | 0.1676 | 0.4824 | 2.2625 | 0.944 | 0.2935 | 2.2625 | 8.94 | 0.00 | 0.00 | 0.00 | 10.51 |
| pair_06 | 36 | `nominal_design` | `completed` | 0 | 0.4663 | 0.4438 | 0.5000 | 1.0121 | 1.000 | 0.4663 | 1.0121 | 9.36 | 0.00 | 0.00 | 0.00 | 10.87 |
| pair_07 | 37 | `nominal_design` | `completed` | 0 | 0.3914 | 0.3328 | 0.4793 | 2.0219 | 0.889 | 0.3914 | 2.0219 | 8.74 | 0.00 | 0.00 | 0.00 | 9.78 |
| pair_08 | 38 | `nominal_design` | `completed` | 0 | 0.3953 | 0.3255 | 0.5000 | 1.5439 | 1.000 | 0.3953 | 1.5439 | 9.03 | 0.00 | 0.00 | 0.00 | 10.12 |
| pair_09 | 39 | `nominal_design` | `completed` | 0 | 0.3435 | 0.2415 | 0.4965 | 1.6491 | 0.944 | 0.3435 | 1.6491 | 10.61 | 0.00 | 0.00 | 0.00 | 11.96 |
| pair_10 | 40 | `nominal_design` | `completed` | 0 | 0.3834 | 0.3057 | 0.5000 | 1.5147 | 1.000 | 0.3834 | 1.5147 | 9.83 | 0.00 | 0.00 | 0.00 | 11.21 |
| pair_11 | 41 | `nominal_design` | `completed` | 0 | 0.3762 | 0.3055 | 0.4822 | 2.1573 | 0.944 | 0.3762 | 2.1573 | 9.67 | 0.00 | 0.00 | 0.00 | 10.87 |
| pair_12 | 42 | `nominal_design` | `completed` | 0 | 0.4251 | 0.3933 | 0.4730 | 1.7111 | 0.889 | 0.4251 | 1.7111 | 10.16 | 0.00 | 0.00 | 0.00 | 11.63 |
| pair_13 | 43 | `nominal_design` | `completed` | 0 | 0.4543 | 0.4252 | 0.4979 | 1.5277 | 0.944 | 0.4543 | 1.5277 | 11.24 | 0.00 | 0.00 | 0.00 | 12.85 |
| pair_14 | 44 | `nominal_design` | `completed` | 0 | 0.4384 | 0.3973 | 0.5000 | 1.6385 | 1.000 | 0.4384 | 1.6385 | 11.66 | 0.00 | 0.00 | 0.00 | 13.53 |
| pair_15 | 45 | `nominal_design` | `completed` | 0 | 0.4296 | 0.3827 | 0.5000 | 1.3117 | 1.000 | 0.4296 | 1.3117 | 10.10 | 0.00 | 0.00 | 0.00 | 12.00 |
| pair_16 | 46 | `nominal_design` | `completed` | 0 | 0.4331 | 0.3884 | 0.5000 | 1.7632 | 1.000 | 0.4331 | 1.7632 | 9.69 | 0.00 | 0.00 | 0.00 | 11.42 |
| pair_17 | 47 | `nominal_design` | `completed` | 0 | 0.4100 | 0.3500 | 0.5000 | 1.5736 | 1.000 | 0.4100 | 1.5736 | 9.37 | 0.00 | 0.00 | 0.00 | 10.72 |
| pair_18 | 48 | `nominal_design` | `completed` | 0 | 0.3187 | 0.2109 | 0.4804 | 2.5771 | 0.944 | 0.3187 | 2.5771 | 9.24 | 0.00 | 0.00 | 0.00 | 10.71 |
| pair_19 | 49 | `nominal_design` | `completed` | 0 | 0.4392 | 0.3987 | 0.5000 | 1.2913 | 1.000 | 0.4392 | 1.2913 | 9.10 | 0.00 | 0.00 | 0.00 | 10.33 |
| pair_00 | 30 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.5960 | 0.6609 | 0.4986 | 2.4146 | 0.167 | 0.3952 | 1.5498 | 7.78 | 750.47 | 11.06 | 105.14 | 877.62 |
| pair_01 | 31 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.7506 | 0.7750 | 0.7140 | 1.2308 | 0.333 | 0.4111 | 1.2462 | 8.03 | 769.50 | 11.15 | 46.38 | 838.71 |
| pair_02 | 32 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.7675 | 0.8267 | 0.6786 | 0.9401 | 0.167 | 0.4540 | 2.1067 | 7.79 | 846.93 | 11.61 | 35.78 | 905.51 |
| pair_03 | 33 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9699 | 0.9933 | 0.9348 | 0.0204 | 1.000 | 0.3869 | 1.7451 | 10.21 | 480.24 | 12.36 | 43.81 | 550.24 |
| pair_04 | 34 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.8803 | 0.8501 | 0.9255 | 0.8298 | 0.778 | 0.3900 | 1.4576 | 8.99 | 471.06 | 11.42 | 34.18 | 528.54 |
| pair_05 | 35 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9305 | 0.9320 | 0.9282 | 0.3795 | 1.000 | 0.2935 | 2.2625 | 9.52 | 584.28 | 12.30 | 47.80 | 656.77 |
| pair_06 | 36 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.8101 | 0.8162 | 0.8010 | 1.0240 | 0.444 | 0.4663 | 1.0121 | 10.18 | 546.05 | 12.71 | 39.28 | 611.09 |
| pair_07 | 37 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9404 | 0.9332 | 0.9512 | 0.3492 | 0.889 | 0.3914 | 2.0219 | 10.24 | 434.06 | 13.83 | 42.18 | 503.20 |
| pair_08 | 38 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9684 | 0.9826 | 0.9471 | 0.0886 | 1.000 | 0.3953 | 1.5439 | 9.30 | 466.55 | 13.55 | 37.94 | 530.43 |
| pair_09 | 39 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9617 | 0.9673 | 0.9534 | 0.1754 | 1.000 | 0.3435 | 1.6491 | 10.26 | 505.62 | 13.33 | 36.11 | 568.39 |
| pair_10 | 40 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.8457 | 0.8737 | 0.8036 | 0.6925 | 0.444 | 0.3834 | 1.5147 | 10.91 | 497.74 | 13.89 | 49.91 | 575.67 |
| pair_11 | 41 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9594 | 0.9573 | 0.9624 | 0.2359 | 1.000 | 0.3762 | 2.1573 | 10.67 | 505.78 | 12.73 | 38.51 | 570.63 |
| pair_12 | 42 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9657 | 0.9724 | 0.9556 | 0.1324 | 0.889 | 0.4251 | 1.7111 | 9.91 | 536.24 | 12.57 | 47.16 | 609.02 |
| pair_13 | 43 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.8954 | 0.8744 | 0.9268 | 0.6783 | 0.722 | 0.4543 | 1.5277 | 10.44 | 631.14 | 13.75 | 39.13 | 697.99 |
| pair_14 | 44 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9546 | 0.9529 | 0.9573 | 0.2364 | 0.667 | 0.4384 | 1.6385 | 9.80 | 759.38 | 13.35 | 34.37 | 820.39 |
| pair_15 | 45 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9401 | 0.9382 | 0.9428 | 0.3157 | 0.889 | 0.4296 | 1.3117 | 10.22 | 734.51 | 13.51 | 56.68 | 818.25 |
| pair_16 | 46 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9441 | 0.9482 | 0.9380 | 0.2769 | 1.000 | 0.4331 | 1.7632 | 10.26 | 700.90 | 13.33 | 42.37 | 769.88 |
| pair_17 | 47 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.7459 | 0.7949 | 0.6723 | 1.1101 | 0.111 | 0.4100 | 1.5736 | 9.85 | 424.94 | 11.93 | 34.27 | 483.61 |
| pair_18 | 48 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9724 | 0.9911 | 0.9443 | 0.0344 | 1.000 | 0.3187 | 2.5771 | 8.98 | 397.91 | 11.92 | 95.95 | 516.95 |
| pair_19 | 49 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9501 | 0.9530 | 0.9458 | 0.2629 | 1.000 | 0.4392 | 1.2913 | 9.24 | 389.00 | 12.40 | 29.49 | 442.45 |
| pair_00 | 30 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.6213 | 0.6894 | 0.5192 | 1.7485 | 0.056 | 0.3952 | 1.5498 | 7.79 | 818.98 | 17.61 | 69.84 | 917.85 |
| pair_01 | 31 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9793 | 0.9921 | 0.9600 | 0.0143 | 0.833 | 0.4111 | 1.2462 | 7.79 | 795.20 | 17.63 | 42.76 | 867.31 |
| pair_02 | 32 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.8581 | 0.9061 | 0.7862 | 0.5121 | 0.333 | 0.4540 | 2.1067 | 7.76 | 837.75 | 17.76 | 38.87 | 905.56 |
| pair_03 | 33 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.6163 | 0.7042 | 0.4844 | 1.4070 | 0.000 | 0.3869 | 1.7451 | 8.83 | 514.60 | 17.94 | 125.19 | 669.29 |
| pair_04 | 34 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9444 | 0.9378 | 0.9543 | 0.3240 | 1.000 | 0.3900 | 1.4576 | 8.82 | 581.83 | 18.65 | 42.93 | 654.95 |
| pair_05 | 35 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9043 | 0.8824 | 0.9371 | 0.6652 | 1.000 | 0.2935 | 2.2625 | 8.79 | 578.37 | 19.51 | 34.58 | 644.10 |
| pair_06 | 36 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9671 | 0.9799 | 0.9479 | 0.1047 | 1.000 | 0.4663 | 1.0121 | 9.54 | 555.63 | 20.03 | 35.68 | 623.63 |
| pair_07 | 37 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.8619 | 0.8964 | 0.8101 | 0.5588 | 0.333 | 0.3914 | 2.0219 | 9.05 | 476.96 | 20.02 | 35.80 | 544.64 |
| pair_08 | 38 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9527 | 0.9472 | 0.9610 | 0.2774 | 1.000 | 0.3953 | 1.5439 | 9.63 | 490.96 | 21.34 | 36.09 | 561.13 |
| pair_09 | 39 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9503 | 0.9460 | 0.9568 | 0.2980 | 1.000 | 0.3435 | 1.6491 | 10.07 | 490.37 | 21.01 | 33.40 | 558.05 |
| pair_10 | 40 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.8346 | 0.8724 | 0.7778 | 0.7036 | 0.333 | 0.3834 | 1.5147 | 9.98 | 502.58 | 19.75 | 60.34 | 595.78 |
| pair_11 | 41 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9802 | 0.9897 | 0.9660 | 0.0388 | 0.944 | 0.3762 | 2.1573 | 10.07 | 539.34 | 20.18 | 41.41 | 614.14 |
| pair_12 | 42 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9609 | 0.9578 | 0.9656 | 0.2282 | 0.833 | 0.4251 | 1.7111 | 9.57 | 517.11 | 20.15 | 58.09 | 607.90 |
| pair_13 | 43 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9467 | 0.9412 | 0.9549 | 0.3243 | 1.000 | 0.4543 | 1.5277 | 9.74 | 518.59 | 20.76 | 39.86 | 592.05 |
| pair_14 | 44 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9009 | 0.9149 | 0.8800 | 0.4485 | 0.500 | 0.4384 | 1.6385 | 9.82 | 723.46 | 24.67 | 30.13 | 791.15 |
| pair_15 | 45 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9453 | 0.9376 | 0.9567 | 0.3192 | 0.778 | 0.4296 | 1.3117 | 10.35 | 735.62 | 19.65 | 41.28 | 810.12 |
| pair_16 | 46 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9676 | 0.9772 | 0.9533 | 0.1114 | 1.000 | 0.4331 | 1.7632 | 10.08 | 722.23 | 20.38 | 36.88 | 792.96 |
| pair_17 | 47 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9099 | 0.9212 | 0.8931 | 0.4067 | 0.278 | 0.4100 | 1.5736 | 9.88 | 403.75 | 18.95 | 33.48 | 468.75 |
| pair_18 | 48 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9584 | 0.9612 | 0.9542 | 0.2073 | 1.000 | 0.3187 | 2.5771 | 9.71 | 389.81 | 18.96 | 33.55 | 454.58 |
| pair_19 | 49 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9539 | 0.9543 | 0.9532 | 0.2490 | 1.000 | 0.4392 | 1.2913 | 9.08 | 378.16 | 18.81 | 25.21 | 433.56 |
| pair_00 | 30 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.6220 | 0.6882 | 0.5226 | 1.7509 | 0.056 | 0.3952 | 1.5498 | 7.86 | 802.36 | 73.83 | 59.65 | 947.11 |
| pair_01 | 31 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9827 | 0.9913 | 0.9698 | 0.0254 | 0.944 | 0.4111 | 1.2462 | 8.01 | 788.00 | 72.23 | 38.10 | 909.47 |
| pair_02 | 32 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.8032 | 0.8663 | 0.7085 | 0.7194 | 0.111 | 0.4540 | 2.1067 | 8.05 | 812.72 | 73.99 | 33.91 | 931.90 |
| pair_03 | 33 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.8564 | 0.9266 | 0.7511 | 0.1941 | 0.222 | 0.3869 | 1.7451 | 9.04 | 793.71 | 89.61 | 59.24 | 954.88 |
| pair_04 | 34 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9441 | 0.9350 | 0.9577 | 0.3483 | 0.944 | 0.3900 | 1.4576 | 8.79 | 555.10 | 82.81 | 39.61 | 689.14 |
| pair_05 | 35 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9111 | 0.8908 | 0.9415 | 0.6119 | 1.000 | 0.2935 | 2.2625 | 9.71 | 545.52 | 73.76 | 33.57 | 665.56 |
| pair_06 | 36 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9733 | 0.9871 | 0.9527 | 0.0486 | 1.000 | 0.4663 | 1.0121 | 10.13 | 453.51 | 73.67 | 35.31 | 575.85 |
| pair_07 | 37 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.8484 | 0.8918 | 0.7834 | 0.6018 | 0.444 | 0.3914 | 2.0219 | 9.54 | 484.26 | 78.85 | 39.63 | 615.26 |
| pair_08 | 38 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9755 | 0.9828 | 0.9646 | 0.0854 | 1.000 | 0.3953 | 1.5439 | 9.32 | 488.86 | 84.63 | 35.86 | 621.63 |
| pair_09 | 39 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9808 | 0.9929 | 0.9626 | 0.0327 | 1.000 | 0.3435 | 1.6491 | 10.37 | 508.05 | 80.71 | 46.41 | 648.88 |
| pair_10 | 40 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9732 | 0.9807 | 0.9619 | 0.0684 | 0.722 | 0.3834 | 1.5147 | 10.02 | 553.97 | 79.87 | 47.73 | 695.14 |
| pair_11 | 41 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9837 | 0.9935 | 0.9691 | 0.0237 | 1.000 | 0.3762 | 2.1573 | 9.77 | 509.12 | 84.59 | 37.27 | 643.67 |
| pair_12 | 42 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.7585 | 0.8165 | 0.6715 | 0.8758 | 0.222 | 0.4251 | 1.7111 | 10.00 | 527.28 | 82.04 | 124.28 | 746.42 |
| pair_13 | 43 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9720 | 0.9816 | 0.9575 | 0.0808 | 1.000 | 0.4543 | 1.5277 | 10.55 | 722.51 | 78.58 | 37.62 | 853.13 |
| pair_14 | 44 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9711 | 0.9685 | 0.9749 | 0.1645 | 0.944 | 0.4384 | 1.6385 | 9.78 | 763.26 | 73.75 | 49.02 | 898.87 |
| pair_15 | 45 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9549 | 0.9575 | 0.9510 | 0.2031 | 0.833 | 0.4296 | 1.3117 | 10.38 | 728.49 | 76.41 | 36.86 | 855.85 |
| pair_16 | 46 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9780 | 0.9912 | 0.9582 | 0.0405 | 1.000 | 0.4331 | 1.7632 | 10.52 | 453.86 | 74.61 | 36.70 | 578.77 |
| pair_17 | 47 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9622 | 0.9596 | 0.9662 | 0.2164 | 0.944 | 0.4100 | 1.5736 | 9.52 | 413.93 | 72.99 | 90.14 | 589.18 |
| pair_18 | 48 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9648 | 0.9694 | 0.9579 | 0.1612 | 1.000 | 0.3187 | 2.5771 | 9.72 | 390.86 | 69.03 | 63.03 | 535.03 |
| pair_19 | 49 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9569 | 0.9550 | 0.9597 | 0.2479 | 1.000 | 0.4392 | 1.2913 | 9.13 | 371.10 | 72.19 | 31.01 | 485.68 |

## Required `must_report` lines

- `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
- `[P-7] control quarter_exposure_stress is reported only and does not block`
