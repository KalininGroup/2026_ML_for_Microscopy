# Challenge 2.4 (L1 / design_dev / pinned_oracle) Run Summary

> Digital-twin disclosure (B-8): Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin ColumnOracle simulator (or FakeSentinelColumnOracle in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

- **Commit:** `ab861aa19e3c37389cfe73ad08980d8cdf8ced06`
- **Policy SHA-256:** `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f`
- **Manifest SHA-256:** `0e0a1eb602742ab0d73f8306c4753d953cb1fd659fb724e1ed00f63dc45d4f52`
- **Numba threads / Workers / Exposure:** `4` / `10` / `0.0025` s (`binning=8`, `112` max acq/run, `stress_s1=True`)
- **`/dev/shm/mic_column_*` clean after (shared_active=False, leaked=0):** `True`
- **Gate M1 5-pair (10-run) projection:** serial `67.23 min`, 2-worker parallel `33.61 min` (cap `60.0 min`)
- **Integrity counts:** `failed=0`, `exceptions=0`, `incomplete_budget=0`, `missing_params=0`

## Arm Aggregates

| Arm | N (Comp/Conv) | Total | Acc | Int | Axial z MAE (mm) | Cov (±2σ) | Min Cov | Mean 4s/p | χ²/valid | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_design` | 10 (10/10) | 0.4341 | 0.3932 | 0.4954 | 1.4474 | 0.978 | 0.944 | 4.000 | NA | 9.29 |
| `gauss_newton_fixed_sweep` | 10 (10/6) | 0.9370 | 0.9430 | 0.9282 | 0.3000 | 0.867 | 0.333 | 0.211 | 0.475 | 512.77 |
| `gauss_newton_static_fisher_order` | 10 (10/5) | 0.9477 | 0.9563 | 0.9348 | 0.2288 | 0.889 | 0.444 | 0.168 | 0.432 | 525.74 |
| `gauss_newton_active_a_optimal` | 10 (10/9) | 0.9483 | 0.9556 | 0.9375 | 0.2369 | 0.906 | 0.444 | 0.164 | 0.541 | 565.61 |

## Paired Comparison vs `gauss_newton_fixed_sweep`

| Arm | Pairs (Wins) | Mean Δz (mm) | Rel Δz (%) | 95% CI (mm) | ΔTotal | ΔInterval | ΔCov | H3 Blocked | H3 Pass | Dropped |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `nominal_design` | 10/10 (0/10) | -1.1474 | -382.4% | [-1.5092, -0.7978] | -0.5030 | -0.4328 | +0.111 | `False` | `False` | 0 |
| `gauss_newton_static_fisher_order` | 10/10 (6/10) | +0.0712 | +23.7% | [-0.0680, +0.2107] | +0.0107 | +0.0066 | +0.022 | `False` | `False` | 0 |
| `gauss_newton_active_a_optimal` | 10/10 (6/10) | +0.0631 | +21.0% | [-0.0720, +0.2136] | +0.0113 | +0.0093 | +0.039 | `False` | `False` | 0 |

## Runs

| Pair | Seed | Arm | Status | Acq | Total | Accuracy | Interval | Axial z MAE (mm) | Coverage (±2σ) | Nom Total | Nom z MAE (mm) | Compile (s) | Acquire (s) | Design (s) | Solve (s) | Wall (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pair_00 | 10 | `nominal_design` | `completed` | 0 | 0.4453 | 0.4088 | 0.5000 | 1.3250 | 1.000 | 0.4453 | 1.3250 | 7.26 | 0.00 | 0.00 | 0.00 | 8.54 |
| pair_01 | 11 | `nominal_design` | `completed` | 0 | 0.3972 | 0.3340 | 0.4920 | 1.6616 | 0.944 | 0.3972 | 1.6616 | 7.49 | 0.00 | 0.00 | 0.00 | 8.60 |
| pair_02 | 12 | `nominal_design` | `completed` | 0 | 0.4403 | 0.4135 | 0.4804 | 2.3423 | 0.944 | 0.4403 | 2.3423 | 7.28 | 0.00 | 0.00 | 0.00 | 8.14 |
| pair_03 | 13 | `nominal_design` | `completed` | 0 | 0.4226 | 0.3710 | 0.5000 | 1.5314 | 1.000 | 0.4226 | 1.5314 | 8.27 | 0.00 | 0.00 | 0.00 | 9.18 |
| pair_04 | 14 | `nominal_design` | `completed` | 0 | 0.4743 | 0.4571 | 0.5000 | 0.9079 | 1.000 | 0.4743 | 0.9079 | 7.80 | 0.00 | 0.00 | 0.00 | 8.90 |
| pair_05 | 15 | `nominal_design` | `completed` | 0 | 0.4391 | 0.4099 | 0.4829 | 0.8605 | 0.944 | 0.4391 | 0.8605 | 8.74 | 0.00 | 0.00 | 0.00 | 10.00 |
| pair_06 | 16 | `nominal_design` | `completed` | 0 | 0.3882 | 0.3137 | 0.5000 | 1.6003 | 1.000 | 0.3882 | 1.6003 | 8.59 | 0.00 | 0.00 | 0.00 | 9.73 |
| pair_07 | 17 | `nominal_design` | `completed` | 0 | 0.4905 | 0.4841 | 0.5000 | 1.4461 | 1.000 | 0.4905 | 1.4461 | 8.46 | 0.00 | 0.00 | 0.00 | 9.63 |
| pair_08 | 18 | `nominal_design` | `completed` | 0 | 0.4247 | 0.3756 | 0.4983 | 1.9613 | 0.944 | 0.4247 | 1.9613 | 8.99 | 0.00 | 0.00 | 0.00 | 10.19 |
| pair_09 | 19 | `nominal_design` | `completed` | 0 | 0.4185 | 0.3642 | 0.5000 | 0.8378 | 1.000 | 0.4185 | 0.8378 | 8.79 | 0.00 | 0.00 | 0.00 | 10.00 |
| pair_00 | 10 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.8518 | 0.9082 | 0.7673 | 0.5023 | 0.333 | 0.4453 | 1.3250 | 7.23 | 489.30 | 10.40 | 30.47 | 540.08 |
| pair_01 | 11 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9026 | 0.8891 | 0.9227 | 0.6112 | 0.778 | 0.3972 | 1.6616 | 7.43 | 450.15 | 10.28 | 47.17 | 517.92 |
| pair_02 | 12 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9673 | 0.9831 | 0.9435 | 0.0618 | 0.944 | 0.4403 | 2.3423 | 7.28 | 503.42 | 11.07 | 45.74 | 570.03 |
| pair_03 | 13 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9487 | 0.9503 | 0.9463 | 0.2614 | 1.000 | 0.4226 | 1.5314 | 8.55 | 432.86 | 11.51 | 35.39 | 491.09 |
| pair_04 | 14 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9286 | 0.9180 | 0.9445 | 0.4420 | 1.000 | 0.4743 | 0.9079 | 8.09 | 467.41 | 10.98 | 37.81 | 527.13 |
| pair_05 | 15 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9113 | 0.8908 | 0.9420 | 0.5997 | 0.944 | 0.4391 | 0.8605 | 8.74 | 431.58 | 11.80 | 36.60 | 491.63 |
| pair_06 | 16 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9773 | 0.9907 | 0.9572 | 0.0364 | 1.000 | 0.3882 | 1.6003 | 8.86 | 464.99 | 11.86 | 34.15 | 522.56 |
| pair_07 | 17 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9542 | 0.9579 | 0.9488 | 0.2014 | 0.833 | 0.4905 | 1.4461 | 8.98 | 427.01 | 11.73 | 29.89 | 480.19 |
| pair_08 | 18 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9589 | 0.9536 | 0.9669 | 0.2427 | 0.944 | 0.4247 | 1.9613 | 8.87 | 443.91 | 12.07 | 49.43 | 516.71 |
| pair_09 | 19 | `gauss_newton_fixed_sweep` | `completed` | 112 | 0.9697 | 0.9879 | 0.9425 | 0.0415 | 0.889 | 0.4185 | 0.8378 | 8.87 | 414.47 | 11.82 | 32.58 | 470.38 |
| pair_00 | 10 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.8674 | 0.9229 | 0.7843 | 0.4197 | 0.444 | 0.4453 | 1.3250 | 7.49 | 492.08 | 16.59 | 34.92 | 553.76 |
| pair_01 | 11 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9035 | 0.9105 | 0.8929 | 0.4615 | 0.500 | 0.3972 | 1.6616 | 7.45 | 475.63 | 16.61 | 42.62 | 544.97 |
| pair_02 | 12 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9415 | 0.9292 | 0.9600 | 0.3724 | 0.944 | 0.4403 | 2.3423 | 7.44 | 491.23 | 16.60 | 43.72 | 561.48 |
| pair_03 | 13 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9747 | 0.9907 | 0.9507 | 0.0429 | 1.000 | 0.4226 | 1.5314 | 8.32 | 493.28 | 17.21 | 41.94 | 563.11 |
| pair_04 | 14 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9672 | 0.9769 | 0.9528 | 0.1223 | 1.000 | 0.4743 | 0.9079 | 8.00 | 416.85 | 17.29 | 32.62 | 477.34 |
| pair_05 | 15 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9629 | 0.9660 | 0.9583 | 0.1723 | 1.000 | 0.4391 | 0.8605 | 8.38 | 455.31 | 18.00 | 47.27 | 531.42 |
| pair_06 | 16 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9724 | 0.9798 | 0.9614 | 0.1023 | 1.000 | 0.3882 | 1.6003 | 9.60 | 459.10 | 17.93 | 30.80 | 519.89 |
| pair_07 | 17 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9518 | 0.9503 | 0.9540 | 0.2661 | 1.000 | 0.4905 | 1.4461 | 9.11 | 425.71 | 18.24 | 37.99 | 493.68 |
| pair_08 | 18 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9805 | 0.9858 | 0.9725 | 0.0640 | 1.000 | 0.4247 | 1.9613 | 9.10 | 462.01 | 18.66 | 32.98 | 525.09 |
| pair_09 | 19 | `gauss_newton_static_fisher_order` | `completed` | 112 | 0.9549 | 0.9508 | 0.9611 | 0.2644 | 1.000 | 0.4185 | 0.8378 | 8.60 | 431.61 | 18.36 | 25.52 | 486.69 |
| pair_00 | 10 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.8389 | 0.8962 | 0.7531 | 0.5752 | 0.444 | 0.4453 | 1.3250 | 7.33 | 444.69 | 79.24 | 26.87 | 560.84 |
| pair_01 | 11 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9752 | 0.9820 | 0.9649 | 0.0882 | 1.000 | 0.3972 | 1.6616 | 7.49 | 463.59 | 67.12 | 59.69 | 600.96 |
| pair_02 | 12 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9748 | 0.9871 | 0.9563 | 0.0526 | 1.000 | 0.4403 | 2.3423 | 7.34 | 478.40 | 68.05 | 45.85 | 602.57 |
| pair_03 | 13 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9565 | 0.9577 | 0.9547 | 0.2142 | 0.944 | 0.4226 | 1.5314 | 8.08 | 478.72 | 71.69 | 35.32 | 596.75 |
| pair_04 | 14 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9516 | 0.9500 | 0.9539 | 0.2704 | 1.000 | 0.4743 | 0.9079 | 7.84 | 448.70 | 70.62 | 32.59 | 562.29 |
| pair_05 | 15 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9613 | 0.9623 | 0.9596 | 0.1944 | 0.889 | 0.4391 | 0.8605 | 8.89 | 456.14 | 74.13 | 45.27 | 587.12 |
| pair_06 | 16 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9584 | 0.9545 | 0.9643 | 0.2451 | 1.000 | 0.3882 | 1.6003 | 9.29 | 447.83 | 72.14 | 35.17 | 567.05 |
| pair_07 | 17 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9696 | 0.9759 | 0.9602 | 0.1293 | 1.000 | 0.4905 | 1.4461 | 9.63 | 432.25 | 67.05 | 36.28 | 547.68 |
| pair_08 | 18 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9312 | 0.9229 | 0.9436 | 0.4226 | 0.778 | 0.4247 | 1.9613 | 8.83 | 422.40 | 68.39 | 48.01 | 550.01 |
| pair_09 | 19 | `gauss_newton_active_a_optimal` | `completed` | 112 | 0.9658 | 0.9672 | 0.9638 | 0.1774 | 1.000 | 0.4185 | 0.8378 | 8.97 | 373.06 | 67.35 | 28.89 | 480.84 |

## Required `must_report` lines

- `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
- `[P-7] control quarter_exposure_stress is reported only and does not block`
