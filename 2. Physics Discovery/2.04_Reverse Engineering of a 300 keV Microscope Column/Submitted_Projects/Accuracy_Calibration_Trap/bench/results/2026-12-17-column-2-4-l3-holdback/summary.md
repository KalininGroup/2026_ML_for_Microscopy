# Challenge 2.4 (L3 / internal_holdback / pinned_oracle) Run Summary

> Digital-twin disclosure (B-8): Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin ColumnOracle simulator (or FakeSentinelColumnOracle in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

- **Commit:** `5c0917dc2fce91ff802a9f697ee8e0bb01b8e6fc`
- **Command:** `python scripts/run_column_2_4.py --manifest runs/column_2_4/manifest_l3_internal_holdback.json --level L3 --seeds 230 231 232 233 234 235 236 237 238 239 240 241 242 243 244 245 246 247 248 249 --arms nominal_design l3_rk4_fixed_sweep l3_rk4_static_fisher --max-acquisitions 150 --exposure-s 0.01 --numba-threads 6 --workers 4 --timeout-s 2400 --policy-path src/mic_agent/policies/column_l3.py --expected-policy-sha256 af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653 --freeze-record runs/column_2_4/freeze_record_l3_af7704c5.json --calibration-c-receipt bench/results/2026-12-17-column-2-4-l3-calibration/calibration_c_receipt.json --gate-g1-reviewer member2 --gate-g1-approved-at 2026-12-17T03:35:00+09:00 --seed-order-rng 20261215 --out runs/column_2_4/2026-12-17-l3-holdback`
- **Policy SHA-256:** `af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653`
- **Manifest SHA-256:** `7ce9fcda50c99703b227c313a1d6d728bb8412ebbf02120ab194cc42a9289790`
- **Numba threads / Workers / Exposure:** `6` / `4` / `0.01` s (`binning=8`, `150` max acq/run, `stress_s1=False`)
- **`/dev/shm/mic_column_*` clean after (shared_active=False, leaked=0):** `True`
- **Gate M1 5-pair (10-run) projection:** serial `84.02 min`, 2-worker parallel `42.01 min` (cap `60.0 min`)
- **Integrity counts:** `failed=0`, `exceptions=0`, `incomplete_budget=0`, `missing_params=0`

## Arm Aggregates

| Arm | N (Comp/Conv) | Total | Acc | Int | Axial z MAE (mm) | Cov (±2σ) | Min Cov | Mean 4s/p | χ²/valid | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_design` | 20 (20/20) | 0.3919 | 0.3330 | 0.4803 | 1.5693 | 0.923 | 0.865 | 4.000 | NA | 11.22 |
| `l3_rk4_fixed_sweep` | 20 (20/16) | 0.7818 | 0.7802 | 0.7843 | 1.0421 | 0.889 | 0.538 | 1.005 | 2.338 | 708.47 |
| `l3_rk4_static_fisher` | 20 (20/18) | 0.8115 | 0.8106 | 0.8128 | 0.8926 | 0.894 | 0.519 | 0.882 | 2.512 | 792.62 |

## L3 Hysteresis & Upstream Summary

| Arm | Hyst MAE | Upstream norm MAE |
| --- | ---: | ---: |
| `nominal_design` | 0.00286 | 0.7427 |
| `l3_rk4_fixed_sweep` | 0.00055 | 0.3598 |
| `l3_rk4_static_fisher` | 0.00047 | 0.3788 |

## Paired Comparison vs `l3_rk4_fixed_sweep`

| Arm | Pairs (Wins) | Mean Δz (mm) | Rel Δz (%) | 95% CI (mm) | ΔTotal | ΔInterval | ΔCov | H3 Blocked | H3 Pass | Dropped |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `nominal_design` | 20/20 (5/20) | -0.5272 | -50.6% | [-0.7901, -0.2396] | -0.3899 | -0.3040 | +0.034 | `False` | `False` | 0 |
| `l3_rk4_static_fisher` | 20/20 (10/20) | +0.1495 | +14.3% | [-0.1114, +0.4534] | +0.0296 | +0.0285 | +0.005 | `False` | `False` | 0 |

## Calibrated Holdback Scores (Locked `c`, Amendment 3 §6.1 Identifiability)

| Arm | Locked `c` | Cal Total | Cal Acc | Cal Int | Cal Cov (Min) | Cal Ident (W/C/N) | Raw Ident (W/C/N) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `nominal_design` | 1.1025 | 0.3868 | 0.3330 | 0.4675 | 0.954 (0.904) | 0.0/0.0/52.0 | 0.0/0.0/52.0 |
| `l3_rk4_fixed_sweep` | 1.0067 | 0.7817 | 0.7802 | 0.7840 | 0.889 (0.538) | 22.6/19.1/10.3 | 22.7/19.1/10.2 |
| `l3_rk4_static_fisher` | 1.5886 | 0.7973 | 0.8106 | 0.7774 | 0.971 (0.692) | 20.2/16.4/15.3 | 24.2/19.7/8.1 |

## Runs

| Pair | Seed | Arm | Status | Acq | Total | Accuracy | Interval | Axial z MAE (mm) | Coverage (±2σ) | Nom Total | Nom z MAE (mm) | Compile (s) | Acquire (s) | Design (s) | Solve (s) | Wall (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pair_00 | 230 | `nominal_design` | `completed` | 0 | 0.4214 | 0.3810 | 0.4821 | 1.6317 | 0.942 | 0.4214 | 1.6317 | 12.43 | 0.00 | 0.00 | 0.00 | 14.58 |
| pair_01 | 231 | `nominal_design` | `completed` | 0 | 0.3886 | 0.3217 | 0.4889 | 1.7445 | 0.923 | 0.3886 | 1.7445 | 11.31 | 0.00 | 0.00 | 0.00 | 13.67 |
| pair_02 | 232 | `nominal_design` | `completed` | 0 | 0.3512 | 0.2663 | 0.4786 | 1.8587 | 0.923 | 0.3512 | 1.8587 | 13.28 | 0.00 | 0.00 | 0.00 | 26.27 |
| pair_03 | 233 | `nominal_design` | `completed` | 0 | 0.4165 | 0.3636 | 0.4959 | 1.5576 | 0.981 | 0.4165 | 1.5576 | 8.27 | 0.00 | 0.00 | 0.00 | 9.34 |
| pair_04 | 234 | `nominal_design` | `completed` | 0 | 0.3925 | 0.3413 | 0.4693 | 1.6689 | 0.885 | 0.3925 | 1.6689 | 8.70 | 0.00 | 0.00 | 0.00 | 9.72 |
| pair_05 | 235 | `nominal_design` | `completed` | 0 | 0.3822 | 0.3139 | 0.4846 | 1.6851 | 0.923 | 0.3822 | 1.6851 | 8.77 | 0.00 | 0.00 | 0.00 | 9.81 |
| pair_06 | 236 | `nominal_design` | `completed` | 0 | 0.3926 | 0.3285 | 0.4886 | 1.3714 | 0.962 | 0.3926 | 1.3714 | 9.00 | 0.00 | 0.00 | 0.00 | 10.01 |
| pair_07 | 237 | `nominal_design` | `completed` | 0 | 0.4236 | 0.3726 | 0.5000 | 1.3170 | 1.000 | 0.4236 | 1.3170 | 9.24 | 0.00 | 0.00 | 0.00 | 10.33 |
| pair_08 | 238 | `nominal_design` | `completed` | 0 | 0.4064 | 0.3654 | 0.4679 | 1.6069 | 0.865 | 0.4064 | 1.6069 | 9.24 | 0.00 | 0.00 | 0.00 | 10.35 |
| pair_09 | 239 | `nominal_design` | `completed` | 0 | 0.4431 | 0.4183 | 0.4804 | 1.1444 | 0.942 | 0.4431 | 1.1444 | 9.25 | 0.00 | 0.00 | 0.00 | 10.42 |
| pair_10 | 240 | `nominal_design` | `completed` | 0 | 0.3619 | 0.2923 | 0.4663 | 1.3284 | 0.885 | 0.3619 | 1.3284 | 9.19 | 0.00 | 0.00 | 0.00 | 10.21 |
| pair_11 | 241 | `nominal_design` | `completed` | 0 | 0.3429 | 0.2522 | 0.4788 | 1.6486 | 0.923 | 0.3429 | 1.6486 | 9.36 | 0.00 | 0.00 | 0.00 | 10.49 |
| pair_12 | 242 | `nominal_design` | `completed` | 0 | 0.3755 | 0.3052 | 0.4811 | 1.6819 | 0.923 | 0.3755 | 1.6819 | 9.34 | 0.00 | 0.00 | 0.00 | 10.34 |
| pair_13 | 243 | `nominal_design` | `completed` | 0 | 0.3572 | 0.2757 | 0.4794 | 1.8252 | 0.923 | 0.3572 | 1.8252 | 8.75 | 0.00 | 0.00 | 0.00 | 9.83 |
| pair_14 | 244 | `nominal_design` | `completed` | 0 | 0.4096 | 0.3642 | 0.4778 | 1.7932 | 0.904 | 0.4096 | 1.7932 | 9.11 | 0.00 | 0.00 | 0.00 | 10.17 |
| pair_15 | 245 | `nominal_design` | `completed` | 0 | 0.3818 | 0.3202 | 0.4742 | 1.3657 | 0.904 | 0.3818 | 1.3657 | 8.57 | 0.00 | 0.00 | 0.00 | 9.52 |
| pair_16 | 246 | `nominal_design` | `completed` | 0 | 0.4199 | 0.3789 | 0.4815 | 1.8420 | 0.923 | 0.4199 | 1.8420 | 9.18 | 0.00 | 0.00 | 0.00 | 10.32 |
| pair_17 | 247 | `nominal_design` | `completed` | 0 | 0.3427 | 0.2623 | 0.4633 | 1.7510 | 0.865 | 0.3427 | 1.7510 | 9.15 | 0.00 | 0.00 | 0.00 | 10.19 |
| pair_18 | 248 | `nominal_design` | `completed` | 0 | 0.3885 | 0.3296 | 0.4768 | 1.5223 | 0.904 | 0.3885 | 1.5223 | 8.23 | 0.00 | 0.00 | 0.00 | 9.18 |
| pair_19 | 249 | `nominal_design` | `completed` | 0 | 0.4401 | 0.4065 | 0.4904 | 1.0418 | 0.962 | 0.4401 | 1.0418 | 8.70 | 0.00 | 0.00 | 0.00 | 9.67 |
| pair_00 | 230 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8201 | 0.8288 | 0.8071 | 0.5938 | 0.942 | 0.4214 | 1.6317 | 11.56 | 1135.83 | 22.55 | 547.05 | 1736.93 |
| pair_01 | 231 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8403 | 0.8434 | 0.8358 | 0.6096 | 1.000 | 0.3886 | 1.7445 | 8.05 | 1499.53 | 22.05 | 564.76 | 2118.77 |
| pair_02 | 232 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.6337 | 0.6398 | 0.6246 | 1.9657 | 0.577 | 0.3512 | 1.8587 | 87.99 | 254.70 | 247.20 | 418.30 | 1023.40 |
| pair_03 | 233 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8198 | 0.8187 | 0.8213 | 0.7642 | 0.962 | 0.4165 | 1.5576 | 8.70 | 213.30 | 23.52 | 265.71 | 513.99 |
| pair_04 | 234 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8639 | 0.8712 | 0.8528 | 0.3652 | 1.000 | 0.3925 | 1.6689 | 8.83 | 207.97 | 24.03 | 165.96 | 409.93 |
| pair_05 | 235 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.7896 | 0.7983 | 0.7766 | 0.8831 | 0.827 | 0.3822 | 1.6851 | 8.80 | 218.05 | 24.79 | 233.65 | 488.17 |
| pair_06 | 236 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8443 | 0.8533 | 0.8307 | 0.4798 | 0.981 | 0.3926 | 1.3714 | 8.77 | 216.11 | 25.02 | 415.13 | 668.21 |
| pair_07 | 237 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8232 | 0.8206 | 0.8269 | 0.7916 | 0.942 | 0.4236 | 1.3170 | 8.63 | 211.45 | 26.32 | 192.51 | 442.03 |
| pair_08 | 238 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8629 | 0.8689 | 0.8538 | 0.4089 | 0.962 | 0.4064 | 1.6069 | 9.12 | 238.47 | 25.65 | 199.60 | 475.71 |
| pair_09 | 239 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.7389 | 0.7112 | 0.7806 | 1.4094 | 0.904 | 0.4431 | 1.1444 | 9.39 | 230.77 | 25.81 | 234.28 | 503.41 |
| pair_10 | 240 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.7985 | 0.7972 | 0.8004 | 0.9054 | 1.000 | 0.3619 | 1.3284 | 9.08 | 212.96 | 25.44 | 333.96 | 584.44 |
| pair_11 | 241 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8305 | 0.8386 | 0.8184 | 0.6643 | 1.000 | 0.3429 | 1.6486 | 9.65 | 217.28 | 25.19 | 278.85 | 533.91 |
| pair_12 | 242 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8363 | 0.8501 | 0.8157 | 0.6738 | 0.923 | 0.3755 | 1.6819 | 9.53 | 279.54 | 25.72 | 188.52 | 506.17 |
| pair_13 | 243 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.6918 | 0.6560 | 0.7455 | 2.3373 | 0.827 | 0.3572 | 1.8252 | 8.84 | 211.47 | 25.84 | 266.50 | 515.76 |
| pair_14 | 244 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8493 | 0.8566 | 0.8385 | 0.4827 | 0.962 | 0.4096 | 1.7932 | 8.70 | 208.56 | 25.04 | 442.71 | 687.81 |
| pair_15 | 245 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8441 | 0.8512 | 0.8334 | 0.6289 | 1.000 | 0.3818 | 1.3657 | 8.94 | 208.75 | 24.80 | 199.97 | 445.58 |
| pair_16 | 246 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.6473 | 0.6468 | 0.6479 | 1.9285 | 0.577 | 0.4199 | 1.8420 | 9.37 | 234.27 | 25.25 | 593.04 | 865.07 |
| pair_17 | 247 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.5470 | 0.5378 | 0.5609 | 2.7962 | 0.538 | 0.3427 | 1.7510 | 8.76 | 205.49 | 24.99 | 441.49 | 683.76 |
| pair_18 | 248 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.7608 | 0.7295 | 0.8078 | 1.3798 | 0.962 | 0.3885 | 1.5223 | 8.21 | 209.59 | 23.36 | 272.93 | 516.85 |
| pair_19 | 249 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.7945 | 0.7863 | 0.8069 | 0.7747 | 0.904 | 0.4401 | 1.0418 | 8.56 | 205.52 | 24.73 | 207.85 | 449.53 |
| pair_00 | 230 | `l3_rk4_static_fisher` | `completed` | 150 | 0.7896 | 0.7599 | 0.8342 | 1.2585 | 0.923 | 0.4214 | 1.6317 | 10.69 | 1629.52 | 42.93 | 563.86 | 2262.80 |
| pair_01 | 231 | `l3_rk4_static_fisher` | `completed` | 150 | 0.7621 | 0.7528 | 0.7761 | 1.0405 | 0.712 | 0.3886 | 1.7445 | 8.27 | 1659.96 | 43.39 | 522.01 | 2253.38 |
| pair_02 | 232 | `l3_rk4_static_fisher` | `completed` | 150 | 0.6364 | 0.6524 | 0.6123 | 1.8883 | 0.519 | 0.3512 | 1.8587 | 11.23 | 220.06 | 56.89 | 449.44 | 740.84 |
| pair_03 | 233 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8485 | 0.8704 | 0.8158 | 0.5275 | 0.923 | 0.4165 | 1.5576 | 8.12 | 217.43 | 44.50 | 276.99 | 549.92 |
| pair_04 | 234 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8536 | 0.8652 | 0.8363 | 0.7320 | 0.962 | 0.3925 | 1.6689 | 8.34 | 215.21 | 45.50 | 229.33 | 501.25 |
| pair_05 | 235 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8578 | 0.8664 | 0.8449 | 0.4036 | 0.981 | 0.3822 | 1.6851 | 8.61 | 220.27 | 46.02 | 450.96 | 728.87 |
| pair_06 | 236 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8439 | 0.8425 | 0.8461 | 0.6103 | 1.000 | 0.3926 | 1.3714 | 8.77 | 219.90 | 50.31 | 422.11 | 704.14 |
| pair_07 | 237 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8329 | 0.8392 | 0.8236 | 0.6295 | 0.942 | 0.4236 | 1.3170 | 8.89 | 220.07 | 51.18 | 184.82 | 467.90 |
| pair_08 | 238 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8655 | 0.8782 | 0.8466 | 0.4242 | 0.923 | 0.4064 | 1.6069 | 9.05 | 240.50 | 48.89 | 210.88 | 512.38 |
| pair_09 | 239 | `l3_rk4_static_fisher` | `completed` | 150 | 0.7996 | 0.7888 | 0.8159 | 1.2643 | 0.865 | 0.4431 | 1.1444 | 9.12 | 227.10 | 49.24 | 247.41 | 535.90 |
| pair_10 | 240 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8008 | 0.7938 | 0.8113 | 1.0190 | 0.942 | 0.3619 | 1.3284 | 9.27 | 221.84 | 49.95 | 313.99 | 598.05 |
| pair_11 | 241 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8242 | 0.8224 | 0.8268 | 0.6849 | 0.923 | 0.3429 | 1.6486 | 8.81 | 218.60 | 47.85 | 276.32 | 554.45 |
| pair_12 | 242 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8116 | 0.8125 | 0.8102 | 0.9293 | 0.904 | 0.3755 | 1.6819 | 9.37 | 211.21 | 49.37 | 170.90 | 443.79 |
| pair_13 | 243 | `l3_rk4_static_fisher` | `completed` | 150 | 0.7720 | 0.7596 | 0.7905 | 1.3291 | 0.865 | 0.3572 | 1.8252 | 9.22 | 206.78 | 49.50 | 691.19 | 959.57 |
| pair_14 | 244 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8060 | 0.7961 | 0.8208 | 0.9377 | 0.942 | 0.4096 | 1.7932 | 8.93 | 212.94 | 46.02 | 514.70 | 785.55 |
| pair_15 | 245 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8136 | 0.8060 | 0.8250 | 1.2503 | 0.923 | 0.3818 | 1.3657 | 8.44 | 211.81 | 48.41 | 220.19 | 491.77 |
| pair_16 | 246 | `l3_rk4_static_fisher` | `completed` | 150 | 0.7873 | 0.7693 | 0.8142 | 1.0686 | 0.827 | 0.4199 | 1.8420 | 8.79 | 236.47 | 48.55 | 641.49 | 938.30 |
| pair_17 | 247 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8332 | 0.8338 | 0.8324 | 0.6034 | 0.962 | 0.3427 | 1.7510 | 9.44 | 210.09 | 46.22 | 469.67 | 738.35 |
| pair_18 | 248 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8284 | 0.8237 | 0.8353 | 0.8263 | 0.904 | 0.3885 | 1.5223 | 8.54 | 213.67 | 43.18 | 331.39 | 599.58 |
| pair_19 | 249 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8620 | 0.8786 | 0.8371 | 0.4250 | 0.942 | 0.4401 | 1.0418 | 8.21 | 210.92 | 45.26 | 218.43 | 485.68 |

## Required `must_report` lines

- `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
- `[P-7] control quarter_exposure_stress is reported only and does not block`
