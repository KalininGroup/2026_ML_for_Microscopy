# Challenge 2.4 (L3 / design_dev / pinned_oracle) Run Summary

> Digital-twin disclosure (B-8): Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin ColumnOracle simulator (or FakeSentinelColumnOracle in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

- **Commit:** `a28f18309d1cf4872c48eb4ccfc7b6cf30472695`
- **Command:** `python scripts/run_column_2_4.py --manifest runs/column_2_4/manifest_l3_design_dev.json --level L3 --seeds 210 211 212 213 214 215 216 217 218 219 --arms nominal_design l3_rk4_fixed_sweep l3_rk4_static_fisher --max-acquisitions 150 --exposure-s 0.01 --numba-threads 6 --workers 4 --timeout-s 2400 --policy-path src/mic_agent/policies/column_l3.py --expected-policy-sha256 af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653 --gate-g1-reviewer member2 --gate-g1-approved-at 2026-12-17T01:55:00+09:00 --seed-order-rng 20261215 --p2-identity-scan --out runs/column_2_4/2026-12-17-l3-freeze-design-dev`
- **Policy SHA-256:** `af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653`
- **Manifest SHA-256:** `b703e3e194c4ae4b1af4d7af917bb6630c5eb049e8fa3069ae4a239f47f81085`
- **Numba threads / Workers / Exposure:** `6` / `4` / `0.01` s (`binning=8`, `150` max acq/run, `stress_s1=False`)
- **`/dev/shm/mic_column_*` clean after (shared_active=False, leaked=0):** `True`
- **Gate M1 5-pair (10-run) projection:** serial `78.19 min`, 2-worker parallel `39.10 min` (cap `60.0 min`)
- **Integrity counts:** `failed=0`, `exceptions=0`, `incomplete_budget=0`, `missing_params=0`

## Arm Aggregates

| Arm | N (Comp/Conv) | Total | Acc | Int | Axial z MAE (mm) | Cov (±2σ) | Min Cov | Mean 4s/p | χ²/valid | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_design` | 10 (10/10) | 0.3929 | 0.3308 | 0.4860 | 1.4390 | 0.942 | 0.846 | 4.000 | NA | 9.16 |
| `l3_rk4_fixed_sweep` | 10 (10/9) | 0.7917 | 0.7957 | 0.7856 | 0.8220 | 0.944 | 0.846 | 1.374 | 7.250 | 720.67 |
| `l3_rk4_static_fisher` | 10 (10/10) | 0.8299 | 0.8327 | 0.8258 | 0.7697 | 0.946 | 0.885 | 0.900 | 2.619 | 677.65 |

## L3 Hysteresis & Upstream Summary

| Arm | Hyst MAE | Upstream norm MAE |
| --- | ---: | ---: |
| `nominal_design` | 0.00276 | 0.7912 |
| `l3_rk4_fixed_sweep` | 0.00069 | 0.3423 |
| `l3_rk4_static_fisher` | 0.00053 | 0.3937 |

## Paired Comparison vs `l3_rk4_fixed_sweep`

| Arm | Pairs (Wins) | Mean Δz (mm) | Rel Δz (%) | 95% CI (mm) | ΔTotal | ΔInterval | ΔCov | H3 Blocked | H3 Pass | Dropped |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `nominal_design` | 10/10 (1/10) | -0.6170 | -75.1% | [-1.0200, -0.0226] | -0.3988 | -0.2995 | -0.002 | `False` | `False` | 0 |
| `l3_rk4_static_fisher` | 10/10 (2/10) | +0.0524 | +6.4% | [-0.3752, +0.7133] | +0.0383 | +0.0402 | +0.002 | `False` | `False` | 0 |

## P-2 Identity Scan (`tol=1e-9`)

- **Status:** `absent` (`n_columns=10`, `n_rows=1369`, `identities=0`)

## Runs

| Pair | Seed | Arm | Status | Acq | Total | Accuracy | Interval | Axial z MAE (mm) | Coverage (±2σ) | Nom Total | Nom z MAE (mm) | Compile (s) | Acquire (s) | Design (s) | Solve (s) | Wall (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pair_00 | 210 | `nominal_design` | `completed` | 0 | 0.4023 | 0.3459 | 0.4869 | 1.0902 | 0.962 | 0.4023 | 1.0902 | 7.40 | 0.00 | 0.00 | 0.00 | 8.41 |
| pair_01 | 211 | `nominal_design` | `completed` | 0 | 0.3734 | 0.3115 | 0.4663 | 1.5154 | 0.846 | 0.3734 | 1.5154 | 7.29 | 0.00 | 0.00 | 0.00 | 8.32 |
| pair_02 | 212 | `nominal_design` | `completed` | 0 | 0.4281 | 0.3802 | 0.5000 | 1.5073 | 1.000 | 0.4281 | 1.5073 | 8.54 | 0.00 | 0.00 | 0.00 | 9.48 |
| pair_03 | 213 | `nominal_design` | `completed` | 0 | 0.3766 | 0.3086 | 0.4786 | 1.5449 | 0.923 | 0.3766 | 1.5449 | 7.74 | 0.00 | 0.00 | 0.00 | 8.63 |
| pair_04 | 214 | `nominal_design` | `completed` | 0 | 0.3562 | 0.2756 | 0.4772 | 1.4934 | 0.923 | 0.3562 | 1.4934 | 8.34 | 0.00 | 0.00 | 0.00 | 9.38 |
| pair_05 | 215 | `nominal_design` | `completed` | 0 | 0.4062 | 0.3476 | 0.4942 | 1.2115 | 0.981 | 0.4062 | 1.2115 | 8.06 | 0.00 | 0.00 | 0.00 | 9.01 |
| pair_06 | 216 | `nominal_design` | `completed` | 0 | 0.4229 | 0.3771 | 0.4916 | 1.2501 | 0.962 | 0.4229 | 1.2501 | 8.46 | 0.00 | 0.00 | 0.00 | 9.41 |
| pair_07 | 217 | `nominal_design` | `completed` | 0 | 0.4332 | 0.4067 | 0.4729 | 1.4770 | 0.865 | 0.4332 | 1.4770 | 8.82 | 0.00 | 0.00 | 0.00 | 9.92 |
| pair_08 | 218 | `nominal_design` | `completed` | 0 | 0.3841 | 0.3102 | 0.4950 | 1.5345 | 0.981 | 0.3841 | 1.5345 | 8.31 | 0.00 | 0.00 | 0.00 | 9.23 |
| pair_09 | 219 | `nominal_design` | `completed` | 0 | 0.3458 | 0.2445 | 0.4978 | 1.7657 | 0.981 | 0.3458 | 1.7657 | 8.88 | 0.00 | 0.00 | 0.00 | 9.83 |
| pair_00 | 210 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8223 | 0.8251 | 0.8181 | 0.6496 | 0.981 | 0.4023 | 1.0902 | 7.31 | 226.35 | 21.06 | 210.73 | 468.27 |
| pair_01 | 211 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8216 | 0.8241 | 0.8178 | 0.5666 | 1.000 | 0.3734 | 1.5154 | 7.36 | 229.89 | 21.85 | 222.99 | 484.55 |
| pair_02 | 212 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8381 | 0.8555 | 0.8119 | 0.4372 | 0.942 | 0.4281 | 1.5073 | 8.58 | 210.43 | 23.13 | 228.72 | 473.42 |
| pair_03 | 213 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8365 | 0.8462 | 0.8221 | 0.6189 | 0.962 | 0.3766 | 1.5449 | 7.88 | 218.53 | 22.10 | 289.46 | 540.71 |
| pair_04 | 214 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.4149 | 0.3808 | 0.4660 | 3.3030 | 0.846 | 0.3562 | 1.4934 | 8.63 | 480.12 | 24.28 | 1083.32 | 1600.50 |
| pair_05 | 215 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8480 | 0.8640 | 0.8239 | 0.4388 | 1.000 | 0.4062 | 1.2115 | 8.15 | 1112.44 | 24.58 | 247.34 | 1401.20 |
| pair_06 | 216 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8048 | 0.7806 | 0.8409 | 0.9243 | 0.923 | 0.4229 | 1.2501 | 8.63 | 214.52 | 24.83 | 243.48 | 494.20 |
| pair_07 | 217 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8809 | 0.9053 | 0.8443 | 0.2456 | 1.000 | 0.4332 | 1.4770 | 8.49 | 221.08 | 24.96 | 581.57 | 838.63 |
| pair_08 | 218 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8437 | 0.8550 | 0.8267 | 0.5078 | 0.923 | 0.3841 | 1.5345 | 8.77 | 213.13 | 23.72 | 205.85 | 454.01 |
| pair_09 | 219 | `l3_rk4_fixed_sweep` | `completed` | 150 | 0.8059 | 0.8205 | 0.7839 | 0.5287 | 0.865 | 0.3458 | 1.7657 | 8.97 | 214.87 | 25.06 | 199.83 | 451.22 |
| pair_00 | 210 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8459 | 0.8589 | 0.8263 | 0.4532 | 0.942 | 0.4023 | 1.0902 | 7.35 | 233.83 | 41.03 | 209.97 | 494.98 |
| pair_01 | 211 | `l3_rk4_static_fisher` | `completed` | 150 | 0.7966 | 0.7865 | 0.8117 | 1.2118 | 0.904 | 0.3734 | 1.5154 | 7.36 | 229.51 | 42.46 | 219.27 | 501.07 |
| pair_02 | 212 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8553 | 0.8693 | 0.8343 | 0.5471 | 0.962 | 0.4281 | 1.5073 | 7.94 | 212.95 | 41.85 | 240.37 | 505.60 |
| pair_03 | 213 | `l3_rk4_static_fisher` | `completed` | 150 | 0.7945 | 0.7979 | 0.7893 | 0.8500 | 0.885 | 0.3766 | 1.5449 | 7.80 | 219.76 | 44.24 | 199.33 | 473.79 |
| pair_04 | 214 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8675 | 0.8760 | 0.8547 | 0.5142 | 1.000 | 0.3562 | 1.4934 | 8.70 | 965.33 | 44.12 | 495.79 | 1520.47 |
| pair_05 | 215 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8117 | 0.7989 | 0.8309 | 1.0681 | 0.962 | 0.4062 | 1.2115 | 8.41 | 1097.99 | 57.06 | 238.61 | 1408.93 |
| pair_06 | 216 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8067 | 0.8103 | 0.8014 | 1.1341 | 0.885 | 0.4229 | 1.2501 | 8.68 | 216.39 | 44.86 | 225.63 | 498.17 |
| pair_07 | 217 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8518 | 0.8517 | 0.8521 | 0.6740 | 1.000 | 0.4332 | 1.4770 | 8.52 | 219.67 | 46.23 | 213.60 | 490.73 |
| pair_08 | 218 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8389 | 0.8362 | 0.8429 | 0.7149 | 0.981 | 0.3841 | 1.5345 | 8.26 | 219.67 | 47.32 | 244.94 | 523.04 |
| pair_09 | 219 | `l3_rk4_static_fisher` | `completed` | 150 | 0.8303 | 0.8411 | 0.8141 | 0.5293 | 0.942 | 0.3458 | 1.7657 | 8.60 | 182.89 | 44.71 | 121.04 | 359.70 |

## Required `must_report` lines

- `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
- `[P-7] control quarter_exposure_stress is reported only and does not block`
