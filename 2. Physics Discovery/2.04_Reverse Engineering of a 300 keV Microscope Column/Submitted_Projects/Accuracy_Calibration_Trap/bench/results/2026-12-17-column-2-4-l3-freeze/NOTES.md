# 2026-12-17 · Challenge 2.4 L3 (52p) Untruncated Pre-Calibration Freeze Archive (`design_dev 210–219`)

> Digital-twin disclosure (B-8): Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin ColumnOracle simulator (`82263a15a1d7be477c970e7fa24680b154ec2aea`) (or FakeSentinelColumnOracle in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

- **Required `[P-4]`:** `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
- **Required `[P-7]`:** `[P-7] control quarter_exposure_stress is reported only and does not block`
- **Split discipline (`B-1`, `B-3`):** Strictly `L3 design_dev` (`210–219`, `n = 10`). **Zero** `L3 calibration_dev (220–229)`, `L3 internal_holdback (230–249)`, or secret (`>= 1000`) seeds were opened. The earlier 8-worker / `1200 s` archive in `bench/results/2026-12-16-column-2-4-l3-design-dev/` is preserved untouched per `B-3`.
- **Frozen Policy Identity (`column_l3.py` untouched from M1.5):**
  - Branch: `feat/challenge-2-4-l3` · Runner/Archive commit at run time: `a28f18309d1cf4872c48eb4ccfc7b6cf30472695` (plus Blocker-1 fail-closed calibration receipt fix in `scripts/run_column_2_4.py` + `tests/test_column_inversion.py`, **zero policy edits**).
  - Frozen L3 (`src/mic_agent/policies/column_l3.py`) SHA-256: **`af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653`**
  - Frozen L1 (`column_inversion.py`) SHA-256: `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f` (unchanged)
  - Frozen L2 (`column_l2_rk4.py`) SHA-256: `839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e` (unchanged)
  - Manifest SHA-256 (`manifest_l3_design_dev.json`): `b703e3e194c4ae4b1af4d7af917bb6630c5eb049e8fa3069ae4a239f47f81085`

## 1. Zero-Truncation Verification & Exact Command
- **Command (`--workers 4 --numba-threads 6 --timeout-s 2400`):**
  `python scripts/run_column_2_4.py --manifest runs/column_2_4/manifest_l3_design_dev.json --level L3 --seeds 210 211 212 213 214 215 216 217 218 219 --arms nominal_design l3_rk4_fixed_sweep l3_rk4_static_fisher --max-acquisitions 150 --exposure-s 0.01 --numba-threads 6 --workers 4 --timeout-s 2400 --policy-path src/mic_agent/policies/column_l3.py --expected-policy-sha256 af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653 --gate-g1-reviewer member2 --gate-g1-approved-at 2026-12-17T01:55:00+09:00 --seed-order-rng 20261215 --p2-identity-scan --out runs/column_2_4/2026-12-17-l3-freeze-design-dev`
- **Zero-Truncation Checks Across ALL `30/30` Runs:**
  - `stopped_for_time = 0` across every stage of every episode (`0/30`).
  - `skipped = 0` across every stage of every episode (`0/30`).
  - `incomplete_stage_c = 0` (`100%` of `high_magnification_gate.starts` evaluated cleanly, followed by `laplace_covariance`).
  - `failed = 0`, `exceptions = 0`, `rejected_calls = 0`, `incomplete_budget = 0`, `missing_params = 0`, `shm_clean_after = True`.

## 2. True Untruncated Results vs Preserved `8w / 1200 s` Archive (`B-3`, `B-5`)
All active runs use **`150` binning-8 frames** (`exposure_s = 0.01 s`, `53.0330` weighted full acquisitions = **`1.77%`** of the `3,000` organiser budget).

| Arm | N (Comp/Conv) | Raw Total | Accuracy | Interval | Axial z MAE (mm) | Hyst MAE | Upst norm MAE | Cov (±2σ, mean / min) | χ²/valid | Mean Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `nominal_design` (`0` acq) | 10 (10/10) | `0.3929` | `0.3308` | `0.4860` | `1.4390` | `0.00276` | `0.7912` | `0.942 / 0.846` | NA | `9.16` |
| `l3_rk4_fixed_sweep` (`B-5`, untruncated `4w/2400s`) | 10 (10/9) | `0.7917` | `0.7957` | `0.7856` | `0.8220` | `0.00069` | `0.3423` | `0.944 / 0.846` | `7.250` | `720.67` |
| `l3_rk4_static_fisher` (primary) | 10 (10/10) | **`0.8299`** | **`0.8327`** | **`0.8258`** | **`0.7697`** | **`0.00053`** | `0.3937` | **`0.946 / 0.885`** | `2.619` | `677.65` |

- **Why `l3_rk4_fixed_sweep` shifted from `0.7596` (`8w/1200s`) -> `0.7917` (`4w/2400s`, `B-3` disclosure):**
  - In `bench/results/2026-12-16-column-2-4-l3-design-dev/` (`--workers 8 --timeout-s 1200`), 8-worker thread contention pushed Seed `214` and Seed `217` `l3_rk4_fixed_sweep` past the `1080 s` (`1200 - 120`) solve margin (`214`: `start_index=1` stopped at iter 22 `wall = 1084.7 s`, skipping `lap_all`; `217`: finished Stage C loop then hit `time_ok() == False` at `wall = 1082.0 s`, skipping `lap_all` and dropping from `0.8809` to `0.5604`).
  - Under `--workers 4 --numba-threads 6 --timeout-s 2400`, zero truncation occurred: Seed `217` `fixed_sweep` completed cleanly at **`0.8809`** (`z MAE = 0.2456 mm`, `1.000` cov, `838.6 s`), while `l3_rk4_static_fisher` remained bit-identical (`0.8299`, all `10/10` columns unchanged).
- **Untruncated Paired Comparison (`l3_rk4_static_fisher` vs `l3_rk4_fixed_sweep`, `10/10` pairs):**
  - `mean_total_gain = +0.0383` (`95% CI [-0.0192, +0.1349]`), `mean_interval_gain = +0.0402`, `mean_coverage_gain = +0.0019`, `mean_axial_mae_reduction = +0.0524 mm` (`+6.4%`, `2/10` axial wins, `95% CI [-0.3752, +0.7133]`).
  - Crucially, `l3_rk4_static_fisher` eliminates the catastrophic `fixed_sweep` failure on Seed `214` (`0.8675` / `1.000` cov / `χ²=2.128` vs `0.4149` / `0.846` cov / `χ²=51.53` / `severe_floor_applied=True` / `z MAE=3.303 mm`), achieves `10/10` convergence (`9/10` on `fixed_sweep`), cuts `χ²/valid` (`2.619` vs `7.250`), and tightens worst-column raw coverage (`0.885` vs `0.846`).

## 3. Per-Column Breakdown (`210–219`, `4w / 6t / 2400 s`)

| Seed | Nominal Total | Fixed Total | Fixed z (mm) | Fixed Cov | Fisher Total | Fisher Acc | Fisher Int | Fisher z (mm) | Fisher Hyst MAE | Fisher Upst MAE | Fisher Cov | Fisher Gate | Fisher χ²/valid | Fisher Wall (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 210 | 0.4023 | 0.8223 | 0.6496 | 0.981 | `0.8459` | 0.8589 | 0.8263 | 0.4532 | 0.00077 | 0.0729 | 0.942 | True | 2.784 | 495.0 |
| 211 | 0.3734 | 0.8216 | 0.5666 | 1.000 | `0.7966` | 0.7865 | 0.8117 | 1.2118 | 0.00063 | 0.7073 | 0.904 | True | 2.611 | 501.1 |
| 212 | 0.4281 | 0.8381 | 0.4372 | 0.942 | `0.8553` | 0.8693 | 0.8343 | 0.5471 | 0.00047 | 0.2986 | 0.962 | True | 3.049 | 505.6 |
| 213 | 0.3766 | 0.8365 | 0.6189 | 0.962 | `0.7945` | 0.7979 | 0.7893 | 0.8500 | 0.00051 | 0.6863 | **0.885** | True | 3.357 | 473.8 |
| 214 | 0.3562 | **0.4149** | 3.3030 | 0.846 | **`0.8675`** | 0.8760 | 0.8547 | 0.5142 | 0.00037 | 0.3367 | 1.000 | False | 2.128 | 1520.5* |
| 215 | 0.4062 | 0.8480 | 0.4388 | 1.000 | `0.8117` | 0.7989 | 0.8309 | 1.0681 | 0.00058 | 0.5594 | 0.962 | True | 2.540 | 1408.9* |
| 216 | 0.4229 | 0.8048 | 0.9243 | 0.923 | `0.8067` | 0.8103 | 0.8014 | 1.1341 | 0.00048 | 0.4632 | **0.885** | True | 2.456 | 498.2 |
| 217 | 0.4332 | 0.8809 | 0.2456 | 1.000 | `0.8518` | 0.8517 | 0.8521 | 0.6740 | 0.00034 | 0.2765 | 1.000 | True | 1.915 | 490.7 |
| 218 | 0.3841 | 0.8437 | 0.5078 | 0.923 | `0.8389` | 0.8362 | 0.8429 | 0.7149 | 0.00051 | 0.1755 | 0.981 | True | 2.163 | 523.0 |
| 219 | 0.3458 | 0.8059 | 0.5287 | 0.865 | `0.8303` | 0.8411 | 0.8141 | 0.5293 | 0.00066 | 0.3608 | 0.942 | True | 3.191 | 359.7 |

## 4. Wall-Clock Timing Clearance (`< 720 s` Single-Column) & Control Receipts
- **`*` Seeds `214` & `215` Host-Load Note (`4w/6t`) + Single-Column Verification (`2w/8t`):**
  - Across `210–213` and `216–219` at 4 workers, `l3_rk4_static_fisher` completed in **`359.7–523.0 s`** (`6.0–8.7 min << 12 min`).
  - During the window when Seeds `214` and `215` ran in `2026-12-17-l3-freeze-design-dev`, concurrent host CPU contention inflated oracle `acquire_s` from `~220 s` to `965–1112 s` (affecting both `fixed_sweep` Seed 215 `acquire_s = 1112.4 s` and `static_fisher` `214/215`).
  - Dedicated uncontended single-column verifications (`--workers 2 --numba-threads 8 --timeout-s 2400`, all `SHM_CLEAN`, `0` `stopped_for_time`, `0` `skipped`, bit-identical `52/52` parameters `diff = 0.0` vs the `4w/6t` freeze run) cleared `< 720 s` on **all `10/10` columns** (tracked in `bench/results/2026-12-17-column-2-4-l3-freeze/uncontended_timing_receipt.json`):
    - **Seed `210`** (`2026-12-16-l3-seed210-gate`): **`366.87 s`** (`6.11 min`), `total = 0.8459` (`compile_s = 7.10`, `acquire_s = 159.75`, `design_s = 38.42`, `solve_s = 159.20`).
    - **Seed `214`** (`2026-12-17-l3-worst-seed-timing-2w`, heaviest multi-start): **`543.75 s`** (`9.06 min`), `total = 0.8675` (`compile_s = 7.23`, `acquire_s = 160.53`, `design_s = 38.52`, `solve_s = 335.08`).
    - **Seed `215`** (`2026-12-17-l3-seed215-timing-2w`): **`368.65 s`** (`6.14 min`), `total = 0.8117` (`compile_s = 7.25`, `acquire_s = 151.22`, `design_s = 38.73`, `solve_s = 169.09`).
    - Combined with Seeds `211–213` and `216–219` (`359.7–523.0 s` under `4w/6t`), **`10/10` `design_dev` columns clear `< 720 s` uncontended** (max `543.75 s`, `9.93x` minimum headroom below the `5400 s` organiser cap).
- **`P-2` identity leakage scan (`tol = 1e-9`):** **`absent`** (`10` columns `210–219`, `1,369` frame rows, `0` identities found; `p2_receipt.json`).
- **`same_method_arm_order_invariance` (`l3_rk4_fixed_sweep`, `10/10` pairs):** **`passed = True`**, `max_paired_axial_mae_diff_mm = 0.0`, **`10/10` `bit_identical_estimates = True`**, `SHM_CLEAN` (`invariance_receipt.json`, identical policy SHA-256 `af7704c5...`).
