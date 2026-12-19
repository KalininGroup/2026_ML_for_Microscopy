# Challenge 2.4 (`L3 internal_holdback`, `52` params) — Single-Shot Unseen Evaluation (`230–249`, `n = 20`)

**Date:** `2026-12-17` (JST) · **Branch:** `feat/challenge-2-4-l3` · **Status:** **PASS — Clears All Pre-Registered Amendment 6 `v1.1.0` Holdback Criteria (`B-1`, `B-2`, `B-3`)**  
**Holdback Run Commit (Pre-Wiring Snapshot):** `5c0917dc2fce91ff802a9f697ee8e0bb01b8e6fc` (`src/` and `scripts/` bit-identical to pre-calibration freeze `9453eb0e3f716afcd4e890dc95b48675850f2122`)  
**Frozen L3 Policy SHA-256 (`src/mic_agent/policies/column_l3.py`):** `af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653` (`pinned=True`)  
**Frozen L1 Policy SHA-256 (`src/mic_agent/policies/column_inversion.py`, untouched):** `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f`  
**Frozen L2 Policy SHA-256 (`src/mic_agent/policies/column_l2_rk4.py`, untouched):** `839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e`  
**Manifest SHA-256 (`manifest_l3_internal_holdback.json`):** `7ce9fcda50c99703b227c313a1d6d728bb8412ebbf02120ab194cc42a9289790`  
**Calibration Receipt Applied (`calibration_c_receipt.json`):** `36e569b74ac55fef0d398d24fc6a6040289637fe65d4b89fddb3e32557737f92`  
**Protected Ledger SHA-256 (`protected_split_ledger_summary.json`):** `7ff4b70fb15544d3869a934211b600c1fa13c2f8b00ceec6e7c14d6a0354781c` (`300` total entries = `210` L1/L2 + `30` L3 `calibration_dev` + `60` L3 `internal_holdback`, all `completed`)  
**Archived Files:** `results.json` · `summary.md` · `protected_split_ledger_summary.json` · `NOTES.md`

> **Digital-Twin Disclosure (`B-8`).** Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / `emtwin` `ColumnOracle` simulator at commit `82263a15a1d7be477c970e7fa24680b154ec2aea` (`FakeSentinelColumnOracle` in synthetic checks). No physical Titan 300 or JEOL hardware transfer is claimed or measured.

### Required `g_preflight.py` `must_report` Lines (`bench/COLUMN_2_4_PROTOCOL.md` §5)
1. `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
2. `[P-7] control quarter_exposure_stress is reported only and does not block`

---

## 1. Aggregate Calibrated & Raw Results (`seeds 230–249`, `n = 20` Columns / Arm)

Single-shot execution under exact Amendment 7 parameters (`150` binning-8 images at `exposure_s = 0.01 s`, `53.0330` weighted full acquisitions = `1.77%` of `3,000` per physics episode; `nominal_design` = `0` acq):
- **Integrity (`60/60` completed):** `failed = 0`, `exceptions = 0`, `incomplete_budget = 0`, `missing_params = 0`, `rejected_calls_count = 0`, `invalid_s_raw_count = 0`, `skipped_stages = 0`, `n_fit_valid = 20/20` per arm, `shm_clean_after = True`.
- **Stage timing & `stopped_for_time` check (**Dated correction, 2026-12-17 JST, A-023 MF-1, `bench/COLUMN_2_4_PROTOCOL.md:206`**):** A prior draft of this bullet read an unused `stage_trace` key rather than `policy_report["stages"]` and reported `stopped_for_time = 0` across all arms. Verifying directly against `results.json` (which is preserved completely untouched per `B-3`), **deployed `l3_rk4_fixed_sweep` had `0` `stopped_for_time` stages and `0` `skipped` stages (`20/20` columns)**, whereas **comparator `l3_rk4_static_fisher` had `2` stages with `stopped_for_time = True`**: `Seed 230` `C_active_row_polish` (`start_index = 1`, `iters = 4`, `n_frames = 150`) and `Seed 231` `C_joint_all_frames` (`start_index = 2`, `iters = 16`, `n_frames = 150`), both with `150/150` acquisitions completed and `0` `skipped` stages under concurrent host load during wave 1.

| Frozen L3 Arm (Amendment 7 Role) | Locked `c_L3` | Cal Mean (Med / Min) | Cal Acc | Cal Int | Cal `±2σ` Cov (Min) | Cal Ident (`W/C/N`, §6.1) | Cols `> 0.50` | Raw Mean (Med) | Raw `z` MAE (mm) | Hyst MAE | Upst norm MAE | Raw Ident (`W/C/N`) | `χ²/valid` | Conv | Mean Wall (`s`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `nominal_design` (`0` acq baseline) | `1.1025` | `0.3868` (`0.3850` / `0.3381`) | `0.3330` | `0.4675` | `0.954` (`0.904`) | `0.00 / 0.00 / 52.00` | `0 / 20` | `0.3919` (`0.3905`) | `1.5693` | `0.00286` | `0.7427` | `0.00 / 0.00 / 52.00` | NA | `20/20` | `11.22` |
| **`l3_rk4_fixed_sweep`** (**Selected Fallback Deployment Arm**) | **`1.0067391996880706`** | **`0.7817`** (**`0.8198`** / **`0.5470`**) | `0.7802` | **`0.7840`** | `0.889` (`0.538`) | **`22.65 / 19.05 / 10.30`** | **`20 / 20`** | `0.7818` (`0.8199`) | `1.0421` | `0.00055` | **`0.3598`** | `22.70 / 19.15 / 10.15` | **`2.338`** | `16/20` | **`708.47`** |
| `l3_rk4_static_fisher` (Comparator, `B-5`) | `1.5885718170529144` | `0.7973` (`0.8010` / `0.6478`) | **`0.8106`** | `0.7774` | **`0.971`** (**`0.692`**) | `20.25 / 16.40 / 15.35` | **`20 / 20`** | **`0.8115`** (`0.8189`) | **`0.8926`** | **`0.00047`** | `0.3788` | **`24.25 / 19.70 / 8.05`** | `2.512` | `18/20` | `792.62` |

- **Worst & Best Unseen Columns (Calibrated):**
  - `l3_rk4_fixed_sweep`: worst = Seed `247` (`0.5470`, raw `0.5470`, `z MAE = 2.7962 mm`, cal cov `0.538`), best = Seed `234` (`0.8636`, raw `0.8639`, `z MAE = 0.3652 mm`, cal cov `1.000`).
  - `l3_rk4_static_fisher`: worst = Seed `232` (`0.6478`, raw `0.6364`, `z MAE = 1.8883 mm`, cal cov `0.692`), best = Seed `238` (`0.8558`, raw `0.8655`, `z MAE = 0.4242 mm`, cal cov `0.981`).
- **Executive Reading & Pre-Registered Selection Fidelity (`B-2`, `B-5`):**
  - On the `20` unseen columns (`230–249`), comparator **`l3_rk4_static_fisher`** (`c_L3 = 1.5886`) leads on mean calibrated total (`0.7973` cal / `0.8115` raw), raw accuracy (`0.8106`), axial error (`0.8926 mm`), convergence (`18/20`), and calibrated `±2σ` coverage (`97.1%`, worst column `69.2%`), while pre-registered deployed **`l3_rk4_fixed_sweep`** (`c_L3 = 1.0067`, effectively at the `1.0` floor) scores `0.7817` cal / `0.7818` raw (`0.7802` cal acc, `1.0421 mm` axial MAE, `16/20` conv) with `88.9%` mean calibrated `±2σ` coverage and three columns at `<= 0.577` calibrated coverage (Seed `232`: `0.577`, Seed `246`: `0.577`, Seed `247`: `0.538`). With `c_L3 = 1.0067`, `l3_rk4_fixed_sweep` yields higher calibrated interval (`0.7840` vs `0.7774`) and `+2.40 well` parameters (`22.65` vs `20.25`), and clears all `20/20` columns above `0.50` (`min = 0.5470`).
  - Paired comparison (`l3_rk4_static_fisher` vs `l3_rk4_fixed_sweep`, `20/20` pairs, `0` dropped): raw ΔTotal = `+0.0296` (`95% CI [-0.0006, +0.0655]`), raw Δz = `+0.1495 mm` (`+14.3%`, `10/20` axial wins, `95% CI [-0.1114, +0.4534] mm`), raw ΔInt = `+0.0285`, raw ΔCov = `+0.0048`, Gate H3 (`230–234`) = `False`.
  - Why deployed arm stays locked (`B-2`): Amendment 7 selected `l3_rk4_fixed_sweep` (`c_L3 = 1.0067`) **before** `230–249` opened based strictly on `calibration_dev (220–229)` (`0.8052 > 0.7784`), so keeping the pre-registered fallback arm without post-hoc holdback switching is mandatory under `B-2`, with both arms reported side-by-side (`B-5`).

---

## 2. Amendment 6 `v1.1.0` Promotion Bar Check

| Criterion (`bench/COLUMN_2_4_PROTOCOL.md` Amendment 6) | Threshold | Selected Deployment (`l3_rk4_fixed_sweep`, `c=1.0067`) | Comparator (`l3_rk4_static_fisher`, `c=1.5886`) | Status |
|---|---:|---:|---:|---|
| Unseen (`230–249`, `n=20`) mean calibrated total | `> 0.72` | **`0.7817`** (`+0.0617` margin) | `0.7973` | **PASS** |
| Columns with calibrated total `> 0.50` | `>= 18 / 20` | **`20 / 20`** (`worst = 0.5470`) | `20 / 20` (`worst = 0.6478`) | **PASS** |
| Weighted full acquisitions per column | `<= 150.0` (`<= 5.0%`) | **`53.0330`** (`1.77%`, `150` bin-8 frames) | `53.0330` (`1.77%`) | **PASS** |
| Single-column runtime vs organiser cap (`5400 s`) | `< 5400 s` | `409.9–865.1 s` uncontended waves (`230`/`231` loaded `1737–2119 s`, still `0` timeouts) | `443.8–959.6 s` uncontended (`230`/`231` `2253–2263 s`) | **PASS** |

---

## 3. Per-Column Breakdown (`230–249`, `n = 20`)

| Seed | Nom Cal | Fixed Cal | Fixed Raw | Fixed z (mm) | Fixed Cal Cov | Fixed Wall (s) | Fisher Cal | Fisher Raw | Fisher z (mm) | Fisher Cal Cov |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 230 | 0.4149 | 0.8200 | 0.8201 | 0.5938 | 0.942 | 1736.9 | 0.7704 | 0.7896 | 1.2585 | 1.000 |
| 231 | 0.3828 | 0.8400 | 0.8403 | 0.6096 | 1.000 | 2118.8 | 0.7586 | 0.7621 | 1.0405 | 0.942 |
| 232 | 0.3465 | 0.6337 | 0.6337 | 1.9657 | 0.577 | 1023.4 | 0.6478 | 0.6364 | 1.8883 | 0.692 |
| 233 | 0.4084 | 0.8196 | 0.8198 | 0.7642 | 0.962 | 514.0 | 0.8382 | 0.8485 | 0.5275 | 1.000 |
| 234 | 0.3916 | 0.8636 | 0.8639 | 0.3652 | 1.000 | 409.9 | 0.8383 | 0.8536 | 0.7320 | 0.981 |
| 235 | 0.3753 | 0.7898 | 0.7896 | 0.8831 | 0.827 | 488.2 | 0.8369 | 0.8578 | 0.4036 | 0.981 |
| 236 | 0.3853 | 0.8441 | 0.8443 | 0.4798 | 0.981 | 668.2 | 0.8213 | 0.8439 | 0.6103 | 1.000 |
| 237 | 0.4138 | 0.8231 | 0.8232 | 0.7916 | 0.942 | 442.0 | 0.8168 | 0.8329 | 0.6295 | 0.981 |
| 238 | 0.4052 | 0.8626 | 0.8629 | 0.4089 | 0.962 | 475.7 | 0.8558 | 0.8655 | 0.4242 | 0.981 |
| 239 | 0.4356 | 0.7388 | 0.7389 | 1.4094 | 0.904 | 503.4 | 0.7855 | 0.7996 | 1.2643 | 1.000 |
| 240 | 0.3592 | 0.7981 | 0.7985 | 0.9054 | 1.000 | 584.4 | 0.7806 | 0.8008 | 1.0190 | 1.000 |
| 241 | 0.3381 | 0.8302 | 0.8305 | 0.6643 | 1.000 | 533.9 | 0.8035 | 0.8242 | 0.6849 | 1.000 |
| 242 | 0.3700 | 0.8361 | 0.8363 | 0.6738 | 0.923 | 506.2 | 0.7979 | 0.8116 | 0.9293 | 0.962 |
| 243 | 0.3524 | 0.6918 | 0.6918 | 2.3373 | 0.827 | 515.8 | 0.7673 | 0.7720 | 1.3291 | 0.962 |
| 244 | 0.4056 | 0.8491 | 0.8493 | 0.4827 | 0.962 | 687.8 | 0.7866 | 0.8060 | 0.9377 | 0.981 |
| 245 | 0.3769 | 0.8438 | 0.8441 | 0.6289 | 1.000 | 445.6 | 0.7985 | 0.8136 | 1.2503 | 1.000 |
| 246 | 0.4147 | 0.6476 | 0.6473 | 1.9285 | 0.577 | 865.1 | 0.7727 | 0.7873 | 1.0686 | 0.962 |
| 247 | 0.3429 | **0.5470** | 0.5470 | 2.7962 | 0.538 | 683.8 | 0.8120 | 0.8332 | 0.6034 | 1.000 |
| 248 | 0.3847 | 0.7609 | 0.7608 | 1.3798 | 0.962 | 516.9 | 0.8134 | 0.8284 | 0.8263 | 1.000 |
| 249 | 0.4322 | 0.7944 | 0.7945 | 0.7747 | 0.904 | 449.5 | 0.8444 | 0.8620 | 0.4250 | 1.000 |

---

## 4. Recorded Run (`B-7`, `B-10`)

- **Command (EXACT Amendment 7 pinned configuration):**
  ```bash
  python scripts/run_column_2_4.py --manifest runs/column_2_4/manifest_l3_internal_holdback.json --level L3 --seeds 230 231 232 233 234 235 236 237 238 239 240 241 242 243 244 245 246 247 248 249 --arms nominal_design l3_rk4_fixed_sweep l3_rk4_static_fisher --max-acquisitions 150 --exposure-s 0.01 --numba-threads 6 --workers 4 --timeout-s 2400 --policy-path src/mic_agent/policies/column_l3.py --expected-policy-sha256 af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653 --freeze-record runs/column_2_4/freeze_record_l3_af7704c5.json --calibration-c-receipt bench/results/2026-12-17-column-2-4-l3-calibration/calibration_c_receipt.json --gate-g1-reviewer member2 --gate-g1-approved-at 2026-12-17T03:35:00+09:00 --seed-order-rng 20261215 --out runs/column_2_4/2026-12-17-l3-holdback
  ```
- **Cold `/dev/shm/mic_column_*` clean after exit (`shm_clean_after = True`, `shared_active = False`, `leaked = 0`).**
