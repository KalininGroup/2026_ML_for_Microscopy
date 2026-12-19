# Challenge 2.4 (`L2 internal_holdback`, `33` params) — Single-Shot Calibrated Holdback Results (`130–149`)

**Date:** `2026-12-16` (JST) · **Branch:** `member2` · **Status:** **Single-Shot Complete (`60/60` episodes, `0` failures, `SHM_CLEAN`)**  
**Frozen L2 Code Commit (`Amendment 5` `<L2_FREEZE_SHA>`):** `b7134f1a9790b2d9ce336aba6924cfa52c2ae2bd` (`src/mic_agent/policies/column_l2_rk4.py` commit `0aa9029`)  
**Frozen L2 Policy SHA-256 (`src/mic_agent/policies/column_l2_rk4.py`):** `839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e` (`pinned=True`)  
**Frozen L1 Policy SHA-256 (`src/mic_agent/policies/column_inversion.py`, untouched):** `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f`  
**Holdback Manifest SHA-256 (`runs/column_2_4/manifest_l2_internal_holdback.json`):** `1b4fb2dfdf6f40240ff038a9134166bd152c68d7a7adab9b1eca733d6c2c57cb`  
**Calibration Receipt SHA-256 (`bench/results/2026-12-16-column-2-4-l2-calibration/calibration_c_receipt.json`):** `0ad3d968658f5c15e463d5368c01cb0128f95867f1252ae4e4db9bb332aec69a`  
**Machine Summary:** `bench/results/2026-12-16-column-2-4-l2-holdback/results.json` · **Auto Summary:** `bench/results/2026-12-16-column-2-4-l2-holdback/summary.md`

> **Digital-Twin Disclosure (`B-8`).** Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / `emtwin` `ColumnOracle` simulator (commit `82263a15`, `FakeSentinelColumnOracle` in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured, and at `n = 20` holdback columns any paired bootstrap 95% confidence interval spanning zero is treated as uncertain.

### Required `g_preflight.py` `must_report` Lines (`bench/COLUMN_2_4_PROTOCOL.md` §5)
1. `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
2. `[P-7] control quarter_exposure_stress is reported only and does not block`

---

## 1. Single-Shot Holdback Results (`seeds 130–149`, `n = 20` Columns / Arm)

All three frozen L2 arms completed `20/20` columns each (`60/60` episodes, `140` bin-8 images = `49.50` weighted full acquisitions = `1.65%` of `3,000` budget for physics arms; `0` acq for `nominal_design`; `0` failures, `0` exceptions, `0` incomplete budgets, `0` missing parameters, `0` invalid `s_raw`, `shm_clean_after = True`). Locked calibration multipliers `c_L2` come unchanged from `bench/results/2026-12-16-column-2-4-l2-calibration/calibration_c_receipt.json` (`B-1`, `B-2`, `B-3`) and were never refit on holdback.

### 1.1 Calibrated Holdback Scores (`sigma_cal = c_L2 * s_raw`, Amendment 3 §6.1 Identifiability `< 0.10 / < 0.50`)

| Frozen L2 Arm | N (`Comp/Conv`, `valid`) | Locked `c_L2` | Cal Total (`Med`) | Min..Max Cal Total (`< 0.50`) | Cal Acc | Cal Int | Cal `±2σ` Cov (`Min`) | Cal Ident (`W/C/N`, §6.1) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `nominal_design` (`0` acq) | `20 (20/20, 20)` | `1.0` | `0.4333` (`0.4370`) | `0.3668` (s132)..`0.4898` (s130) (`20/20`) | `0.3926` | `0.4943` | `0.971` (`0.939`) | `0.00 / 0.00 / 33.00` |
| `l2_rk4_fixed_sweep` (`B-5`) | `20 (20/12, 20)` | `3.2301458555331077` | `0.8570` (`0.8686`) | `0.7302` (s149)..`0.9102` (s145) (`0/20`) | `0.8835` | `0.8173` | `0.982` (`0.727`) | `18.10 / 6.40 / 8.50` |
| **`l2_rk4_static_fisher` (Amd. 5 Primary)** | `20 (20/13, 20)` | `2.9134793674407256` | **`0.8771` (`0.8915`)** | **`0.7357` (s143)..`0.9392` (s147) (`0/20`)** | **`0.9024`** | **`0.8391`** | **`0.997` (`0.939`)** | **`18.15 / 6.70 / 8.15`** |

### 1.2 Raw Uncalibrated Diagnostics (`c = 1.0`)

| Frozen L2 Arm | Raw Total (`Med`) | Raw Int | Axial `z` MAE (`Med`, mm) | Width MAE (mm) | Gain MAE | Defl MAE (`mT/u`) | Rot MAE (`deg`) | Raw `±2σ` Cov (`Min`) | Raw Ident (`W/C/N`) | `χ²/valid` | Mean Wall (`s`, 10w) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `nominal_design` | `0.4333` (`0.4370`) | `0.4943` | `1.4802` (`1.4256`) | `0.5024` | `0.03800` | `0.007849` | `3.7808°` | `0.971` (`0.939`) | `0.00 / 0.00 / 33.00` | `NA` | `13.72` |
| `l2_rk4_fixed_sweep` | `0.8761` (`0.8807`) | `0.8649` | `0.6137` (`0.5970`) | **`0.0165`** | **`0.00179`** | `0.000126` | `0.0383°` | `0.756` (`0.364`) | `22.35 / 10.65 / 0.00` | `5.081` | `469.65` |
| **`l2_rk4_static_fisher`** | **`0.8991` (`0.9202`)** | **`0.8942`** | **`0.4973` (`0.3175`)** | `0.0185` | `0.00201` | **`0.000117`** | **`0.0349°`** | **`0.841` (`0.364`)** | `22.10 / 10.90 / 0.00` | `4.873` | **`465.01`** |

---

## 2. Paired Comparison vs `l2_rk4_fixed_sweep` (`n = 20`, `0` Dropped)

| Arm | Axial Wins | Mean `Δz` (mm) | Rel `Δz` | 95% CI `Δz` (mm) | Raw `ΔTotal` (95% CI) | Cal `ΔTotal` (Wins) | Cal `ΔInterval` (Wins) | H3 (`130–134`) |
|---|---:|---:|---:|---|---|---:|---:|---:|
| `nominal_design` | `0/20` | `-0.8665` | `-141.2%` | `[-1.0487, -0.6878]` | `-0.4428 [-0.4760, -0.4069]` | `-0.4237` | `-0.3230` | `False` |
| **`l2_rk4_static_fisher`** | **`13/20`** | **`+0.1164`** | **`+19.0%`** | `[-0.1402, +0.3460]` | `+0.0231 [-0.0177, +0.0591]` | **`+0.0201` (`13/20`)** | **`+0.0219` (`16/20`)** | `False` |

- **Split-half raw breakdown (`130–139` vs `140–149`, `n = 10` each, `l2_rk4_static_fisher` vs `l2_rk4_fixed_sweep`):**
  - First half (`130–139`): `5/10` axial wins, `z_mae = 0.4914` vs `0.5553 mm` (`+11.5%`), `raw total = 0.9044` vs `0.8847` (`ΔTotal = +0.0197`).
  - Second half (`140–149`): `8/10` axial wins, `z_mae = 0.5032` vs `0.6722 mm` (`+25.1%`), `raw total = 0.8938` vs `0.8674` (`ΔTotal = +0.0265`).
- **Gate H3 (`130–134`):** `False` (`rel_axial_mae_reduction_pct = +10.51%`, `axial_wins = 3`, `mean_total_gain = +0.0196`, `mean_interval_gain = +0.0417`, `sensitivity_increased = False`).

---

## 3. Amendment 5 Outcome, Diagnostics & Caveats (`B-2`, `B-8`, `R-5`)

- **Amendment 5 primary arm confirmed on holdback:** Pre-registered primary arm `l2_rk4_static_fisher` (`c_L2 = 2.9134793674407256`) achieved **`mean_calibrated_total = 0.8771`** (`0.997` calibrated `±2σ` coverage, minimum column coverage `0.939`, `0/20` columns `< 0.50`, minimum calibrated total `0.7357` on Seed `143`), outperforming both `l2_rk4_fixed_sweep` (`0.8570` cal total, `0.982` cov, `0.727` min cov) and `nominal_design` (`0.4333`) with zero selection contamination.
- **Blind tail-safety & Stage-C diagnostics (`R-5`):** Both physics arms achieved `20/20` `fit_valid = True` and `20/20` Stage-C `high_magnification_gate` acceptance (`misfit_within_gate`), with `severe_floor_applied = False` across all `40` physics episodes; `tail_safety` accepted genuine lower-misfit fallbacks on `12/20` `static_fisher` (`13/20` `converged`) and `15/20` `fixed_sweep` (`12/20` `converged`) episodes. Lowest calibrated `l2_rk4_static_fisher` column: Seed `143` (`cal_tot = 0.7357`, `raw_tot = 0.6711`, `z_mae = 1.9272 mm`, `cal_cov = 1.000`, `raw_cov = 0.364`, `conv = True`, `chi2/v = 4.651`).
- **Sample-size caveat (`B-8`):** At `n = 20` holdback columns, bootstrap 95% CIs on raw `ΔTotal` (`[-0.0177, +0.0591]`) and raw `Δz` (`[-0.1402, +0.3460] mm`) vs `l2_rk4_fixed_sweep` still span zero even though point estimates favor `l2_rk4_static_fisher` across dev, calibration, and both holdback halves.

---

## 4. Recorded Run (`B-7`, `B-10`)

- **Command (inside clean detached worktree pinned to `b7134f1`):**
  ```bash
  python scripts/run_column_2_4.py --manifest runs/column_2_4/manifest_l2_internal_holdback.json --level L2 --seeds 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 146 147 148 149 --arms nominal_design l2_rk4_fixed_sweep l2_rk4_static_fisher --max-acquisitions 140 --exposure-s 0.01 --numba-threads 4 --workers 10 --timeout-s 1800 --policy-path src/mic_agent/policies/column_l2_rk4.py --expected-policy-sha256 839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e --freeze-record runs/column_2_4/freeze_record_l2_locked_c.json --calibration-c-receipt runs/column_2_4/2026-12-16-l2-calibration-dev/calibration_c_receipt.json --gate-g1-reviewer 'gpt-6.3-astra + claude-fable-5-2 (A-015)' --gate-g1-approved-at 2026-12-16T10:59:00+09:00 --seed-order-rng 20261215 --out runs/column_2_4/2026-12-16-l2-internal-holdback
  ```
- **Gate M1 5-pair (10-run) projection:** `26.34 min` 2-worker parallel (`52.69 min` serial, `<= 60.0 min` cap).
- **Cold `/dev/shm/mic_column_*` clean after exit (`shm_clean_after = True`, `shared_active = False`, `leaked = 0`).**
