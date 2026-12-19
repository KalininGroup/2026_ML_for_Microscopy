# Challenge 2.4 (`L2 calibration_dev`, `33` params) — Single-Shot Calibration Lock (`120–129`) & Amendment 5 Arm Selection

**Date:** `2026-12-16` (JST) · **Branch:** `member2` · **Status:** **Calibration Locked (`c_L2 = 2.9135`), Recorded BEFORE `internal_holdback (130–149)` Opens (`B-1`, `B-2`)**  
**Frozen L2 Code Commit (`Amendment 5` `<L2_FREEZE_SHA>`):** `b7134f1a9790b2d9ce336aba6924cfa52c2ae2bd` (`src/mic_agent/policies/column_l2_rk4.py` commit `0aa9029`)  
**Frozen L2 Policy SHA-256 (`src/mic_agent/policies/column_l2_rk4.py`):** `839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e` (`pinned=True`)  
**Frozen L1 Policy SHA-256 (`src/mic_agent/policies/column_inversion.py`, untouched):** `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f`  
**Manifest SHA-256 (`runs/column_2_4/manifest_l2_calibration_dev.json`):** `dc65be26d9ff25b186a0e7cb620dd698f4cbe16387f7e6b9e8156b3db4255d36`  
**Receipt SHA-256 (`calibration_c_receipt.json`):** `0ad3d968658f5c15e463d5368c01cb0128f95867f1252ae4e4db9bb332aec69a`  
**Archived Files:** `results.json` · `summary.md` · `calibration_c_receipt.json` · `NOTES.md` (byte-identical to canonical `2026-12-16-l2-calibration-dev` outputs)

> **Digital-Twin Disclosure (`B-8`).** All images, transfer maps, and hidden truth come from the pinned upstream EDMORE / `emtwin` `ColumnOracle` simulator at commit `82263a15` (`FakeSentinelColumnOracle` in synthetic tests). No physical Titan 300 or JEOL hardware transfer is claimed or measured, and with `n = 10` columns per arm, paired bootstrap 95% confidence intervals spanning zero remain uncertain.

### Required `g_preflight.py` `must_report` Lines (`bench/COLUMN_2_4_PROTOCOL.md` §5)
1. `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
2. `[P-7] control quarter_exposure_stress is reported only and does not block`

---

## 1. Calibration Lock Summary (`seeds 120–129`, `n = 10` Columns / Arm, `330` Params / Arm)

All three frozen L2 arms completed `10/10` columns each (`30/30` episodes, `140` images = `49.50` weighted full acquisitions per physics episode, `0` failed, `0` exceptions, `0` incomplete budgets, `0` missing params, `0` invalid `s_raw`, `n_inf_r_i = 0`, `shm_clean_after = True`). For each arm, `c_L2` is locked at the nearest-rank 95th percentile of `|err| / (2 × s_raw)`, floored at `1.0`, over `330` parameter estimates.

| Frozen L2 Arm | `c_L2` (`Lockable`) | LOO `c` `[min, max]` | Cal Total | Cal Acc | Cal Int | Cal `±2σ` Cov (`Min`) | Cal Ident (`W/C/N`, §6.1) | Raw Total | Raw `z` MAE (mm) | Raw `±2σ` Cov (`Min`) | Wall (`s`, 10w) | Amendment 5 Role |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `nominal_design` (`0` acq) | `1.0000` (`True`) | `[1.0000, 1.0000]` | `0.4114` | `0.3576` | `0.4920` | `0.958` (`0.909`) | `0.0 / 0.0 / 33.0` | `0.4114` | `1.7739` | `0.958` (`0.909`) | `11.43` | Baseline |
| `l2_rk4_fixed_sweep` (`B-5`) | `3.2301458555331077` (`True`) | `[2.3200, 3.4266]` | `0.8349` | `0.8515` | `0.8101` | `0.952` (`0.758`) | `18.7 / 6.8 / 7.5` | `0.8423` | `0.7855` | `0.712` (`0.424`) | `503.56` | Pre-named fallback |
| **`l2_rk4_static_fisher`** | **`2.9134793674407256` (`True`)** | **`[1.6501, 3.1457]`** | **`0.8470`** | **`0.8668`** | **`0.8173`** | **`0.952` (`0.758`)** | **`18.8 / 6.4 / 7.8`** | **`0.8617`** | **`0.6974`** | `0.764` (`0.455`) | **`494.10`** | **Selected Primary** |

- **Amendment 5 Pre-Registered Arm Decision (Evaluated Pre-Holdback):** Under Amendment 5 (`bench/COLUMN_2_4_PROTOCOL.md`), `l2_rk4_static_fisher` remains the primary L2 deployment arm because (1) it produced a valid finite lockable `c_L2 = 2.9134793674407256` (`n_inf_r_i = 0`, `lockable = True`), and (2) its calibration `mean_calibrated_total = 0.8470072159414899` exceeds `l2_rk4_fixed_sweep` (`0.8349269308812376`). Exact `c_L2` values from `calibration_c_receipt.json` are carried unchanged into single-shot `L2 internal_holdback (130–149)` (`B-1`, `B-2`, `B-3`).
- **Paired raw comparison (`l2_rk4_static_fisher` vs `l2_rk4_fixed_sweep`, `10/10` pairs, `0` dropped):** `6/10` axial wins, `mean Δz = +0.0881 mm` (`+11.2%`, `95% CI [-0.2305, +0.4258] mm` spanning zero per `B-8`), `ΔTotal = +0.0195` (`95% CI [-0.0356, +0.0786]`), `ΔInt = +0.0256`, `ΔCov = +0.052`, Gate H3 (`120–124`) `False` (`['mean_total_gain<0.02', 'mean_interval_gain<0', 'sensitivity_not_increased']`).
- **Diagnostics (`R-5`):** Neither physics arm suffered an L1-Seed-29-like calibration tail spike (`LOO [1.6501, 3.1457]` on `static_fisher`; `LOO [2.3200, 3.4266]` on `fixed_sweep`; worst calibrated column coverage `0.758` on both). `converged = True` on `6/10` (`static_fisher`) and `4/10` (`fixed_sweep`); `tail_safety` accepted lower-misfit fallbacks on `6/10` episodes in each arm with `severe_floor_applied = False` across all `20` physics episodes.

---

## 2. Recorded Run (`B-7`, `B-10`)

- **Command (inside clean detached worktree pinned to `b7134f1`):**
  ```bash
  python scripts/run_column_2_4.py --manifest runs/column_2_4/manifest_l2_calibration_dev.json --level L2 --seeds 120 121 122 123 124 125 126 127 128 129 --arms nominal_design l2_rk4_fixed_sweep l2_rk4_static_fisher --max-acquisitions 140 --exposure-s 0.01 --numba-threads 4 --workers 10 --timeout-s 1800 --policy-path src/mic_agent/policies/column_l2_rk4.py --expected-policy-sha256 839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e --freeze-record runs/column_2_4/freeze_record_l2.json --gate-g1-reviewer 'gpt-6.3-astra + claude-fable-5-2 (A-015)' --gate-g1-approved-at 2026-12-16T10:59:00+09:00 --seed-order-rng 20261215 --out runs/column_2_4/2026-12-16-l2-calibration-dev
  ```
- **Gate M1 5-pair (10-run) projection:** `28.03 min` 2-worker parallel (`56.06 min` serial, `<= 60.0 min` cap).
- **Cold `/dev/shm/mic_column_*` clean after exit (`shm_clean_after = True`, `shared_active = False`, `leaked = 0`).**
