# Challenge 2.4 (`L3 calibration_dev`, `52` params) — Single-Shot Calibration (`220–229`) & Amendment 7 Fallback Trigger

**Date:** `2026-12-17` (JST) · **Branch:** `feat/challenge-2-4-l3` · **Status:** **MANDATORY STOP BEFORE `internal_holdback (230–249)` — Amendment 7 Deterministic Fallback Triggered (`l3_rk4_fixed_sweep` `0.8052` > `l3_rk4_static_fisher` `0.7784`)**  
**Frozen L3 Code Commit (`Amendment 7`):** `9453eb0e3f716afcd4e890dc95b48675850f2122` (`src/mic_agent/policies/column_l3.py` unchanged from M1.5)  
**Frozen L3 Policy SHA-256 (`src/mic_agent/policies/column_l3.py`):** `af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653` (`pinned=True`)  
**Frozen L1 Policy SHA-256 (`src/mic_agent/policies/column_inversion.py`, untouched):** `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f`  
**Frozen L2 Policy SHA-256 (`src/mic_agent/policies/column_l2_rk4.py`, untouched):** `839a86656783e200607064aa43c217f25fbe53d75add71c9e4352ee5cb31cb7e`  
**Manifest SHA-256 (`manifest_l3_calibration_dev.json`):** `b70d65b50ee18920a9001e171f77115a27af397757996f84be84a66ade806411`  
**Receipt SHA-256 (`calibration_c_receipt.json`):** `36e569b74ac55fef0d398d24fc6a6040289637fe65d4b89fddb3e32557737f92`  
**Protected Ledger SHA-256 (`protected_split_ledger_summary.json`):** `f4e1643b282993ef698ad43f8f04686006e5a4309ec242fd80cc733c0f12e11f` (`240` total entries, `30` L3 `calibration_dev` entries, `0` L3 `internal_holdback` entries)  
**Archived Files:** `results.json` · `summary.md` · `calibration_c_receipt.json` · `protected_split_ledger_summary.json` · `NOTES.md`

> **Digital-Twin Disclosure (`B-8`).** Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / `emtwin` `ColumnOracle` simulator at commit `82263a15a1d7be477c970e7fa24680b154ec2aea` (`FakeSentinelColumnOracle` in synthetic checks). No physical Titan 300 or JEOL hardware transfer is claimed or measured, and with `n = 10` columns per arm, paired bootstrap 95% confidence intervals spanning zero remain uncertain.

### Required `g_preflight.py` `must_report` Lines (`bench/COLUMN_2_4_PROTOCOL.md` §5)
1. `[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference`
2. `[P-7] control quarter_exposure_stress is reported only and does not block`

---

## 1. Calibration Run Summary (`seeds 220–229`, `n = 10` Columns / Arm, `520` Params / Arm)

All three frozen L3 arms completed `10/10` columns each (`30/30` episodes, `150` binning-8 images = `53.0330` weighted full acquisitions = `1.77%` of `3,000` per physics episode, `run_integrity_clean = True`, `failed = 0`, `exceptions = 0`, `incomplete_budget = 0`, `missing_params = 0`, `rejected_calls_count = 0`, `invalid_s_raw_count = 0`, `stopped_for_time = 0`, `skipped_stages = 0`, `n_inf_r_i = 0`, `shm_clean_after = True`). For each arm, `c_L3` is computed as the nearest-rank 95th percentile of `|err| / (2 × s_raw)`, floored at `1.0`, over `520` parameter estimates.

| Frozen L3 Arm | `c_L3` (`Lockable`) | LOO `c` `[min, max]` | Cal Total | Cal Acc | Cal Int | Cal `±2σ` Cov (`Min`) | Cal Ident (`W/C/N`) | Raw Total (`Median`) | Raw `z` MAE (mm) | Hyst MAE | Upst norm MAE | Raw `±2σ` Cov (`Min`) | `χ²/valid` | Mean Wall (`s`) | Amendment 7 Role |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nominal_design` (`0` acq) | `1.1025` (`True`) | `[1.0512, 1.1177]` | `0.3833` | `0.3269` | `0.4679` | `0.950` (`0.885`) | `0.0 / 0.0 / 52.0` | `0.3884` (`0.3855`) | `1.5016` | `0.00275` | `0.7522` | `0.921` (`0.846`) | NA | `9.99` | Baseline |
| **`l3_rk4_fixed_sweep`** (`B-5`) | **`1.0067391996880706`** (`True`) | **`[1.0000, 1.0652]`** | **`0.8052`** | **`0.8019`** | **`0.8101`** | **`0.950` (`0.865`)** | **`22.3 / 18.4 / 11.3`** | **`0.8054` (`0.8149`)** | **`0.8055`** | `0.00065` | **`0.3253`** | **`0.948` (`0.865`)** | **`2.401`** | **`688.06`** | **Triggered Fallback** |
| `l3_rk4_static_fisher` | `1.5885718170529144` (`True`) | `[1.4367, 1.6372]` | `0.7784` | `0.7870` | `0.7655` | `0.950` (`0.750`) | `19.6 / 15.5 / 16.9` | `0.7852` (`0.8132`) | `1.0770` | **`0.00055`** | `0.4741` | `0.838` (`0.500`) | `2.763` | `736.66` | Primary (Outscored on `220–229`) |

---

## 2. Amendment 7 Pre-Registered Fallback Decision & Diagnostics (`R-5`, `B-2`, `B-3`)

- **Amendment 7 Trigger Condition Met:** Amendment 7 (§7 of `bench/COLUMN_2_4_PROTOCOL.md`) specifies that `l3_rk4_fixed_sweep` is selected as the sole deterministic fallback if on `L3 calibration_dev (220–229)` `l3_rk4_static_fisher` scores strictly lower than `l3_rk4_fixed_sweep` on `mean_calibrated_total`.
  - `l3_rk4_static_fisher` `mean_calibrated_total`: **`0.7783858948370546`**
  - `l3_rk4_fixed_sweep` `mean_calibrated_total`: **`0.8052070637413378`** (`+0.0268211689` higher; `c_L3 = 1.0067391996880706`, LOO `[1.0000, 1.0652]`, `10/10` converged, min raw total `0.7491`, worst calibrated coverage `0.8654`, `10/10` `low_count_frames = 0`).
- **Mandatory Stop Gate (`S-037`):** Per Directive `S-037`, execution **stopped immediately after archiving `2026-12-17-column-2-4-l3-calibration` BEFORE updating `column_calibration_locked.json` or opening ANY `L3 internal_holdback (230–249)` seed**, to report the triggered Amendment 7 fallback to the Wheel Controller (`solve.py` / `column_l3:solve` currently points to `l3_rk4_static_fisher` inside frozen `column_l3.py`).
- **Paired raw comparison (`l3_rk4_static_fisher` vs `l3_rk4_fixed_sweep`, `10/10` pairs, `0` dropped):** `3/10` axial wins (`220`, `221`, `224`), `mean Δz = -0.2715 mm` (`-33.7%`, `95% CI [-0.6596, +0.0478] mm`), `ΔTotal = -0.0201` (`95% CI [-0.0687, +0.0181]`), `ΔInt = -0.0279`, `ΔCov = -0.110`, Gate H3 (`220–224`) `False` (`['rel_axial_mae_reduction_pct<15', 'axial_wins<4', 'sensitivity_not_increased']`). Notice strong split-half contrast: on `220–224`, `static_fisher` led (`0.8260` vs `0.7988`), whereas on `225–229` it fell behind (`0.7445` vs `0.8120`) due to `3` failure modes below.
- **Root-Cause Failure Modes Observed on `l3_rk4_static_fisher` (`R-5`):**
  1. **Seed `225` (`total = 0.6635`, `z MAE = 1.9839 mm`, raw cov `0.500` vs `fixed_sweep` `0.8537`, `0.4383 mm`, cov `0.981`):** `l3_rk4_static_fisher` converged (`chi2_per_valid = 3.00`, `tail_safety = False`) into an ~`3.0–3.2 mm` collective axial `1_z` shift (`projector_lens_2.z_mm` `3.127 mm` / `6.5σ`, `projector_lens_1.z_mm` `3.208 mm` / `6.4σ`, `intermediate_lens.z_mm` `3.012 mm` / `5.8σ`), while `fixed_sweep` found the clean basin (`chi2_per_valid = 2.34`).
  2. **Seed `226` (`total = 0.7140`, `z MAE = 1.7603 mm`, raw cov `0.673` vs `fixed_sweep` `0.8187`, `0.6293 mm`, cov `0.962`):** Caustic Fisher collapse on `objective_lens.z_mm` (`lambda_min = 1.949`, `abs_err = 0.2736 mm`, `s_raw = 0.0146 mm` -> `18.8σ` miss) alongside `1.89 mm` on `c3_lens.z_mm`, driving global `c_L3` for `static_fisher` up to `1.5886` (LOO drops to `1.4367`/`1.4846` without `225`/`226`).
  3. **Seed `229` (`total = 0.7157`, `z MAE = 1.4402 mm`, raw cov `0.577` vs `fixed_sweep` `0.7491`, `1.4245 mm`, cov `0.865`):** `chi2_per_valid = 3.61` with underestimated uncertainties (`projector_lens_2.z_mm` `4.2σ`, `projector_lens_1.z_mm` `3.5σ`, `c1_lens.gain` `3.5σ`).
  4. Across `9/10` columns (`220–223, 225–229`), `l3_rk4_static_fisher` triggered `n_low_count_frames = 1` vs `0/10` on `l3_rk4_fixed_sweep`, whereas `l3_rk4_fixed_sweep`'s balanced fixed sweep (`tier_counts: 16/14/30/38/28/24`, `low_count_frames = 0`) avoided all three traps (`min raw total = 0.7491`, `c_L3 = 1.0067`).

---

## 3. Recorded Run (`B-7`, `B-10`)

- **Command (EXACT Amendment 7 pinned configuration):**
  ```bash
  python scripts/run_column_2_4.py --manifest runs/column_2_4/manifest_l3_calibration_dev.json --level L3 --seeds 220 221 222 223 224 225 226 227 228 229 --arms nominal_design l3_rk4_fixed_sweep l3_rk4_static_fisher --max-acquisitions 150 --exposure-s 0.01 --numba-threads 6 --workers 4 --timeout-s 2400 --policy-path src/mic_agent/policies/column_l3.py --expected-policy-sha256 af7704c5731d58b8a7a082423d4ea65483cd1ea3f9adceab9bfb4b41c5885653 --freeze-record runs/column_2_4/freeze_record_l3_af7704c5.json --gate-g1-reviewer member2 --gate-g1-approved-at 2026-12-17T03:35:00+09:00 --seed-order-rng 20261215 --out runs/column_2_4/2026-12-17-l3-calibration
  ```
- **Gate M1 5-pair (10-run) projection:** serial `79.71 min`, 2-worker parallel `39.85 min` (`<= 60.0 min` cap, `passes_2worker_cap = True`).
- **Cold `/dev/shm/mic_column_*` clean after exit (`shm_clean_after = True`, `shared_active = False`, `leaked = 0`).**
