# Lab Log — Role C (Physics-Informed Axis-Marginalized Inference)

Append-only engineering & validation log for branch `c/inference` (`src/ch_team/inference.py`, `src/ch_team/harness.py`, `scripts/benchmark_c.py`).
Every claim below is backed by a runnable command, fixed seed, or file path.

---

## 2026-12-15 — Entry 1: Baseline Diagnosis, Generator Findings, Parallel Setup & V1 Axis-Marginalized Matcher

### 1. Workflow & Parallel Role C Setup
- **Two-track split (no file collisions):**
  - `c/inference` (this branch): synthetic validation harness, physics-informed axis-marginalized matcher, Day 2 integration backbone for teammates A (`nuisance.py`), B (`features.py`), and D (`realdata.py`).
  - `c/ml-posterior` (isolated `git worktree` at `../cascade-hunters-ml` with its own `.venv`): amortized neural posterior estimator + 5-axis auxiliary head.
  - Both tracks emit `interfaces.py::Prediction` with a normalized 86-way `posterior` dict so they can be compared head-to-head on `seed=20261215` and optionally ensembled.

### 2. Baseline Diagnosis & Generator Inspection
- **Baseline on `dev`** (`./.venv/bin/python scripts/make_submission.py --split dev --baseline`):
  - `overall = 0.833` (`95% bootstrap CI: 0.729 - 0.933`)
  - `easy = 0.95` (`exact 0.90`), `medium = 0.75` (`exact 0.55`), `hard = 0.85` (`exact 0.70`)
  - By profile (near-hit): `noisy-tip` `1.00 / 1.00 / 1.00`, `warm-broad` `1.00 / 1.00 / 1.00`, `miscalibrated` `0.83 / 0.33 / 0.80`, `mixed` `1.00 / 0.75 / 0.60`.
  - Confirms empirically that **100% of baseline misses come from axis miscalibration** (as `_pseudo_set.py` states), while random noise and broadening are already handled by column normalization + `1.5 meV` smoothing.
- **Key data & generator findings (`cascade_hunters/_pseudoexp.py`, `_pseudo_set.py`, `dev`, `test`):**
  - **Variable image width:** `didv.shape` on `dev` spans `(188, 68)` to `(188, 82)` (and `(188, 70)` to `(188, 81)` across the first 30 `test` items) because `make_pseudo(..., clip_gate=True)` drops columns whose `nu_true` lies outside `[-4, 4]`. Our matcher masks out-of-bounds columns cleanly rather than relying on `gate[0]`/`gate[-1]` endpoints (which do not transfer to Task 3 real data).
  - **Exact cancellation of column artifacts:** In `_pseudoexp.py`, `col_jitter` and `p_glitch` are multiplicative per-column scalars; per-column unit-mean normalization cancels them analytically.
  - **Generator defaults vs. dataset:** Synthetic splits must pass `max_nu_gap=0.151` to `make_pseudo` (default `0.051` raises `ValueError` on theory cascades with missing non-converged $\nu$ points) and `jitter=(0.7, 1.3)` to `params_for` (default `(1.0, 1.0)`) to match `dev`/`test`.
  - **Grid geometry:** `theory/ipt` contains `86` cascades inside a `6 × 7 × 3 = 126` parameter grid (`theta` in `1.00..1.10`, `eps` in `4..10`, `w0w1` in `{0.7, 0.8, 0.9}`).

### 3. Design Decisions & Rationale (`src/ch_team/inference.py`, `src/ch_team/harness.py`)
- **Canonical inverse-warped template matching (`CascadeMatcher`):**
  - Precomputes clean theory templates for all 86 cascades on a fixed canonical `(E_grid, nu_grid)` (`-58..58 mV` × `-3.7..3.7`, `117 × 75`), preprocessed with `clip >= 0`, per-column unit-mean normalization, and `1.5 meV` Gaussian smoothing along energy.
  - Instead of trusting a hard point-estimated axis correction (which `docs/prior_art.md` §2 `[RIXS-TMNRE]` warns acts as a "pressure-release valve" for model deficiencies), each candidate distortion `alpha = (v_cnp, dv_per_nu, c_nl, de0, gamma_tip)` resamples the preprocessed observed map onto the canonical `(E, nu)` grid via vectorized bilinear interpolation with out-of-bounds column masking (`_eval_alpha`), computing all 86 masked Pearson correlations in one `float32` matvec.
  - **Coarse-to-fine search + marginalization:** Stage 1 scans a deterministic `9×9` `(v_cnp, dv_per_nu)` grid plus 64 5D Sobol points; Stage 2 runs bounded Powell refinement (`maxfev=160`) from the top 3 distinct coarse modes; Stage 3 marginalizes across 27 deterministic local perturbations around the distinct top modes via `logsumexp` to yield an 86-way posterior `Prediction.posterior`.
- **Tolerance-aware decoding (`tolerance_point_estimate`):**
  - Evaluates all `126` grid combinations `(theta, eps, w0w1)` (including missing grid points) and selects the candidate maximizing posterior probability inside the scored near-hit box (`|dtheta| <= 0.02 deg`, `|deps| <= 1`, same `w0w1`).
- **Why not tune on `dev`:** `dev` has only 60 items (5 per `(level, profile)` cell). Built `harness.make_synth_split` (`max_nu_gap=0.151`, `jitter=(0.7, 1.3)`) for separate calibration (`seed=1001`) and held-out validation (`seed=20261215`), leaving `dev` strictly as an untouched smoke test.

### 4. Calibration (`seed=1001`, 300 synthetic items = 25 per cell)
- **Command:** `./.venv/bin/python scripts/benchmark_c.py --calibrate`
- **Baseline on cal split:** `0.842` weighted near-hit (`easy 0.99`, `medium 0.89`, `hard 0.76`; `miscalibrated hard = 0.52`, `mixed hard = 0.52`; `3.6 ms/item`).
- **Initial `beta` sweep** (`226.3 ms/item`):
  - `beta = 40 / 60 / 100 / 150 / 220 / 320` all gave `1.0000` weighted near-hit (`1.00 / 1.00 / 1.00`), while `exact(e/m/h)` rose `0.14/0.21/0.29` (`beta=40, 60`) → `0.16/0.22/0.29` (`100`) → `0.29/0.26/0.34` (`150`) → `0.60/0.60/0.61` (`220`) → `0.83/0.86/0.82` (`320`).
  - *Why low `beta` hurt `exact`:* correlation gaps between adjacent cascades are small (`~0.005–0.015`), so overly flat posteriors let `tolerance_point_estimate` pull estimates toward interior `eps` nodes (`5..9`) that have more box neighbors.
- **Refined `beta` sweep** (`195.5 ms/item` to collect marginal terms):
  - `beta=250`: `overall=1.0000`, `exact=0.72/0.67/0.70`, `mean_err=(0.0036 deg, 0.183 eps)`, `cov2s wtd=1.000`, `mean_sigma=(0.0046 deg, 0.193 eps)`
  - `beta=350`: `overall=1.0000`, `exact=0.84/0.87/0.83`, `mean_err=(0.0029 deg, 0.013 eps)`, `cov2s wtd=1.000`, `mean_sigma=(0.0035 deg, 0.018 eps)`
  - `beta=500`: `overall=1.0000`, `exact=0.86/0.90/0.87`, `mean_err=(0.0025 deg, 0.003 eps)`, `cov2s wtd=1.000`, `mean_sigma=(0.0029 deg, 0.005 eps)`
  - `beta=700`: `overall=1.0000`, `exact=0.94/0.93/0.91`, `mean_err=(0.0015 deg, 0.000 eps)`, `cov2s wtd=1.000`, `mean_sigma=(0.0018 deg, 0.000 eps)`
  - `beta=1000`: `overall=1.0000`, `exact=0.97/0.96/0.97`, `mean_err=(0.0007 deg, 0.000 eps)`, `cov2s wtd=1.000`, `mean_sigma=(0.0008 deg, 0.000 eps)`
- **Chosen constants in `src/ch_team/inference.py`:** `DEFAULT_BETA = 500.0`, `SIGMA_THETA_FLOOR = 0.003`, `SIGMA_EPS_FLOOR = 0.10`, `SIGMA_W0W1_FLOOR = 0.01` — keeps fuller posterior spread on ambiguous neighbors plus small non-zero safety floors without inflating intervals.

### 5. Held-Out Synthetic Benchmark (`seed=20261215`, 600 items = 50 per cell)
- **Command:** `./.venv/bin/python scripts/benchmark_c.py --n-per-cell 50`
- **Baseline:**
  - `overall = 0.851` (`easy 0.99`, `medium 0.88`, `hard 0.79`; `3.4 ms/item`)
  - `miscalibrated`: easy `0.96`, medium `0.72`, hard `0.60`
  - `mixed`: easy `1.00`, medium `0.82`, hard `0.54`
  - `noisy-tip`: easy `1.00`, medium `0.98`, hard `1.00`; `warm-broad`: easy `1.00`, medium `1.00`, hard `1.00`
- **`ch_team.inference.predict`:**
  - `overall = 1.000` (`easy 1.00`, `medium 1.00`, `hard 1.00`; `196.9 ms/item`)
  - `exact`: easy `0.87`, medium `0.88`, hard `0.86`
  - `|dtheta|`: easy `0.003`, medium `0.002`, hard `0.003` deg; `|deps|`: easy `0.00`, medium `0.00`, hard `0.01`
  - `cover2s`: `1.00` across all 3 levels (`mean reported sigmas: theta_sigma=0.0053 deg, eps_sigma=0.102`)
  - Per-profile near-hit: `1.00` on every `(level, profile)` cell (`miscalibrated`, `mixed`, `noisy-tip`, `warm-broad`)
  - Hard (`miscalibrated` + `mixed`) axis recovery MAE: `v_cnp=0.078 V`, `dv=0.023 V/nu`, `c_nl=0.0123 V/nu^2`, `de0=0.109 meV`, `gamma=0.035 meV/nu`.

### 6. Untouched `dev` Smoke Test & Contract Tests
- **Tests:** `./.venv/bin/python -m pytest -q` → `8 passed in 2.29s` (`tests/test_interfaces.py` + `tests/test_inference.py`).
- **Dev smoke test:** `./.venv/bin/python scripts/make_submission.py --split dev`
  - `overall = 1.000` (`easy 1.00`, `medium 1.00`, `hard 1.00`; `exact = 0.85 / 1.00 / 0.80`; `|dtheta| = 0.003 / 0.000 / 0.004`; `|deps| = 0.00 / 0.00 / 0.00`; `cover2s = 1.00`)
  - `dev 95% interval: 1.000 - 1.000  (point 1.000)`

### 7. File Inventory (Branch `c/inference`)
- `src/ch_team/harness.py` — added `make_synth_split` and `run_items`.
- `src/ch_team/inference.py` — implemented `CascadeMatcher`, `tolerance_point_estimate`, `infer`, and `predict`.
- `scripts/benchmark_c.py` — synthetic calibration sweep (`--calibrate`) and held-out benchmark vs. `Baseline`.
- `tests/test_inference.py` — unit tests for bimodal tolerance decoding, `predict` contract / hard miscalibrated item, and `write_submission`.
- `docs/log_c_physics.md` — this append-only lab log.

### 8. Caveats, Failure Modes & Next Integration Hooks
- **Task 2 vs. Task 3 (Model Misspecification):** The `1.000` score is against synthetic pseudo-experiments generated from the IPT forward model (`_pseudoexp.py`). On real STM spectra (Task 3), IPT's known bias (narrower pinned windows, earlier resets vs. CT-QMC) is **not** modeled here yet—applying `SIGMA_EPS_FLOOR = 0.10` directly to real STM data would yield "precise and biased" error bars (`docs/prior_art.md` §8).
- **Pending Day 2 integrations:**
  1. Wire D's `realdata.qmc_bias()` into `infer(..., bias_mask=...)` (weighting templates `T` consistently with `W_valid`) and add a solver-bias uncertainty term to `eps_sigma` for real experimental fits.
  2. Compare/seed `infer(..., axes=A.fit_axes(pe))` with Teammate A, and compare/ensemble posteriors with the amortized ML model on `c/ml-posterior`.
  3. On real datasets with non-Wong2020 bias/gate coverage (e.g., partial filling windows `< 40%` of `[-3.7, 3.7]`), `n_valid < max(20, 0.4 * n_nu)` in `_eval_alpha` may reject partial-range scans—check when D runs on `experiment/*`.

---

## 2026-12-15 — Entry 2: `MODE_SLACK`, 240-Item Test Cross-Check, Clip-Shortcut Ablation & Real STM Fits

### 1. Changes Implemented (`src/ch_team/inference.py`, `scripts/compare_c_experiments.py`, `tests/test_inference.py`)
- **Merged `origin/main` (`305605a..9d51641`)** cleanly (picks up `scripts/decisions_gate.py`, `tests/test_decisions.py`, `src/ch_team/simulate.py`).
- **Ported `MODE_SLACK = 0.01` into `tolerance_point_estimate`:** keeps predictions centered on the posterior mode unless another tolerance box beats the mode's box by `> 0.01`, eliminating corner-chasing on confident posteriors while preserving bimodal bridging.
- **Added real-experiment support in `CascadeMatcher`:** when `panel_meta.gate_to_filling` is present (Task 3 datasets only — `dev`/`test` Task 2 behavior is unchanged), scales axis center/bounds/deltas by `V_per_nu / 9.5`, adjusts `target_overlap` for partial-gate scans (`wong2020/fig1c_high_res`), and uses a masked correlation fallback when `bias` is narrower than `±58 mV` (`oh2021/fig1c` at `±40 mV`).

### 2. Untouched `dev` Smoke Test After `MODE_SLACK`
- **Command:** `./.venv/bin/python -m pytest -q && ./.venv/bin/python scripts/make_submission.py --split dev`
- **Tests:** `15 passed in 3.84s` (`tests/test_decisions.py`, `tests/test_interfaces.py`, `tests/test_inference.py`).
- **Dev scoreboard:** `overall = 1.000` (`95% bootstrap CI: 1.000 - 1.000`), **`exact = 1.00 / 1.00 / 1.00`** (`60/60` exact hits, `|dtheta| = 0.000`, `|deps| = 0.00`, `cover2s = 1.00` across `easy`/`medium`/`hard` and all 4 profiles).

### 3. Hidden Test Set Cross-Check vs. ML Pilot (`c/ml-posterior`)
- **Command:** `./.venv/bin/python scripts/compare_c_experiments.py test`
- **Runtime & output:** `240` `pseudo/test` items in `12.8s` (6 workers) → `submissions/c_physics_v1.csv` (`78` distinct grid points predicted).
- **Agreement vs. `../cascade-hunters-ml/submissions/c_ml_pilot.csv`:**
  - **Near agreement (`|dtheta| <= 0.02`, `|deps| <= 1`, exact `w0w1`):** `236 / 240 (0.983)`
  - **Exact agreement:** `233 / 240 (0.971)`
  - **3 near-differences:** `pe_0148` (`1.04` vs `1.06`, both `eps=10, w0w1=0.7`), `pe_1811` (`1.04` vs `1.06`, both `eps=6, w0w1=0.7`), `pe_4407` (`(1.00, 10, 0.9)` vs `(1.02, 9, 0.9)`).
  - **4 full disagreements:** `pe_2523`, `pe_3766`, `pe_4008` (`physics=(1.00, 10, 0.7)` vs `ml=(1.10, 10, 0.8)`) and `pe_3664` (`physics=(1.00, 9, 0.8)` vs `ml=(1.08, 10, 0.9)`). Even on `pe_3664` (`gate = [-38.0, 38.0]`, near-zero fitted distortion `v_cnp ≈ 0, dv = 9.51`), the physics matcher assigns `0.841` to `th1.00_xi10_eps9` and `0.149` to `th1.08_w0.9_xi10_eps10`, indicating a physical near-degeneracy in the 86-cascade grid rather than an axis failure.

### 4. Clip-Shortcut Ablation (`n = 360` held-out synthetic maps, `seed=20261215`)
- **Command:** `./.venv/bin/python scripts/compare_c_experiments.py ablation`
- **Results** (`crop` drops edge gate columns at eval time without re-tuning):
  - `none`: near `1.000 / 1.000 / 0.992`, score `0.996`, exact `0.989` | hard by profile (`noisy-tip / warm-broad / miscalibrated / mixed`): `1.00 / 1.00 / 1.00 / 0.97`
  - `2+2`: near `1.000 / 1.000 / 0.992`, score `0.996`, exact `0.989` | hard: `1.00 / 1.00 / 1.00 / 0.97`
  - `4+4`: near `1.000 / 1.000 / 0.992`, score `0.996`, exact `0.986` | hard: `1.00 / 1.00 / 1.00 / 0.97`
  - `left 8`: near `1.000 / 1.000 / 0.992`, score `0.996`, exact `0.989` | hard: `1.00 / 1.00 / 1.00 / 0.97`
  - `right 8`: near `1.000 / 1.000 / 0.992`, score `0.996`, exact `0.986` | hard: `1.00 / 1.00 / 1.00 / 0.97`
- **Conclusion:** Zero score drop (`0.996` across all 5 crops), confirming the physics matcher does **not** rely on the `clip_gate` endpoint shortcut.

### 5. Blind Real STM Fits (Task 3 Diagnostic)
- **Command:** `./.venv/bin/python scripts/compare_c_experiments.py real`
- **Observed results (`twist_angle_deg` checked only after fitting):**
  - `wong2020/fig1c_low_res` (`188×101`, authors `1.06°`): `theta = 1.08 ± 0.0103°` (`|dtheta| = 0.020°`, inside `2σ`), `eps = 4 ± 0.100`, `w0w1 = 0.9`, `max_p = 0.973`, `AxisFit: v_cnp=+1.473V (nom 0.7), dv=10.902V/nu (nom 9.48), de0=-1.350meV`.
  - `wong2020/fig1c_high_res` (`151×285`, hole-side only, authors `1.06°`): `theta = 1.02 ± 0.0030°` (`|dtheta| = 0.040°`, OUTSIDE `2σ`), `eps = 6 ± 0.101`, `w0w1 = 0.8`, `AxisFit: v_cnp=+1.339V, dv=10.862V/nu, gamma=+1.458meV/nu`.
  - `oh2021/fig1c` (`160×551`, `±40 mV` bias, same device as Wong 2020, authors `1.13°`): `theta = 1.02 ± 0.0295°` (`|dtheta| = 0.110°`, OUTSIDE `2σ`), `eps = 9 ± 1.005`, `w0w1 = 0.7`, `max_p = 0.571` (`entropy = 0.86 nats`), `AxisFit: v_cnp=+5.472V (nom 3.5), dv=12.725V/nu (nom 12.12), gamma=-1.902meV/nu`.
  - `choi2021natphys/fig4a` (`201×601`, authors `1.06°`): `theta = 1.02 ± 0.0280°` (`|dtheta| = 0.040°`, inside `2σ`), `eps = 9 ± 1.005`, `w0w1 = 0.7`, `max_p = 0.404` (`entropy = 1.44 nats`), `AxisFit: v_cnp=+0.386V (nom 0.27), dv=1.262V/nu (nom 1.287), gamma=-1.912meV/nu`.
  - `zhang2026/fig1b` (`91×121`, authors `1.06°`): `theta = 1.00 ± 0.0030°` (`|dtheta| = 0.060°`, OUTSIDE `2σ`), `eps = 4 ± 0.100`, `w0w1 = 0.7`, `AxisFit: v_cnp=+0.985V (nom 0.834), dv=2.178V/nu (nom 2.225)`.
- **Scientific takeaway for D (Task 3):** Allowing wide `±15%` `dv` freedom on real data lets IPT's known bias (narrower pinned windows, earlier resets) push `dv` upward as a "pressure-release valve" (`wong2020/fig1c_low_res` stretched `dv` from `9.48` to `10.902 V/ν`, hitting the `+15%` bound), while `wong2020` (`eps=4`) and `oh2021` (`eps=9`) land inconsistently without `qmc_bias()` weighting and tightened/known axis priors.

---

## 2026-12-15 — Entry 3: Physics-Derived 3-Level `warm-broad` Bank, Fresh-Seed Paired Validation vs. ML & Pinned Real STM

### 1. Audit Fix & Architecture (`src/ch_team/inference.py`)
- **What the ML cross-check audit caught on v1 (`319399f`):** `CascadeMatcher` only rendered clean (`nuisance_off`) templates. Under combined `hard` `warm-broad` (`T_exp=5 K, V_mod=2.5 mV, sigma_E=2.0 meV, sigma_nu=0.05, r_cf=0.3`), `th1.10_xi10_eps10` and `th1.08_w0.9_xi10_eps10` shifted toward `th1.00_w0.7_xi10_eps10` / `th1.00_xi10_eps9` (`97/120` and `111/120` in the `seed=3001` check), causing all 4 full disagreements on `pseudo/test`.
- **Fix (physics-derived, zero per-cascade tuning):** Replaced the single `86`-template bank with a `3 × 86 = 258` template bank built directly from `_pseudo_set.FAMILIES`: `clean` (`0.50` prior), `medium warm-broad` (`0.25` prior), and `hard warm-broad` (`0.25` prior). Stages 1–2 profile over `(alpha, warm_broad_level, cascade)`; Stage 3 computes a tempered profile-likelihood posterior smoothed across local `alpha` perturbations and marginalized over the 3 `warm-broad` banks.
- **Task 3 pinned-axis controls:** Added optional `dv_rel_tol` and `vcnp_tol` to `infer(...)` (default `None` for Task 2) so real-data analysis can compare free `±15%` axes against known experimental calibrations (`±1%` `dv`, `±0.5 V` `V_cnp`).

### 2. Hard Calibration Sweep (`seed=1003`, 240 hard items across all 4 profiles)
- **Command:** `./.venv/bin/python scripts/benchmark_c.py --calibrate`
- **Baseline on cal split:** `0.721` hard near-hit (`miscalibrated 0.50`, `mixed 0.40`, `noisy-tip 1.00`, `warm-broad 0.98`).
- **Physics v2 sweep (`81.0s`, `337.7 ms/item`):** `n_miss = 0` (`1.000` hard near-hit) at every `beta` tested:
  - `beta=120`: `exact=0.946`, `NLL=0.1318`, `cov2s=1.000` (`mean_sigma=(0.0072 deg, 0.195 eps)`)
  - `beta=180`: `exact=0.979`, `NLL=0.0757`, `cov2s=1.000` (`mean_sigma=(0.0053 deg, 0.132 eps)`)
  - `beta=250`: `exact=0.979`, `NLL=0.0490`, `cov2s=1.000` (`mean_sigma=(0.0046 deg, 0.120 eps)`)
  - `beta=320`: `exact=0.992`, `NLL=0.0356`, `cov2s=1.000` (`mean_sigma=(0.0040 deg, 0.106 eps)`)
  - `beta=400`: `exact=0.996`, `NLL=0.0267`, `cov2s=1.000` (`mean_sigma=(0.0037 deg, 0.101 eps)`)
- **Chosen constants (judgment call, not NLL-calibrated):** `DEFAULT_BETA = 250.0`, `SIGMA_THETA_FLOOR = 0.005`, `SIGMA_EPS_FLOOR = 0.15`. Because `seed=1003` had 0 misses across `beta = 120..400`, NLL dropped monotonically with `beta` and offered no interior optimum; `250.0` is a conservative judgment call to limit overconfidence while preserving `0.979` exact accuracy.

### 3. Fresh-Seed Targeted Check (`seed=3002`, 480 hard maps, disjoint from the `seed=3001` check)
- **Command:** `./.venv/bin/python scripts/validate_c_v2.py check480` (`47.6s` on 6 workers)
- `th1.10_xi10_eps10`: **`120/120`** near (`30/30` on all 4 profiles)
- `th1.08_w0.9_xi10_eps10`: **`120/120`** near (`30/30` on all 4 profiles)
- `th1.00_w0.7_xi10_eps10`: **`120/120`** near
- `th1.00_xi10_eps9`: **`120/120`** near

### 4. Fresh-Seed Paired 1,200-Map Benchmark Across All 86 Cascades (`seed=7777`)
- **Command:** `./.venv/bin/python scripts/validate_c_v2.py paired1200` (identical `400 easy / 400 medium / 400 hard` items passed to Baseline, Physics v2, and ML pilot `c/ml-posterior@f11c80e`):
  - **Baseline (`3.7 ms/item`):** `overall = 0.816` (`easy 0.98`, `medium 0.92`, `hard 0.69`; `exact 0.85 / 0.73 / 0.57`).
  - **Physics v2 (`96.5 ms/item` wall on 6 workers):** **`overall = 1.000`** (`0/1200` misses; `easy 1.000`, `medium 1.000`, `hard 1.000`; `exact = 1.00 / 1.00 / 0.99`; `|dtheta| = 0.000`, `|deps| = 0.00 / 0.00 / 0.01`; **`cover2s = 1.00 / 1.00 / 1.00`**; `NLL = 0.0270`; `mean_sigma = (0.0057 deg, 0.155 eps)`; `1.000` on all 12 `(level, profile)` cells).
    - Paired diff `(Physics v2 − Baseline)`: **`+0.1837`** (`95% CI [+0.1576, +0.2096]`).
  - **ML pilot (`1.7 ms/item`):** **`overall = 1.000`** (`0/1200` misses; `exact = 1.00 / 1.00 / 0.99`; `cover2s = 1.00 / 1.00 / 0.99`; `NLL = 0.0162`; `mean_sigma = (0.0051 deg, 0.252 eps)`).
    - Observed miss difference `(Physics v2 − ML)`: both arms had `0/1200` misses (paired bootstrap degenerates to `[0, 0]` and does not prove equivalence; by the Rule of Three, `0/1200` supports a 95% upper bound of `~0.25%` on each arm's miss rate).

### 5. Hidden Test Tie-Breaker (`submissions/c_physics_v2.csv` vs. `c_ml_pilot.csv`)
- **Command:** `./.venv/bin/python scripts/validate_c_v2.py test` (`25.9s` on 6 workers)
- **Near agreement:** **`240 / 240 (1.000)`**; **exact agreement:** **`238 / 240 (0.992)`** (`pe_4407` `(1.00,10,0.9)` vs `(1.02,9,0.9)` and `pe_9037` `(1.02,8,0.7)` vs `(1.00,8,0.7)` differ by 1 step).
- **Evidence caveat:** The 4 previously disputed maps (`pe_2523`, `pe_3664`, `pe_3766`, `pe_4008`) flipping to match ML is **not** independent evidence, since the 3-level bank was added specifically to address their failure mode; independent checks are `seed=3002`, `seed=7777`, and Entry 4 (`stress26` + `seed=3001`). Furthermore, `240/240` near-agreement does not guarantee identical test scores on the 2 one-step differences (`pe_4407`, `pe_9037`), so up to 2 items could differ (though ML puts `0.95` on a cascade within tolerance of both on `pe_4407`).

### 6. Real STM Pinned vs. Free Calibration & Smoke Checks
- **Command:** `./.venv/bin/python scripts/validate_c_v2.py real`
  - `wong2020/fig1c_low_res` (authors `1.06°`, `dv=9.48`, `vcnp=0.7`):
    - Free (`dv ±15%`): `theta = 1.08 ± 0.0095°`, `eps = 4`, `w = 0.9`, `dv = 10.90` (hits `+15%` bound).
    - Pinned (`dv ±1%, vcnp ±0.5 V`): **`theta = 1.06 ± 0.0122°`** — within one grid step and inside `2σ` of the authors' `1.06°` (`0.694` on `1.06`, `0.199` on `1.04`, `0.106` on `1.08`; `eps = 4`, `w = 0.7`, `ax = (vcnp=+0.65, dv=9.48)`). Note this is a single panel whose author twist angle was already known.
  - `oh2021/fig1c` (authors `1.13°`, which is **above the `1.10°` grid ceiling**, `0.4%` heterostrain, `0.25 K`, `dv=12.12`, `vcnp=3.5`):
    - Free: `theta = 1.08 ± 0.0051°`, `eps = 8 ± 0.241`, `w = 0.7`, `dv = 12.81`, `vcnp = +5.12`.
    - Pinned (`dv ±1%, vcnp ±0.5 V`): `theta = 1.08 ± 0.0050°`, `eps = 8 ± 0.157`, `w = 0.7`, `dv = 12.16`, `vcnp = +3.67`.
  - **Real-data uncertainty caveat:** The `*_sigma` values emitted on real STM data are **invalid** — the sigma floors come solely from synthetic Task 2 data, omit IPT solver bias, and on `oh2021` `1.08 ± 0.005°` is `10σ` away from the authors' `1.13°` (which no grid method capped at `1.10°` can hit).
- **Tests & `dev` smoke check:** `./.venv/bin/python -m pytest -q` → **`17 passed in 7.01s`**; `./.venv/bin/python scripts/make_submission.py --split dev` → **`1.000` near AND `1.00 / 1.00 / 1.00` exact (`60/60`, `|dtheta|=0.000`, `|deps|=0.00`, `cover2s=1.00`, 95% CI `1.000 - 1.000`)**.

---

## 2026-12-15 — Entry 4: Extreme `2.6×` Broadening Stress Test & Exact `seed=3001` Audit

### 1. Worst-Case `2.6×` Broadening Stress Test (`stress26`, `n = 360`)
- **Why run:** Physics v2's `hard` bank uses `2×` nominal broadening (`T_exp=5.0, V_mod=2.5, sigma_E=2.0, sigma_nu=0.05`), whereas `_pseudo_set.params_for(..., jitter=(0.7, 1.3))` can push `hard` items up to `2.6×` (`T_exp=6.5, V_mod=3.25, sigma_E=2.6, sigma_nu=0.065, r_cf=0.30`).
- **Command:** `./.venv/bin/python scripts/validate_c_v2.py stress26 --ml-root ../cascade-hunters-ml`
  - **Set A (`seed=8888`, `240` maps across random cascades: `120` `warm-broad` + `120` `mixed`):**
    - Physics v2: `near = 1.000 (0 misses)`, `exact = 0.967`, `cov2s = 1.000`, `NLL = 0.0534`
    - ML pilot: `near = 1.000 (0 misses)`, `exact = 0.979`, `cov2s = 0.996`, `NLL = 0.0488`
  - **Set B (`seed=8889`, `120` maps on `th1.10_xi10_eps10` and `th1.08_w0.9_xi10_eps10`):**
    - Physics v2: `near = 1.000 (0 misses)`, `exact = 1.000`, `cov2s = 1.000`, `NLL = 0.0024`
    - ML pilot: `near = 1.000 (0 misses)`, `exact = 0.992`, `cov2s = 0.992`, `NLL = 0.0747`
  - **Combined (`ALL`, `n = 360`):**
    - Physics v2: **`near = 1.000 (0 misses)`**, `exact = 0.978`, `cov2s = 1.000`, `NLL = 0.0364`
    - ML pilot: **`near = 1.000 (0 misses)`**, `exact = 0.983`, `cov2s = 0.994`, `NLL = 0.0575`
  - **Calibration nuance:** Combined NLL (`0.0364` vs. `0.0575`) does **not** prove Physics v2 is better calibrated overall—on the `240` random-86 maps ML had slightly lower NLL (`0.0488` vs. `0.0534`), and the combined NLL gap is driven by the `120` maps of just two targeted cascades (with `DEFAULT_BETA = 250.0` hand-picked, not NLL-calibrated).

### 2. Reproduction of the Exact `seed=3001` Audit (`check3001`, `n = 480`)
- **Command:** `./.venv/bin/python scripts/validate_c_v2.py check3001` (`46.0s` on 6 workers)
  - `th1.10_xi10_eps10`: **`120/120` near, `120/120` exact** (`30/30` every profile)
  - `th1.00_w0.7_xi10_eps10`: **`120/120` near, `119/120` exact** (`30/30` every profile)
  - `th1.08_w0.9_xi10_eps10`: **`120/120` near, `120/120` exact** (`30/30` every profile)
  - `th1.00_xi10_eps9`: **`120/120` near, `119/120` exact** (`30/30` every profile)

### 3. Task 2 Submission Verdict (and Independent Extreme-Broadening Audit Note)
- **Independent extreme-broadening audit notes (not re-run locally):** An independent verification run tested `516` extreme-broadening maps (`seed=9191`), reporting `516/516` near and `516/516` coverage for Physics v2 vs. `516/516` near with `5` coverage misses for ML; it also traced `pe_4407` showing ML jumped to off-grid `(1.02, 9, 0.9)` (`eps=9` does not exist at `w0w1=0.9`) by `0.0112` > `0.01` slack, while Physics v2 kept every test prediction on-grid.
- **Physics v2 (`src/ch_team/inference.py` → `submissions/c_physics_v2.csv`)** passed the extreme `2.6×` broadening corner with **`0/360` misses**, tied the ML pilot `1200/1200` on fresh held-out ground truth (`seed=7777`), cleared `480/480` on both `seed=3001` and `seed=3002`, and agrees `240/240` near (`238/240` exact) with ML on the hidden test set — without requiring `torch`, committed weights, or the `clip_gate` shortcut.

---

## 2026-12-16 — Entry 5: Hardened Inference Contract, Reproducible Task 2 Submission & Blind Real-Panel CSV for B/Task 3

### 1. Contract & Release Hardening (`2f9d2a4`, `ec74bf5`)
- **No silent uniform fallback (`2f9d2a4`):** `infer`, `infer_diagnostics`, and `predict` now raise `NoFitError(ValueError)` whenever `len(gate) < 2`, `len(bias) < 2`, or no axis setting provides sufficient overlap (`oh2021/fig1d`).
- **Public diagnostics (`infer_diagnostics`):** Returns `(Prediction, AxisFit, dict(r_star=..., at_bound=...))` so A (`a_sample_table.py`) and D (`realdata.py`) do not need to call private helpers or recompute bounds.
- **Reproducible Task 2 release (`ec74bf5`):** Pinned `cascade-hunters @ git+https://github.com/omniscale-ai/cascade-hunters@51392b21e4997682a851a09e914b40e4bf72238f` in `pyproject.toml`, generated `submissions/submission.csv` (`240` rows) via `./.venv/bin/python scripts/make_submission.py --split test --out submissions/submission.csv`, and verified `cmp -s submissions/submission.csv submissions/c_physics_v2.csv` (`BYTE_IDENTICAL=OK`, `19 passed in 8.47s`).

### 2. Blind Real-Panel Match Table (`scripts/c_real_matches.py` → `docs/c_real_matches.csv`)
- **Command:** `./.venv/bin/python scripts/c_real_matches.py` (passes only arrays + `panel_meta.gate_to_filling`; `twist_angle_deg`/`twist_angle_note` are never passed).
- **Pinned mode (`dv_rel_tol=0.01`, `vcnp_tol=0.05 * V_per_nu`, D-024):**
  - `wong2020/fig1c_low_res`: `th1.06_w0.7_xi10_eps4` (`theta=1.06, eps=4, w0w1=0.7`), `max_p=0.6819`, `r*=0.1983`, `at_bound=[eps, w0w1, gamma_tip]`
  - `wong2020/fig1c_high_res`: `th1.00_xi10_eps4` (`1.00, 4, 0.8`), `max_p=0.9867`, `r*=0.2869`, `at_bound=[theta, eps]`
  - `wong2020/fig3a` (AB site, 0.2% strain): `th1.08_w0.7_xi10_eps10` (`1.08, 10, 0.7`), `max_p=0.9085`, `r*=0.5100`, `at_bound=[eps, w0w1, gamma_tip]`
  - `oh2021/fig1c` (authors `1.13°`, off-grid): `th1.08_w0.7_xi10_eps8` (`1.08, 8, 0.7`), `max_p=0.9989`, `r*=0.3192`, `at_bound=[w0w1]`
  - `choi2021natphys/fig4a` (AB site): box `(1.06, 9, 0.7)` (top-1 cascade `th1.08_w0.7_xi10_eps10`), `max_p=0.9115`, `r*=0.4251`, `at_bound=[w0w1, gamma_tip]`
  - `zhang2026/fig1b` (planar junction, `nu_2d` shear dropped): `th1.00_w0.7_xi10_eps4` (`1.00, 4, 0.7`), `max_p=0.9999`, `r*=0.1424`, `at_bound=[theta, eps, w0w1]`
- **Mandatory Task 3 caveats:**
  1. `at_bound` on `theta` is **not** an off-grid detector (`oh2021/fig1c` sits at `1.08°` unflagged while authors report `1.13°`, confirmed by Samuel's `a/axis-fit` log 33 showing 94% interior fits at `+0.04°` past the grid edge); **`r*` (`0.14–0.51` real vs. `>= 0.85` synthetic)** is the out-of-model fit-quality indicator.
  2. `w0w1 = 0.7` and `gamma_tip` sitting at `±2.5` reflect model-reality misspecification rather than physical parameter estimates; real-data `*_sigma` values are invalid and omitted from `c_real_matches.csv`.

---

## 2026-12-16 — Entry 6: True-Exclusion 2D `pixel_mask`, `fixed_axes` & Task 3 (J1) Feature-Ablation Study

### 1. API & True-Exclusion Design (`src/ch_team/inference.py`, `tests/test_inference.py`)
- **`canonical_grid()`:** Returns copies of `(E_grid, nu_grid)` with shapes `(117,)` (`-58..58` meV) and `(75,)` (`-3.7..3.7`).
- **`pixel_mask` (`None`, `(117,)`, or `(117, 75)` bool) & `fixed_axes` (`AxisFit | None`):** Added as trailing optional kwargs to `CascadeMatcher.{infer, infer_diagnostics, _compute_marginal_terms, _eval_alpha}` and module-level `infer` / `infer_diagnostics` (zero impact on D's `realdata._run_backend` or A's `a_sample_table.py`).
  - Unlike `bias_mask` (which only zeros `W_valid` rows while still scoring templates on zeroed pixels), `pixel_mask` routes through the general `mask_full` / `T_sub` path with `min_pix = 200` so excluded pixels are omitted from both sample and template means and norms.
  - When `pixel_mask is None`, the existing fast unmasked path and narrow-bias `float64` `T_sub` path stay untouched (verified byte-identical Task 2 `submission.csv`, and exact `v_cnp=3.7960`, `r*=0.3192` match on `oh2021/fig1c` against `docs/c_real_matches.csv`).
  - `fixed_axes` evaluates `_eval_alpha` solely at the provided `AxisFit` (skipping Stages 1–2 search and the 27-point perturbation cloud); `infer_diagnostics` also emits `diag["kept_frac"]`.
- **Unit tests (`tests/test_inference.py`):** Added `test_pixel_mask_true_exclusion_ignores_garbage_pixels` (adding `1e6` noise inside masked columns end-to-end and masked rows in `_eval_alpha` leaves correlations/`r*`/prediction identical; all-`True` mask matches `pixel_mask=None` within `1e-5`), `test_pixel_mask_all_false_raises_nofit`, and `test_fixed_axes_preserves_axes_and_skips_refit` (`22 passed`).

### 2. J1 Ablation Results (`scripts/c_j1_ablation.py` → `docs/c_j1_ablation.csv`, `figures/c_j1_ablation.png`)
- **Command:** `./.venv/bin/python scripts/c_j1_ablation.py` (`80` real-panel rows across `wong2020/fig1c_low_res`, `wong2020/fig3a`, `oh2021/fig1c`, `choi2021natphys/fig4a`, `zhang2026/fig1b`, blind `panel_meta.gate_to_filling` only, D-024 pins `dv_rel_tol=0.01`, `vcnp_tol=0.05 * V_per_nu`). Each arm (`fixed` vs. `refit`) compares `Δθ`, `Δε`, `Δw`, and `top1_flip` against that arm's own `full` baseline; `max_p` is omitted because `DEFAULT_BETA = 250.0` does not scale with `kept_frac`.
- **Finding 1 — Real-data misfit sits inside the low-bias pinned/phonon window; outer cascade branches carry the stable `θ` signal:**
  - Evaluating **only** `|E| <= 10 meV` (`kept=0.179`) collapses `r*` on every real panel (`0.1953→0.1419` Wong 1c, `0.5069→0.3402` Wong 3a, `0.3164→0.1103` Oh 1c, `0.4144→0.0166` Choi 4a, `0.1420→0.0942` Zhang 1b under `fixed`) and induces top-1 flips on 5/5 panels (`|Δθ|` up to `0.08°` on Zhang 1b fixed, `0.04–0.06°` on Wong 1c/3a refit).
  - Masking out the low-bias core (`only_E_gt_10`, `kept=0.821`) or the `±22 mV` phonon gap (`hide_phonon_22`, `kept=0.615`, D §5.1(b)) **raises `r*` sharply across 4/5 real panels** (`0.1953→0.4823` Wong 1c, `0.3164→0.6304` Oh 1c, `0.4144→0.5121` Choi 4a, `0.1420→0.4372` Zhang 1b fixed; `refit` reaches `0.4553` on Zhang 1b and `0.6383` on Oh 1c). Under `only_E_gt_10` with `fixed` axes, `θ` stays unchanged (`Δθ=0.00`) on Wong 1c, Wong 3a, Oh 1c, and Choi 4a, while Zhang 1b shifts `1.00°→1.02°` (`1.04°` `refit`; `1.10°` under `hide_phonon_22` `fixed`).
- **Finding 2 — Separating feature attribution (`fixed`) from calibration drift (`refit`):**
  - On `oh2021/fig1c`, `hide_resets` (`min_k |ν - k| > 0.25`) shifts `θ` by only `-0.02°` under `fixed` (`1.08°→1.06°`, `r*=0.2874`) vs. `-0.08°` (`1.08°→1.00°`, `v_cnp` drifting `3.796→3.526 V`) under `refit`, showing that integer-filling reset landmarks stabilize `V_cnp` before `θ`.
  - On `wong2020/fig3a`, `fixed/full` (single-point `(1.06, 9, 0.7)`, `r*=0.5069`) vs. `refit/full` (27-point-marginalized `(1.08, 10, 0.7)`, `r*=0.5100`) share the identical top-1 cascade `th1.08_w0.7_xi10_eps10` (`top1_flip=0`), reflecting tolerance-box averaging rather than axis motion.
- **Finding 3 — Synthetic controls (`seed=6101` on-grid `n=32`, `seed=6102` off-grid `n=24` true `θ=1.10` on `θ <= 1.06` bank):**
  - **On-grid (`seed=6101`):** `near_hit = 1.000 (32/32)` across all 7 two-sided masks for both `fixed` and `refit` (`mean_r*` stays `0.970–0.986`, `exact` dips modestly to `0.875` `fixed` / `0.844` `refit` on `only_E_le_10`). On synthetic data matching the generator, every spectral band is redundant and self-consistent.
  - **Off-grid (`seed=6102`):** `near_hit = 0.000 (24/24)` across all masks, `mean_r*` drops to `0.866–0.967` vs. `0.970–0.986` on-grid, and `13–17/24` items flip top-1 under `only_E_le_10`, `hide_resets`, or `hide_phonon_22` (`0–14/24` `fixed`, `14–17/24` `refit`), reproducing the mask sensitivity seen on real STM maps when the forward model is outside the bank.

---

## 2026-12-16 — Entry 7: `extra_cascades` Extension Hook, Common `±40 mV` Fits for B & Strained-QMC J1 Ablation

### 1. `extra_cascades`, `base_library` & `load_extra_npz` (`src/ch_team/inference.py`, `tests/test_inference.py`)
- **Purpose:** Unblocks A & D's `θ = 1.12, 1.14, 1.16` `tbg-ipt` sweep and Task 3 custom-template comparisons (`QMC`) without modifying `CascadeMatcher` internals or Task 2 `predict()`.
- **API:**
  - `load_extra_npz(path, name=None, theta=None, eps=None, w0w1=None, mirror=True)` loads any `tbg-ipt` `.npz` (`w, nu, A_f, A_c, params_json`) and mirrors `nu >= 0` into `(meta_row, TheoryCascade)`.
  - `CascadeMatcher(..., extra_cascades=None, base_library=True)` accepts `.npz` paths or `(meta_row, TheoryCascade)` pairs alongside (or instead of) the shipped 86 cascades, rejecting duplicate names and guarding `at_bound` against single-value axes (`np.isclose(g.min(), g.max())`).
- **Tests:** `test_load_extra_npz_matches_load_theory` and `test_extra_cascades_extends_grid_and_recovers_offgrid_theta` (`./.venv/bin/python -m pytest -q` → `24 passed in 11.45s`).

### 2. Common `±40 mV` (`pinned_40mV`) Real-Panel Table (`scripts/c_real_matches.py`)
- **Command:** `./.venv/bin/python scripts/c_real_matches.py` → appends `6` `pinned_40mV` (`|E| <= 40 mV`, D-024 pins) rows to `docs/c_real_matches.csv` (`18` total rows, preserving all `12` full-window `pinned`/`free` rows identically) and exports `docs/c_real_matches_40mV.csv` (`6` rows labeled `mode=pinned` for Joel's `scripts/b_fit_residuals.py --matches docs/c_real_matches_40mV.csv`).
- **Result vs. A logs 38–41:** Cropping to `±40 mV` matches Oh's bias span (`±40 mV`) and B's `prepare_real` window, and reproduces Sam's corner shift: `wong2020/fig1c_low_res` moves `(1.06, 4, 0.7)` `r*=0.1983` → `(1.06, 9, 0.7)` (`th1.08_w0.7_xi10_eps10`, `r*=0.3346`), `wong2020/fig1c_high_res` moves `(1.00, 4, 0.8)` `r*=0.2869` → `(1.06, 9, 0.7)` (`r*=0.3872`), `choi2021natphys/fig4a` moves `(1.06, 9, 0.7)` → `(1.08, 10, 0.7)`, and `zhang2026/fig1b` moves `(1.00, 4, 0.7)` → `(1.02, 5, 0.8)`.

### 3. Strained (`0.15%`) vs. Unstrained (`0%`) QMC J1 Feature-Ablation (`scripts/c_qmc_strain_j1.py` → `docs/c_qmc_strain_j1.csv`, `figures/c_qmc_strain_j1.png`)
- **Command:** `./.venv/bin/python scripts/c_qmc_strain_j1.py` (`60` rows across `5` blind real panels, comparing Crippa `theory/qmc/cascade_plot_2` `0%` strain and `cascade_plot_3` `0.15%` strain+relaxation at `θ=1.05, ε=6, w0/w1=0.8` under both `fixed_ipt_axes` and D-024 `refit_qmc_axes`).
- **Where strain's gain lives (`Δr* = r_strained − r_unstrained`):**
  - **STM panels (`wong1c`, `wong3a`, `oh1c`, `choi4a`):** Strained QMC beats unstrained QMC on full and `common_40mV` under both arms (`fixed_ipt_axes` full `Δr*`: `+0.0895` Wong 1c, `+0.2282` Wong 3a, `+0.1265` Oh 1c, `+0.1042` Choi 4a; `refit_qmc_axes` full: `+0.0775`, `+0.2087`, `+0.1551`, `+0.1060`).
  - **Confirmation of A/D's hypothesis on `wong1c`, `oh1c`, `choi4a`:** Inside **`|E| <= 10 meV` (`only_E_le_10`)**, strain gain stays strongly positive (`fixed` `Δr* = +0.1412 / +0.1312 / +0.1327`; `refit` `+0.0936 / +0.1267 / +0.0154`), whereas masking low-bias structure (`hide_phonon_22`, `|E| > 22 meV`) shrinks or **reverses** the strain advantage (`refit` `Δr* = -0.0342 / -0.0302 / -0.1599`). Thus, on these three maps, strained QMC's gain comes from the `~±10 meV` strain-split low-bias features rather than the outer Hubbard/cascade branches.
  - **`wong2020/fig3a` (the authors' strained AB-site map) exception:** Strained QMC maintains large `Δr*` across every band (`refit` `+0.1564` at `|E| <= 10`, `+0.1785` at `|E| > 10`, `+0.1204` at `|E| > 22`) AND **outperforms the entire 86-cascade unstrained IPT library** (`r_strained = 0.6360` full, `0.6442` `common_40mV`, `0.7023` `|E| > 10` vs. best IPT `0.5100 / 0.5456 / 0.5623`).
  - **`zhang2026/fig1b` (`~1.00°` planar junction):** Both `θ=1.05` QMC templates anti-correlate (`-0.257..-0.434`) whenever `|E| > 10 meV` is included, turning positive only inside `|E| <= 10 meV` (`+0.0756` unstrained, `+0.2458` strained on `refit_qmc_axes`).

---

## 2026-12-16 — Entry 8: B-Box Feature Ablation (`window` Primary; `reset`/`far_branch` Exploratory)

- **Command:** `git show e9e46ba:docs/b_ablation_boxes.csv > /tmp/b_ablation_boxes_e9e46ba.csv && ./.venv/bin/python scripts/c_b_box_ablation.py --boxes /tmp/b_ablation_boxes_e9e46ba.csv --matches docs/c_real_matches_40mV.csv --out docs/c_b_box_ablation.csv` (`204` rows, `seed=7200`, `0` `NoFitError`s).
- **Method:** Maps the union of Joel's raw `(gate_V, bias_mV)` boxes (`b/features @ e9e46ba`, `77` boxes) onto `canonical_grid()` through C's `±40 mV` pinned `AxisFit` (applying `de0` and `gamma_tip`), runs `fixed_axes` ablations across the `5` STM panels (`oh2021/fig1c` under both `prepare_real` and `prepare_curvature`), and compares against `5` contiguous whole-column-segment same-`E` controls drawn from a random start column using one unified outside-all-B exclusion rule (`outside_all_B_cols`, falling back to `outside_all_B_pix_fallback` when strict non-B columns `< n_feat`). Rows with `pool_ratio = pool_size / n_feat < 2` are flagged `"controls overlap, spread is not an error bar."`
- **Primary (`window`):**
  - `0/6` top-1 flips; `hide_window` `Δr*` vs. contiguous same-`E` control `Δr*` is inconsistent across panels and reverses with cleaning on `oh2021/fig1c`:
    - `wong2020/fig1c_low_res` (`prepare_real`): `-0.0099` vs. `-0.0007 ± 0.0204` (`pool_ratio=1.82`)
    - `wong2020/fig1c_high_res` (`prepare_real`): `+0.0184` vs. `+0.0064 ± 0.0074` (`pool_ratio=1.77`)
    - `wong2020/fig3a` (`prepare_real`): `+0.0216` vs. `-0.0018 ± 0.0061` (`pool_ratio=1.52`)
    - `oh2021/fig1c` (`prepare_real`): `+0.0435` vs. `+0.0155 ± 0.0327` (`[-0.0245..+0.0598]`, `pool_ratio=1.55`)
    - `oh2021/fig1c` (`prepare_curvature`): `+0.0309` vs. `+0.0472 ± 0.0048` (`pool_ratio=1.04`)
    - `choi2021natphys/fig4a` (`prepare_real`): `+0.0050` vs. `+0.0206 ± 0.0123` (`pool_ratio=1.29`)
  - All `6/6` window rows have `pool_ratio < 2` (`1.04–1.82`), so controls overlap and their spread is not an error bar.
- **Exploratory (`reset`, `far_branch`):** `2/12` top-1 flips, both on `wong2020/fig1c_high_res` (the smallest, hole-side-only panel). On Wong high-res a same-size random block also flips the top-1 (`1/5` reset controls), so the 2 flips there reflect a fragile map, not feature importance. Full per-panel numbers are recorded in `docs/c_b_box_ablation.csv`.
- **Side note (`control_2d_E_shift`):** Mean `Δr*` stays between `-0.0136` and `+0.0043` on windows, reflecting only that low-`E` pixels are matched worse than high-`E`.
- **Verdict & checks:** No feature class consistently drives the fit. `./.venv/bin/python -m pytest -q` (`24 passed`), `./.venv/bin/python scripts/decisions_gate.py` (`ok (20 entries)`).

---

## 2026-12-16 — Entry 9: Rejected `r*`-Tempered `β` Prototype & Cross-Check Branch Pointer

- **What was tried and rejected (before `2f9d2a4`):** Prototyped tempering `β` by best template correlation on real-data runs (`"panel_meta" in pe`) using `β_eff = β · min(1, g(r*) / g(r_ref))`, `g(r) = r / (1 - r²)`, with pre-measured `r_ref = 0.981` (median `r*` on `120` synthetic hard items, `seed=4545`: p10 `0.954`, p90 `0.995`, min `0.932`), aiming to widen real-data `*_sigma` without changing Task 2 behavior.
- **Why it failed (measured negative result):**
  - **Real panels (`r* = 0.20–0.43`):** `β_eff` dropped to `2.0–5.0`, flattening the 86-way posterior (`max_p = 0.015–0.028`, `σ_θ ≈ 0.043–0.047°` ≈ uniform grid spread). That makes `2σ` coverage trivial while letting point estimates drift by noise (`wong2020/fig1c_low_res` pinned shifted `1.06° → 1.08°`), likely because the profile likelihood omits differing `N_eff` across real maps.
  - **Off-grid synthetic protocol (Sam's rule, `Δ = 0.04°` past grid edge, `48` items/arm, `seeds 9901 / 9951`):** Tempering improved `ε` coverage (`0.688 → 0.917` top, `0.792 → 0.979` bottom) without harming full-library controls (`1.000 / 1.000`), but failed to fix `θ` `2σ` coverage (`top`: `0.000 → 0.000`, `bottom`: `0.021 → 0.062`) because `~0.07°` error beyond the grid boundary is bias outside the hypothesis space, not imprecision inside it.
- **Decision taken:** Stripped tempering out of `src/ch_team/inference.py` prior to `2f9d2a4`; shipped `NoFitError` and public `infer_diagnostics()` (`r_star`, `at_bound`, `kept_frac`) instead, keeping real-data `*_sigma` untrusted (`D-037 (4)`).
- **Reproducibility & branch pointer:** The ML neural posterior cross-check (`docs/log_ml_posterior.md`) and standalone tempering script (`scripts/c_tempering_study.py`, subcommands `r0 | offgrid | real | notest | diag`, verified against `2f9d2a4`) live on the read-only branch `c/ml-posterior` (`6f9823c`), intentionally kept unmerged so `main` stays pure NumPy/SciPy without `torch` or model weights. Also note that Day 1 Entry 2 line 124 wording (*"same device as Wong 2020"* for `oh2021/fig1c`) was superseded by the Oh 2021 Methods correction (`docs/task3_explore.md` §4.1: *"Device B is Device A from Ref. 20"*; metadata mismatch noted in `D-036 (4)`, and `Oh Fig. 1f` = `Wong Device A` in A's `docs/log_c_ml.md` entries 25 & 44).

