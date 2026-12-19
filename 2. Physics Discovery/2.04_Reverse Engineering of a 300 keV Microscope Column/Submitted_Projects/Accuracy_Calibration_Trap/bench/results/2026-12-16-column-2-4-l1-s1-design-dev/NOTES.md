# Challenge 2.4 · L1 S1 quarter-exposure stress (`0.0025 s`, `design_dev 10–19`) & `solve.py` local checks · 2026-12-16 JST

**Digital-twin disclosure (B-8).** Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin `ColumnOracle` simulator (commit `82263a15`, `FakeSentinelColumnOracle` in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference

[P-7] control quarter_exposure_stress is reported only and does not block

## S1 quarter-exposure stress (`0.0025 s`, `binning=8`, `design_dev 10–19`, `n = 10` columns/arm)

All four frozen arms completed `10/10` columns (`40/40` episodes in `27m50s` wall, zero failures, exceptions, incomplete budgets, or missing parameters).

| Frozen L1 arm | N (Comp/Conv) | Raw Total (Med) | Acc | Int | Axial z MAE (mm, Med) | Raw Cov (±2σ, Min) | Raw Ident (W/C/N) | χ²/valid | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_design` | 10 (10/10) | 0.4341 (0.4319) | 0.3932 | 0.4954 | 1.4474 (1.4888) | 0.978 (0.944) | 0.0 / 0.0 / 18.0 | NA | 9.29 |
| `gauss_newton_fixed_sweep` | 10 (10/6) | 0.9370 (0.9515) | 0.9430 | 0.9282 | 0.3000 (0.2521) | 0.867 (0.333) | 13.8 / 4.2 / 0.0 | 0.475 | 512.77 |
| `gauss_newton_static_fisher_order` | 10 (10/5) | 0.9477 (0.9589) | **0.9563** | 0.9348 | **0.2288 (0.2183)** | 0.889 (0.444) | **14.7 / 3.3 / 0.0** | 0.432 | 525.74 |
| `gauss_newton_active_a_optimal` | 10 (10/9) | **0.9483 (0.9598)** | 0.9556 | **0.9375** | 0.2369 (0.2043) | **0.906 (0.444)** | 14.4 / 3.6 / 0.0 | 0.541 | 565.61 |

Photon-count and paired S1 diagnostics (`design_dev 10–19` only per PROTOCOL §4.2, non-blocking per `[P-7]`):
- **Frame dose diagnostics:** `n_low_count_frames = 0` and `n_clipped_frames = 0` across all `30/30` physics episodes; `mean_electrons_per_frame = 1.560377e7`.
- **Paired vs `gauss_newton_fixed_sweep` (`10/10` pairs):**
  - `gauss_newton_static_fisher_order`: `6/10` axial wins, `mean Δz = +0.0712 mm` (`+23.7%`, `95% CI [-0.0680, +0.2107]`), `ΔTotal = +0.0107`, `ΔInterval = +0.0066`, `ΔCov = +0.022`, Gate H3 (`10–14`) `False`.
  - `gauss_newton_active_a_optimal`: `6/10` axial wins, `mean Δz = +0.0631 mm` (`+21.0%`, `95% CI [-0.0720, +0.2136]`), `ΔTotal = +0.0113` (`[-0.0059, +0.0302]`), `ΔInterval = +0.0093`, `ΔCov = +0.039`, Gate H3 (`10–14`) `False` (`mean_total_gain = +0.0196 < 0.02`, all other H3 criteria met including `4/5` axial wins and `sensitivity_increased = True`).

## End-to-end `solve.py --local` live verification (`design_dev` Seed `11` only)

- **Venv requirement (fail-loud note):** Invoking `solve.py` under the bare oracle venv (`mic_2_4_oracle`) exits with code `1` (`Could not import column adapter. Nominal submission retained.`) because that venv intentionally isolates the oracle without `jsonschema` (imported by `src/mic_agent/tools.py`). Running `solve.py` requires the project venv (`mic_hackathon_3`, per `AGENTS.md §0`) with `EDMORE` and `vendor/emtwin` on `PYTHONPATH`.
- **Frozen `ab861aa` check (`gauss_newton_active_a_optimal`, `--calibration-factor 23.835915690503903`):**
  - Completed Seed 11 in `255.0 s` (`112` images, `39.598` acquisitions).
  - Upstream `tem_twin3.column_oracle.score.score`: **`total = 0.855083`**, **`accuracy = 0.982209`**, **`interval = 0.664394`**.
  - Identifiability labels: `0 well / 12 coarse / 6 not` (`0` threshold mismatches vs `column_submission_adapter` `< 0.10 / < 0.50`).
  - Parity vs `bench/results/2026-12-16-column-2-4-v3-freeze/results.json` Seed 11 `gauss_newton_active_a_optimal`: `max_err_diff = 9.62e-7`, `max_cal_sig_diff = 1.05e-7`.
- **Post-Amendment-4 `HEAD` check (`gauss_newton_static_fisher_order`, `src/mic_agent/column_calibration_locked.json`, `c = 3.3190313754546352`, zero arm/factor flags):**
  - Completed Seed 11 in `192.9 s` (`112` images, `39.598` acquisitions).
  - Upstream `tem_twin3.column_oracle.score.score`: **`total = 0.904752`**, **`accuracy = 0.910604`**, **`interval = 0.895973`**.
  - Identifiability labels: `12 well / 6 coarse / 0 not` (`0` threshold mismatches vs `column_submission_adapter` `< 0.10 / < 0.50`).
  - Parity vs `bench/results/2026-12-16-column-2-4-v3-freeze/results.json` Seed 11 `gauss_newton_static_fisher_order`: `max_err_diff = 5.86e-7`, `max_cal_sig_diff = 2.61e-8`.

## Recorded S1 run (B-7, B-10)

- Command (executed inside clean detached worktree pinned to `ab861aa`): `python scripts/run_column_2_4.py --manifest runs/column_2_4/manifest_l1_design_dev.json --arms nominal_design gauss_newton_fixed_sweep gauss_newton_static_fisher_order gauss_newton_active_a_optimal --stress-s1 --workers 10 --numba-threads 4 --expected-policy-sha256 08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f --gate-g1-reviewer member2 --gate-g1-approved-at 2026-12-16T04:40:00+09:00 --out runs/column_2_4/2026-12-16-l1-stress-s1-design-dev`
- Commit: `ab861aa19e3c37389cfe73ad08980d8cdf8ced06`
- Policy SHA-256: `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f` (`pinned=True`)
- Manifest SHA-256: `0e0a1eb602742ab0d73f8306c4753d953cb1fd659fb724e1ed00f63dc45d4f52`
- `/dev/shm/mic_column_*` clean after (`shared_active=False`, `leaked=0`)
