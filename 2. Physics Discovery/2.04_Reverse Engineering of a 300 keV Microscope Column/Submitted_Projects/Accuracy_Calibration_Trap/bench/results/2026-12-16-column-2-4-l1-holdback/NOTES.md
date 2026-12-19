# Challenge 2.4 · L1 internal_holdback (30–49) · 2026-12-16 JST

**Digital-twin disclosure (B-8).** Every column image, transfer map, and hidden truth value comes from the pinned upstream EDMORE / emtwin `ColumnOracle` simulator (commit `82263a15`, `FakeSentinelColumnOracle` in synthetic checks); no physical Titan 300 or JEOL hardware transfer is claimed or measured.

[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference

[P-7] control quarter_exposure_stress is reported only and does not block

## Single-shot holdback results (`seeds 30–49`, `n = 20` columns/arm)

All four pre-registered arms completed `20/20` columns each (`80/80` episodes, zero failures, exceptions, incomplete budgets, or missing parameters). Locked calibration factors `c` come from `bench/results/2026-12-16-column-2-4-l1-calibration/calibration_c_receipt.json` (SHA-256 `31d3127021802ce46a8e60a1ee5e41a0cd6ed7a42936fe5c89e51fce2477433a`) and were never refit on holdback (B-1, B-2, B-3).

### Calibrated scores (`sigma_cal = c * s_raw`, Amendment 3 §6.1 identifiability `< 0.10 / < 0.50`)

| Frozen L1 arm | N (Comp/Conv) | Locked `c` | Cal Total (Median) | Min..Max Cal Total (`< 0.50`) | Cal Acc | Cal Int | Cal Cov (±2σ, Min) | Cal Ident (W/C/N) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `nominal_design` | 20 (20/20) | 1.0 | 0.4018 (0.4027) | 0.2935 (s35)..0.4663 (s36) (`20/20`) | 0.3406 | 0.4935 | 0.969 (0.889) | 0.0 / 0.0 / 18.0 |
| `gauss_newton_fixed_sweep` | 20 (20/12) | 3.043584312930332 | 0.8834 (0.9118) | 0.6183 (s30)..0.9481 (s42) (`0/20`) | 0.8997 | 0.8591 | 0.944 (0.222) | 11.8 / 3.9 / 2.4 |
| `gauss_newton_static_fisher_order` (**Amd. 4 default**) | 20 (20/11) | 3.3190313754546352 | **0.8954 (0.9190)** | 0.6489 (s30)..0.9608 (s31) (`0/20`) | 0.9155 | **0.8654** | 0.925 (0.222) | **12.1 / 4.6 / 1.3** |
| `gauss_newton_active_a_optimal` (orig. pre-cal default) | 20 (20/13) | 23.835915690503903 | 0.8311 (0.8400) | 0.7171 (s30)..0.8780 (s40) (`0/20`) | **0.9363** | 0.6732 | 0.997 (0.944) | 1.1 / 10.6 / 6.3 |

### Raw uncalibrated diagnostics (`c = 1.0`)

| Frozen L1 arm | Raw Total (Median) | Raw Int | Axial z MAE (mm, Med) | Raw Cov (±2σ, Min) | Raw Ident (W/C/N) | χ²/valid | Mean Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_design` | 0.4018 (0.4027) | 0.4935 | 1.6830 (1.6060) | 0.969 (0.889) | 0.0 / 0.0 / 18.0 | NA | 10.80 |
| `gauss_newton_fixed_sweep` | 0.8874 (0.9402) | 0.8691 | 0.5714 (0.3325) | 0.725 (0.111) | 14.2 / 3.9 / 0.0 | 0.509 | 643.77 |
| `gauss_newton_static_fisher_order` | 0.9007 (0.9460) | 0.8786 | 0.4473 (0.3216) | 0.711 (0.000) | 14.9 / 3.1 / 0.0 | 1.412 | 655.38 |
| `gauss_newton_active_a_optimal` | **0.9186 (0.9635)** | **0.8921** | **0.3251 (0.1793)** | 0.769 (0.056) | 15.6 / 2.4 / 0.0 | 1.796 | 722.07 |

## Paired comparison vs `gauss_newton_fixed_sweep` (`n = 20`, `0` dropped)

| Arm | Axial Wins | Mean Δz (mm) | Rel Δz (%) | 95% CI Δz (mm) | Raw ΔTotal (95% CI) | Cal ΔTotal (Wins) | Cal ΔInterval (Wins) | H3 (`30–34`) |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| `nominal_design` | 2/20 | -1.1116 | -194.6% | [-1.4348, -0.7580] | -0.4857 ([-0.5355, -0.4323]) | -0.4817 | -0.3657 | `False` |
| `gauss_newton_static_fisher_order` | 10/20 | +0.1240 | +21.7% | [-0.1161, +0.3531] | +0.0133 ([-0.0388, +0.0591]) | **+0.0120 (12/20)** | **+0.0063 (17/20)** | `False` |
| `gauss_newton_active_a_optimal` | 15/20 | +0.2463 | +43.1% | [+0.0486, +0.4495] | +0.0312 ([-0.0128, +0.0750]) | -0.0524 (4/20) | -0.1859 (1/20) | `False` |

Split-half raw breakdown (`30–39` vs `40–49`, `n = 10` each):
- `gauss_newton_static_fisher_order`: `5/10` axial wins (`+20.7%` z MAE reduction, `ΔTotal = +0.0080`) on `30–39`; `5/10` axial wins (`+23.6%`, `ΔTotal = +0.0185`) on `40–49`.
- `gauss_newton_active_a_optimal`: `7/10` axial wins (`+40.7%`, `ΔTotal = +0.0322`) on `30–39`; `8/10` axial wins (`+47.6%`, `ΔTotal = +0.0302`) on `40–49`. On `30–34`, Gate H3 failed strictly on `mean_coverage_gain = -0.0333 < 0` despite `4/5` axial wins (`+44.1%`), `mean_total_gain = +0.0488`, and `sensitivity_increased = True`.

## Amendment 4 confirmation verdict & uncertainty note (B-2, B-3, B-8, R-5)

- **Amendment 4 fallback check (`NOT TRIGGERED`):** The pre-unblinding Amendment 4 confirmation rule specified switching from `gauss_newton_static_fisher_order` to `gauss_newton_fixed_sweep` only if holdback yielded `mean_calibrated_total < 0.75` or `>= 2/20` columns with calibrated `total < 0.50`. Observed `gauss_newton_static_fisher_order` achieved **`mean_calibrated_total = 0.8954`** (`>= 0.75`) and **`0/20` columns `< 0.50`** (minimum `0.6489` on seed 30), confirming deployment of `gauss_newton_static_fisher_order` (`c = 3.3190313754546352`) with no selection contamination.
- **Calibration-accuracy trade-off preserved transparently (`R-5`):** `gauss_newton_active_a_optimal` achieved the best raw accuracy (`0.9363`) and axial recovery (`0.3251 mm`, `95% CI [+0.0486, +0.4495] mm` excluding zero), but its unconverged `calibration_dev` seed 29 forced `c = 23.8359`, suppressing calibrated interval scores (`0.6732`, `cal total = 0.8311`, `1.1 / 10.6 / 6.3` identifiability). Under B-2/B-3, `seed 29` and locked `c` remain untouched.
- **Sample-size caveat (`B-8`):** With `n = 20` holdback columns, 95% CIs on raw `ΔTotal` vs `fixed_sweep` span zero (`[-0.0388, +0.0591]` for static Fisher; `[-0.0128, +0.0750]` for active A-optimal).

## Recorded run (B-7, B-10)

- Command (executed inside clean detached worktree pinned to `ab861aa`): `python scripts/run_column_2_4.py --manifest runs/column_2_4/manifest_l1_internal_holdback.json --arms nominal_design gauss_newton_fixed_sweep gauss_newton_static_fisher_order gauss_newton_active_a_optimal --exposure-s 0.01 --workers 10 --numba-threads 4 --expected-policy-sha256 08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f --gate-g1-reviewer member2 --gate-g1-approved-at 2026-12-16T04:40:00+09:00 --freeze-record runs/column_2_4/freeze_record_l1_ab861aa_locked_c.json --calibration-c-receipt runs/column_2_4/2026-12-16-l1-calibration-dev/calibration_c_receipt.json --out runs/column_2_4/2026-12-16-l1-internal-holdback`
- Commit: `ab861aa19e3c37389cfe73ad08980d8cdf8ced06`
- Policy SHA-256: `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f` (`pinned=True`)
- Manifest SHA-256: `c450e7b63cb5e051d834a10ec4022a1a8474632f7afa753f05abbbdf1a435261`
- Calibration receipt SHA-256: `31d3127021802ce46a8e60a1ee5e41a0cd6ed7a42936fe5c89e51fce2477433a`
- Gate M1 5-pair (10-run) projection: `42.33 min` 2-worker parallel (`84.67 min` serial, cap `60.0 min`)
- `/dev/shm/mic_column_*` clean after (`shared_active=False`, `leaked=0`)
