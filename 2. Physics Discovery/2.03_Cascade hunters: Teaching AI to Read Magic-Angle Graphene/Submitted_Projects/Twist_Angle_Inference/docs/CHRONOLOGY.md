# Cascade Hunters — Team Chronology & Reversals

Unified summary across all four pipeline roles (**A** Samuel, **B** Joel, **C** Michael, **D** Awab), anchored to entry dates and merged PR SHAs on `main`. The append-only per-owner logs and `docs/decisions.md` (`D-001..D-042`) are the primary record; where this summary differs, the source log wins.

## Per-Owner Roles & Primary Logs

| Role | Owner | Core Deliverables | Primary Log |
|---|---|---|---|
| **A** | Samuel Winch | Axis fit (`nuisance.py`), real-data gate calibration (`realaxes.py`), off-grid/stress/corner/strain tests | `docs/log_c_ml.md` (`1–55`) |
| **B** | Joel Solomon Semeneh | Feature extraction (`features.py`), Task 1 comparison (`task1_compare.md`), ablation boxes & residuals | `docs/log_b_features.md` (`B-1..B-29`) |
| **C** | Michael Cole | Task 2 physics matcher (`inference.py`, `submissions/submission.csv`), ML cross-check, J1 & QMC ablations | `docs/log_c_physics.md` (`Entries 1–9`) + `c/ml-posterior` |
| **D** | Awab Ibrahim | Real-data pipeline (`realdata.py`, `test_realdata.py`), `qmc_bias()`, `6 K` & `1.12–1.16°` sweeps, Task 3 writeup (`task3_explore.md`), live Task 3 numbers (`d_task3_live.json`), Task 3 figures | `docs/worklog_d.md` (`§1–§15`) + `docs/decisions.md` (`D-036..D-041`) |

Abbreviations below: `A n` = `log_c_ml`, `B-n` = `log_b_features`, `C n` = `log_c_physics`, `ML` = `c/ml-posterior:docs/log_ml_posterior.md`, `wd §n` = `worklog_d`.

## Key Milestones

### 15 Dec 2026 (Day 1 — Setup, Audits & Core Methods)

| Owner | Milestone | Source IDs / Ref |
|---|---|---|
| A | Standalone repo, frozen `interfaces.py`, 4-role split, hard tier carries `92%` of headroom | `D-001..D-020`, `A 1–3` |
| A | Joint symmetry axis fit, `gamma_tip` profiling (`0.890 → 0.990`), paired banks, do-no-harm screen | `A 4–16`, `D-021..D-034` |
| B | `pip` fallback for `uv`, Viterbi band tracking, 46-dim feature vector, `prepare_real`, Task 1 figure | `B-1..B-13` |
| C | Dual-track setup: `c/ml-posterior` (`360k` CNN/transformer) vs physics matcher; ML cross-check `seed=3001` audit catches V1 warm-broad miss → 3-level physics v2 (`1200/1200` tie vs ML, `0/360` at `2.6×` extreme broadening) | `C 1–4`, `ML audit` (`c/ml-posterior` `6f9823c`) |
| D | Setup baseline (`0.833` dev, matches organisers) and read-only audit of grid, QMC references and real datasets; `qmc_bias()`: IPT pinned windows `0.30–0.42 ν` narrower than QMC #2 and no grid `ε` closes the gap → `ε` refused: biased; `hu2025` refused (not a dI/dV map); `realdata.py` skeleton + unit tests; started personal log `worklog_d.md` | `D-036`, `wd §1–§3` (`a082977`, `beee8c4`, `8d21323`) |
| D | C handoff check: `realdata` passed the gate calibration under `pe["meta"]`, so C's `infer()` fell back to `9.5 V/ν` (Choi fitted `8.44` vs real `1.29 V/ν`, `6×` off) → twist-stripped `pe["panel_meta"]`, C's 5 validated panels by default, free + pinned axes, no real-data `σ` | `D-037`, `wd §4` (`7f1f53a`) |
| D | Overnight runbook: `11.6 K` validation `PASS`, `6 K` sweeps non-convergent near resets → no resolvable `6` vs `11.6 K` difference (symmetric phase only); `scripts/check_6k_runs.py` independent audit | `D-038`, `wd §7–§8` (`2c44395`) |
| D | `realdata` audit fixes: QMC #2 row-order bug (numbers unchanged), fragment-width merge, `ε` bound censored at grid edge, `qmc_baseline_check()` (true-`ε` twins rank `48th`/`55th` of `86`), `strain_control()` (`0.15 %` strain narrows windows like IPT bias), blind verdicts + `post_fit_check()`, `0.05 ν` per-panel pins, `panel_meta` allowlist (Zhang twist-note leak) → `45`/`55` tests pass | `D-039`, `wd §9` (`2c44395`) |
| D | Task 3 writeup draft (`task3_explore.md` §1–§2), Plot 1 (`qmc_solver_strain_temp.png`) via `scripts/task3_figures.py`, `θ`-only axis-sensitivity flag | `wd §10` (`baf4ac5`) |
| A | Paired A-vs-C (`396` items, both `1.000`, C `+17` exact + `σ`); `realaxes` lever arm; Oh 2021 Methods fix (`Oh Device B = Wong A`) | `A 17–27` |

### 16 Dec 2026 (Day 2 — Hardening, Task 3 Ablations & Full Integration)

| Owner | Milestone | Source IDs / Merge SHA |
|---|---|---|
| C | `NoFitError`, `infer_diagnostics` (`r_star`, `at_bound`), pinned `submission.csv`, true-exclusion `pixel_mask`, common `±40 mV` fits, `extra_cascades`, strained-QMC J1 ablation; rejected `r*`-tempering logged | PR `#1` (`fb7ade4`), PR `#13` (`74e9695`), `C 5–7, 9`, `ML 7a–7b` |
| B | `±40 mV` residuals remove sign flips (`B-17`); Task 1 window robustness narrowed to Oh (`B-19`); `77` raw-unit ablation boxes (`B-22`); C's ablation result logged on B's side: windows do not drive the fit (`B-23`); `abs()` bias-step fix + `5` `pytest` smoke tests for `features.py` (`B-24`) | PR `#2, #3, #5, #6` (`c675083`, `39dfa40`, `be5eb18`, `ef2facf`) |
| C | B-box J1 ablation vs contiguous same-`E` controls → null (`0/6` window flips; outer band drives the fit) | PR `#4` (`cac6ef3`), PR `#10` (`c855083`), `C 8`, `D-042` |
| A | `D-035` submits with C's pipeline; Choi `2–20 K` trend, off-grid failure, `12/15` corner pile-up, J2 `CONDITIONS DOMINATE` | PR `#7` (`1124035`), `A 28–41`, `D-035` |
| D | Oh 2021 Methods citation in code and writeup (`DEVICE_A_CITATION`: Oh's Device B = Wong A; bundled Oh `fig1c` is Oh Device A); Wong low- vs high-res made the true intra-device control; strain guard (§2.2) and temperature synthesis (§2.4) in `task3_explore.md`; Călugăru IPT-vs-QMC `μ(ν)` cited | `wd §11` (`b96675f`) |
| D | Off-grid parameters taken from the Călugăru table nodes (arXiv 2303.03429, `scripts/build_offgrid_params.py`); six `11.6 K` sweeps at `θ = 1.12/1.14/1.16°`, `ε = 6/8`, packed with `export_hf` into a `92`-cascade library | `D-040`, `wd §12` (`b96675f`) |
| D | Live Task 3 on C's `infer_diagnostics` + B's features (`scripts/task3_live.py` → `docs/d_task3_live.json`, deterministic, `93 s`); `NoFitError` → `unfit` panels, `partial` status; Plots 2–3; `task3_explore` §3–§6 filled; physics/citation polish (`xiao2026` refusal, `μ(ν)` rationale, references); Oh free `r*` drop traced to Powell search noise | `D-041`, `wd §13` (`e3c2d24`, `bc56909`, `be6d449`, `3d27c1e`) |
| D | Final merge of PR `#7`: A's `D-021..D-035` kept byte-identical, D's entries renumbered `D-021..D-026 → D-036..D-041` across D's files; A's Entry 43 (`PARTIAL`) folded into §6 and `D-041` | `wd §14` (`04e60bc`), PR `#8` (`7ae438f`) |
| D + A | `6` off-grid `11.6 K` sweeps (`1.12–1.16°`), `th1.12_xi10_eps8` cross-machine `PARTIAL` (`38/40 ≤ 0.1%`, `ν = 1.70` multistability); matching does not localize Oh `1.13°`; all 4 roles integrated on `main` | PR `#8` (`7ae438f`), `D-040..D-041`, `A 42–43`, `wd §11–§14` |
| A + B | A scripts switched to `infer_diagnostics()` (`A 45`); pre-registered `fig1f` window-centre test (B's extractor `b_window_centres.py`, selftest only before the rule, `B-26`) scored `INCONCLUSIVE` (`n = 1`, edge-cut) | PR `#9` (`acf4075`), PR `#11–#12` (`6e8049c`, `266a3c1`), PR `#14` (`4675e48`), `A 44–46`, `B-25..B-29` |
| A | Stress test beyond hard (`A 47–48`, `320` maps): C holds `≥ 0.95` to `2× hard`, drops to `0.40–1.00` at `3× hard` (`noisy-tip` holds `1.00`; synthetic `r*` reaches `0.63`); corner test (`A 49–50`, `160` maps): `3/44` (`7%`) misses in corner vs `12/15` (`80%`) real (`CORNER NOT REPRODUCED`) | PR `#14` (`4675e48`), `A 47–50` |

### 17 Dec 2026 (Day 3 — What the real-data corner is)

| Owner | Milestone | Source IDs / Merge SHA |
|---|---|---|
| A | Strain or solver (`A 51–52`, `240` maps): neither QMC reference reproduces the corner as defined (`0/120` each, `NEITHER`); post hoc the halves split: unstrained → `1.02 / ε 9 / 0.9`, strained + relaxed → `1.02 / ε 10 / 0.7` (`118/120`) | PR `#17` (`fef3b47`), `A 51–52` |
| A | Strain vs ordering (`A 53–54`, `360` maps): `w0/w1 = 0.7` only with strain + relaxation (`120/120` vs `0/120` unstrained and ordered); IPT lifts `ε ≥ 9` for all three (`120/120`) → `LEAD SHARPENED`; figure script `a_figure_strain.py` | PR `#17` (`fef3b47`), `A 53–54` |
| A | Corner `θ` is mostly grid geometry: the `w0/w1 = 0.7` slice ends at `θ 1.08`, `ε 10`; `0.03–0.06°` residual left open (desk reading, post hoc) | PR `#17` (`fef3b47`), `A 55` |
| A for D | A's controls (`A 47–55`) added to `task3_explore.md` (§2.6 + marked notes) on D's behalf; D's text and verdicts unchanged | PR `#18` (`4ad4d32`) |
| D | Task 3 polish: executive summary + top verdict table in `task3_explore.md`; Task 3 figures tracked under `docs/figures/task3/` (plus `a_strain_signature.png`) so they render on GitHub; A's entries `46–55`, `B-29` and `D-042` folded in; merged `origin/main` (`9b90412`) and aligned the summary and `ε` / `w0/w1` verdict rows with §2.6 / §5.3; gates green (`42` decisions, `55` log entries) | `wd §15` (`5fc77cd`, `2e10d0a`), branch `d/task3-polish` (not yet merged) |

## Dead Ends, Audits & Reversals

| What failed, was disproved, or was reversed | Owner | Replaced / resolved by | Source IDs |
|---|---|---|---|
| `qmc_bias()` inside Task 2 likelihood | A | No QMC masking on Tasks 1–2 | `D-013 → D-017` |
| `nu_rms ≤ 0.02` target & unpaired small-`n` runs (`n ≈ 20–25`) | A | `nu_rms` telemetry only; frozen paired banks (`n ≥ 100`) | `A 5, 7`, `D-016 → D-024, D-026` |
| Reset-anchor coupling amendment in `D-019` | A | Particle-hole symmetry landmark (`17%` resets on integers) | `D-019 → D-023` |
| Gate-only fit & estimating `gamma_tip` (`σ ≤ 0.4` bar failed) | A | Profile over `gamma_tip` (`0.890 → 0.990`) | `A 8–10`, `D-025, D-029 → D-031` |
| Unscreened promotion (`noisy-tip` `1.00 → 0.88`) | A | Standing do-no-harm screen; best-correlation selector | `A 12, 14`, `D-027` |
| A's Task 2 rules (selector, margin, `T = 0` box) | A | C's physics pipeline submitted (`1.000`, +17 exact, emits `σ`) | `D-015, D-030, D-032..D-034 → D-035`; `A 37` |
| `realaxes` "within 4 %" & general tip-gating claim | A | Lever arm biased low `1–10%`; common-mode gating only | `A 19, 21 → A 22, 23` |
| Missing merge check on `678fff3` | A | Exit-0 check recorded explicitly in audit corrections | `A 37 → A 38` |
| "Wong vs Oh = Device A" (`3.6σ` gate failure; C pooling) | A, C, D | Oh `fig1c/1d` is Device A (`1.13°`); Oh `Fig. 1f` = Wong A (`1.06°`) | `A 24`, `C 2`, `ML §Open`, `D-036(4) → A 25`, `wd §11`, `C 9` |
| Same-device `Fig. 1f` tests (dips, then window-centre spacing) | A, B | Both `INCONCLUSIVE`; matched-window `CONDITIONS DOMINATE` answers J2 | `A 26–27, 44, 46`, `B-27, 29 → A 40` |
| `ε` as sample property & "fit quality rises toward 11.6 K" title | A | `ε` shifts with bias window; highest `r*` is at `20 K` | `A 29, 31 → A 38` |
| Low `r*` alone as evidence of theory failure | A | Only `7%` (`3/44`) of `3×`-hard misses hit corner vs `80%` real | `A 47–48 → A 49–50` |
| Argmax band energy, column-density resets & multi-branch resets | B | Viterbi tracking; missing resets left unresolved (`3–23` unstable) | `B-3 → B-4`; `B-14, B-15` |
| Full-window residuals & all-panel "wider windows" claim | B | `±40 mV` residuals (no sign flips); firm on Oh 2021 only | `B-16 → B-17`; `B-18 → B-19, B-29` |
| Uncleaned ablation boxes (`72` raw boxes) | B | Fixed `77` boxes (far branches split by sign, resets `±0.25 ν`) | `B-21 → B-22`, `ML` |
| Uncaveated `fig3a` QMC `r*` & "strain widens windows" | B | *Not like-for-like* caveat; strain + relaxation narrows windows | `B-25 → B-28, B-29` |
| Physics v1 clean-only bank (`β = 500`) & "near-degeneracy" | C | ML cross-check `seed=3001` audit → 3-level warm-broad bank (`β = 250`) | `C 1–2 → ML audit → C 3–4` |
| ML posterior recommended over physics for Task 2 | C | Physics v2 tied ML (`1200/1200`), zero `torch`/weights, on-grid | `ML audit → C 4, D-035` |
| Silent uniform no-fit fallback & `r*`-tempered `β` on real maps | C | `NoFitError` + `infer_diagnostics`; tempering removed (bias ≠ noise) | `ML 7a–7b → C 5, 9`, `D-037(4)`, `D-041` |
| Scattered-pixel & energy-shifted J1 controls; "`5/5` at `±40 mV`" draft slip | C | Same-`E` contiguous controls → null; `only_E_le_10` vs `±40 mV` separated | `C 8`, `ML "energy bands"`, `D-042` |
| Gate calibration passed under `pe["meta"]` (C silently used `9.5 V/ν`; Choi lever arm `6×` off) | D | Twist-stripped `pe["panel_meta"]` contract, asserted in tests | `wd §4`, `D-037` |
| `worklog_d` §4 live C-backend table (old `0.5 V` pins, Zhang twist-note leak) | D | Not carried into Task 3; §3–§6 re-run on `main` via `task3_live.py` | `wd §9, §13`, `D-039 → D-041` |
| `eps_bias_lower_bound = +3` & merged-fragment window widths | D | Bound censored at grid edge (`None`); fragment widths summed | `wd §9`, `D-039` |
| Circular `"supported"` verdicts, `0.5 V` fixed pin & `D-037` Oh `1.08°` | D | Blind verdicts, `0.05 ν` per-panel pins, `w0/w1 = 0.7` slice top note | `wd §4, §9`, `D-037 → D-039` |
| `6 K` solver runs as a temperature test | D | Non-convergent near resets; stopped cleanly (`< 6 K` left open) | `wd §8`, `D-038` |
| Expecting `1.12–1.16°` extension to localize Oh `1.13°` | D, A | Edge-seeking (`1.16°` for `Δr* = +0.003`); independent `θ` via lever arm | `D-040 → D-041`, `A 31, 33` |
| Wong `low_res` `"one window spans 2.8 ν"` note | D | Two windows (`3.1` and `2.5 ν`) corrected in post-merge pass | `wd §13` |

## Role D Documentation & Personal Logs

| Artifact | What it holds | Source IDs |
|---|---|---|
| `docs/worklog_d.md` | Personal append-only log (`§1–§15`): every milestone with the command run and an output excerpt; role summary at the top | `wd §1–§15` |
| `docs/decisions.md` | D's decision entries: QMC bias (`D-036`), real-data fit contract (`D-037`), `6 K` runs (`D-038`), audit fixes (`D-039`), off-grid sweeps (`D-040`), off-grid Oh result + `infer_diagnostics` contract (`D-041`) | `D-036..D-041` |
| `docs/task3_explore.md` | Task 3 writeup: executive summary + verdicts, observable triage (§1), solver bias / strain / `6 K` (§2), blind fits (§3), consistency (§4), feature attribution (§5), off-grid stretch goal (§6), self-audit (§7), references | `wd §10–§15` |
| `docs/d_task3_live.json` | Cached live Task 3 numbers (fits, consistency, QMC matcher, J1, off-grid) behind §3–§6 | `wd §13`, `D-041` |
| `docs/figures/task3/` | `qmc_solver_strain_temp.png` (Plot 1), `ppc_real_vs_ipt.png`, `verdicts_consistency_offgrid.png` | `wd §10, §13, §15` |
| Code & scripts | `src/ch_team/realdata.py`, `tests/test_realdata.py` (`39` tests), `scripts/task3_live.py`, `scripts/task3_figures.py`, `scripts/check_6k_runs.py`, `scripts/build_offgrid_params.py` | `wd §3–§13` |

## Known Open Caveats Across Deliverables

- **Real-data `*_sigma` untrusted:** Synthetic Task 2 uncertainty calibration does not cover solver/model bias (`D-037(4)`, `C 5`, `wd §6`).
- **Off-grid & real-data lever-arm limits:** Matching does not localize Oh `1.13°` (`D-041`), `c_nl` is unidentifiable on real maps (`A 20`), and `realaxes` lever arms are biased low by `1–10%` (`A 22`).
- **Low-`T` ordering & Task 1 scope:** Symmetric IPT cannot test `< 6 K` ordered phases (`D-038`, `wd §8`); Task 1's "wider real windows" finding is firm on Oh 2021 only (`B-19`, `B-29`).

## Cross-Log Reading Notes

- **Renumbered decision IDs:** Append-only logs keep original IDs at commit time: `A 19` cites `D-021` (now **D-036**), and `C 5–7` cite `D-024` (now **D-039**).
- **`main` commit & `fig3a` QMC references:** C's matcher landed on `main` via PR `#1` (`fb7ade4`; `A 45` notes `1124035` as the state A switched on). For `wong2020/fig3a` strained QMC vs IPT, `docs/task1_compare.md:116` quotes `0.636 vs 0.510` (refit axes) while `docs/task3_explore.md:566` quotes `0.626 vs 0.507` (fixed IPT axes); both carry the *not like-for-like* caveat.
- **J1 energy-band metrics:** `C 6` reports `Δθ = 0.00` on `4/5` panels under `only_E_gt_10`, whereas `ML` / `D-042` count exact top-1 cascade matches (`3/5`); both confirm `|E| <= 10 mV` flips `5/5`.
- **Untraced `D-035` exact count & `uv` fallback:** `D-035`'s `238/240 near (227/240 exact)` A-vs-C count matches comparing `submissions/archive/a_test_v1_margin.csv` vs `submissions/submission.csv` (verified against git artifacts on `main`), though it has no earlier standalone log entry. If `brew install uv` stalls in `setup.sh`, install `uv` via `python3 -m pip install --user uv` (`B-1`).
