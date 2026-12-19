# Documentation Index

## Deliverable Writeups
- [`task1_compare.md`](task1_compare.md) — Role B: experiment vs. theory cascade features (`B-01..B-29`).
- [`task3_explore.md`](task3_explore.md) — Role D (integrating A/B/C/D): real STM/QTM sample analysis, QMC vs. IPT bias, off-grid sweeps, and Task 3 judging criteria (J1–J4).

## Unified Timeline & Shared Decisions
- [`CHRONOLOGY.md`](CHRONOLOGY.md) — Cross-team chronological synthesis of milestones, audits, dead ends, and reversals (entry-date & PR-SHA anchored).
- [`decisions.md`](decisions.md) — Append-only decision log (`D-001..D-042`), enforced by `scripts/decisions_gate.py`.

## Append-Only Per-Owner Lab Logs
- [`log_c_ml.md`](log_c_ml.md) — Owner A (Samuel): axis fit, gate calibration, same-device tests, stress & corner controls (entries `1–55`, gated by `scripts/log_gate.py`).
- [`log_b_features.md`](log_b_features.md) — Owner B (Joel): feature extraction, cleaning, residuals, ablation boxes, `fig1f` centre extraction (`B-1..B-29`).
- [`log_c_physics.md`](log_c_physics.md) — Owner C (Michael): Task 2 physics matcher, warm-broad bank, validation vs. ML, J1 & QMC strain ablations, rejected `r*`-tempering (`Entries 1–9`).
- [`worklog_d.md`](worklog_d.md) — Owner D (Awab): `qmc_bias()`, `tbg-ipt` solver validation & `6 K` runs, `1.12–1.16°` sweeps, real-data integration (`§§1–14`).
- Read-only cross-check branch `c/ml-posterior` (`docs/log_ml_posterior.md`, `scripts/c_tempering_study.py`): ML posterior model, Day 1 physics audit, and standalone tempering study.

## Result Tables (`docs/` & `results/`)
- [`../results/real_samples_a.csv`](../results/real_samples_a.csv) — Owner A per-sample real-panel table (full and `±40 mV` windows).
- [`b_fit_residuals.csv`](b_fit_residuals.csv), [`b_fit_residuals_40mV.csv`](b_fit_residuals_40mV.csv), [`b_ablation_boxes.csv`](b_ablation_boxes.csv) — Owner B residual tables and raw ablation boxes.
- [`c_real_matches.csv`](c_real_matches.csv), [`c_real_matches_40mV.csv`](c_real_matches_40mV.csv), [`c_j1_ablation.csv`](c_j1_ablation.csv), [`c_b_box_ablation.csv`](c_b_box_ablation.csv), [`c_qmc_strain_j1.csv`](c_qmc_strain_j1.csv) — Owner C real matches, J1 energy/B-box ablations, and strained-QMC ablation.
- [`d_task3_live.json`](d_task3_live.json) — Owner D structured Task 3 live output bundle.

## Reference & Historical Snapshots
- [`prior_art.md`](prior_art.md) — Literature survey guiding the nuisance and IPT-bias strategies.
- [`REPRODUCE_A.md`](REPRODUCE_A.md) — Commands to reproduce Owner A's real-data entries.
- [`HANDOFF.md`](HANDOFF.md) — Historical Day 1 snapshot for module A (kept intact for script/log cross-references; superseded by `D-035` and current `main`).
