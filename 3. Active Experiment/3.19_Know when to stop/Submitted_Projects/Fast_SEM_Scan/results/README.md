# Results

## Experiment codes

| Code | What | Status |
|---|---|---|
| E1, E2 (E10 = E1 over three seeds) | Single views; fusion of views | Preregistered |
| E3, E4 | Fitted error check; preregistered stop rule | Preregistered; failed on 2 of 3 runs |
| D1, D2 | BSE-only order; refitted per seed | Deviations; D2 failed |
| E6, E7 | Errors by phase and near edges; dwell rescue | Preregistered analyses |
| E8, E9, E11 | Fitted check on three models; extrapolation guard; spread rule | Post hoc |
| **E12** | **The rule presented here** | Post hoc; swept from 1 to 4 points |
| E13 | Dwell simulation | Failed validation |
| E14 | Limits from training specimens only | Post hoc |
| E15, E16, E17 | Retrained: extra images; painted shells; both | Post hoc |
| E18 | Partial slow rescan | Post hoc; missed its bar |
| E19 | New metal, blind labels | Run once, 17 Dec: passed the marks fixed in advance |
| E20 | Field-sampling error bar | Failed validation |
| E21 | Carbide counted two ways | Descriptive |
| E22 | A person marks 100 dots | Ready, not marked |
| E23 | The same rule and limit on freshly trained models | Choices pushed before training; fails (3 wrong accepts) |
| P2 | Other microscopes as a test set | Proposal, used |

## Folders

Small tables and figures only; probability maps, checkpoints and raw data are not in the repository.

- `e1/`: E1, single views, seed 0. `e1_seeds012/` and `e10/` are the same E1 run over seeds 0-2 (identical files, kept because both paths are cited in the logs).
- `e2/`: E2, fusion of two or more views.
- `e3/`: E3, the reliability check (four states, three seeds).
- `e4/`: E4, the preregistered stop rule. `e4_bse_low_bse_high/`: the BSE-only arm (deviation D1 in PREREGISTRATION.md).
- `e4_figures/`: error against raw beam (dwell × pixels, relative to the fast scan) for both stop-rule orders.
- `e3_seed1/`, `e3_seed2/`, `e4_seed1/`, `e4_seed1_bse_low_bse_high/`, `e4_seed2/`, `e4_seed2_bse_low_bse_high/`: D2, the matched-seed replication of E3 and E4 (risk models refitted on the inner models of seeds 1 and 2).
- `e9_guard/`: E9 (post hoc), the extrapolation guard on the stop rule.
- `verify/`: an independent re-implementation of E3 and E4 (primary and D2) that imports nothing from `src/ours/`; every check passes.
- `e8_ensemble/`, `e8b_fixed/`, `e8_ensemble_pairs/`, `e8b_fixed_pairs/`: E8 and E8b, the seed ensemble with a fitted check, and their two-seed versions (code: `src/ours/ensemble.py`).
- `e11_seed_spread_rule/`: E11 (post hoc), the seed-spread rule with nothing fitted, tested on the other-microscope images.
- `e12_seed_agreement_rule/`: E12 (post hoc), a two-step stop rule with nothing fitted: accept when the three trainings' fractions agree within τ (range), otherwise take the slow BSE and accept the fused estimate if they then agree, else abstain; τ swept from 1 to 4 pp on the inner rows, the other-microscope images and the 12 fields (code: `scripts/e12_seed_agreement_rule.py`; `verify.md` is an independent recomputation of the 12-field numbers by `scripts/e12_verify.py`).
- `e14_training_thresholds/`: E14 (post hoc), error against coverage with thresholds chosen on the training specimens only.
- `e15_extra_images/` (start here: `summary.md`, `extra_images.csv`), `e15_e1/`, `e15_other_sem/`, `e15_e12/`: E15 (post hoc), the nine outer models retrained with extra Helios G4 PFIB and Zeiss Gemini images (BSE and SE, 10 kV) of each fold's training specimens, never a view of the held-out specimen and never VEGA3; then the single-view table, the other-microscope evaluation and E12 rerun, each next to the starter-only numbers, which stay the headline (code: `scripts/e15_*.py`; choices: `logs/e15_choices_before_run.md`; `e15_e12/check.md` is a separate pandas recomputation of the E12 headline).
- `report_tables/`: per-specimen results, wrong stops over all fields and over accepted ones, exhaustive random upgrades at equal beam (D1, D2, E9, E12), and the file IDs used.
- `cards/confident_errors/`: the two D2 wrong accepts of AsCast_Detail_Nital (cards, overlays, decision log).
- `e6/`, `e6_bands/`: E6, false carbide by true phase, and error near label edges at several band widths.
- `e7/`: E7, dwell rescue analysis.
- `cards/`: one card per region and run from the measure tool (`src/ours/measure.py`); `cards/INDEX.md` lists them.
- `inner_check/`: cross-fitted errors of the inner models on the training specimens.
- `public/`, `public_otsu/`: the starter's baselines.
- `figures/`, `human_review/`, `boundary/`: figures and diagnostics.
- `other_sem/`: robustness check on three other SEMs (same fields re-imaged; see `logs/proposed_deviations.md`, P2).
- `data_checks/`: data and label-alignment checks run before training.

Each run's `summary.json` records the sha256 of the code it used. The `src/ours/` files committed in `6615a7b` match the E3 and E4 runs exactly; since then only `card.py` (region cards, not used by E3 or E4) has changed, so its recorded hash refers to that commit. `evaluate.py` gained the E3 and E4 code after E1 and E2 were run, so the E1 and E2 hashes refer to earlier versions of that file that were never committed; `fuse.py` is unchanged since E2.

Added 16 Dec (post hoc unless noted; each folder has its own `summary.md`, and the choices are in `logs/`):

- `figures/headline_v2.png` and `figures/error_cost_coverage.png`: the two README figures (`scripts/fig_headline_v2.py`, `scripts/fig_error_cost_coverage.py`); the `*_numbers.csv` next to them hold the totals they plot.
- `e16_shells/`: E16, outer models trained with lighter carbide shells painted inside the labels. `e17_combined/`: E17, extra images and painted shells together.
- `e18_rescan/`: E18, a partial slow rescan (pilot on the inner rows, then the 12 fields).
- `e19_new_metal/`: E19, the blind test on new metal: five of eight images labelled; run once on 17 Dec, verdict "transfers" (start here: `summary.md`). `labels/`: the hand labels (grey PNG: 0 none, 1 carbide, 2 shell, 3 unsure), same files as hashed in `logs/e19_labels_sha256.txt`.
- `e20_field_sampling/`: E20, a field-sampling error bar; failed its validation.
- `e21_count_both_ways/`: E21, the carbide fraction with and without the dark edge band and the light shell (descriptive).
- `e22_dot_check/`: E22, the dot grid for the 8 images the rule left unanswered (not marked).
- `e23_fresh_models/`: E23, the rule on nine freshly trained models (start here: `summary.md`; `averages.md` for the means over 20 trios).
- `cards/agreement/`: cards of the one-field tool with its default rule (E12).
- `loop/`: the rule as a closed loop on replayed scans (`src/ours/loop.py`): logs and stills.
