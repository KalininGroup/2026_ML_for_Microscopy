## This snapshot and the first package

`BeyondVision_Review_Round2.zip` was built from commit `22ae664` (manifest: `docs/reviews/round2/REVIEW_PACKAGE_MANIFEST.md`). This file describes the later snapshot `BeyondVision_Review_Round2_update1.zip`, which contains everything in the first package plus the work done afterwards: experiments E-018 … E-021, decisions D-030 … D-032, the `gpt2` transfer protocol draft, stored-model code, four figures, and four more tests. Nothing in the first package was withdrawn; three of its statements are corrected in `docs/EXPERIMENT_LOG.md` ("Corrections to earlier readings").

## Reproducing the experiments

Raw data are not in the package. Place the eleven official files in `data/` (the reviewer already has them from round 1); `scripts/audit_data.py` checks their SHA-256 values against `reports/data_audit_summary.json`.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python -m pytest -q
```

All commands are run from the project root. Every script reads `configs/dev_experiments.json` and writes one JSON file with that config embedded.

| Command | Result file | Experiment-log entry | What it does |
|---|---|---|---|
| `.venv/bin/python scripts/audit_data.py` | `reports/data_audit_summary.json` | E-001 … E-007, E-012 | Inventory, schema, candidate-set structure, patch-to-image mapping, proximity of evaluation to training candidates |
| `.venv/bin/python scripts/run_scan.py` | `reports/scan_dev.json` | E-015 | Single-rule scan with a max-statistic null (5,000 random-label scans) |
| `.venv/bin/python scripts/run_pooling.py` | `reports/pooling_gpt01_dev.json` | E-013 | `gpt0`/`gpt1`: shared, scaled, partial, independent models on identical folds |
| `.venv/bin/python scripts/run_per_trace.py` | `reports/per_trace_dev.json` | E-014 | Per-trace nested CV; coefficient bootstrap, family ablations and comparators for the GPT traces |
| `.venv/bin/python scripts/run_history_drift.py` | `reports/history_drift_dev.json` | E-016 | History terms (rolling origin) and content × time interactions (nested CV) |
| `.venv/bin/python scripts/run_recovery.py` | `reports/recovery_benchmark.json` | E-017, E-017a | Planted-objective recovery, 30 replicates per scenario; design in `docs/RECOVERY_BENCHMARK.md` |
| `.venv/bin/python scripts/run_representation.py` | `reports/representation_dev.json` | E-020 | D-026: (A) pooling comparison under each fixed representation; (B) per-trace prediction with the representation chosen by inner CV. About 6 min |
| `.venv/bin/python scripts/run_leading_feature.py` | `reports/leading_feature_dev.json` | E-019 | Leading feature on the real GPT traces: bootstrap leader frequency, leave-one-out, single features. About 14 min |
| `.venv/bin/python scripts/run_drift_diagnostics.py` | `reports/drift_diagnostics_dev.json` | E-018 | Causes of the sim1 "drift" gain: penalty grid, fold seeds, time-permutation placebo, stationary agents. About 20 min on 6 cores |
| `.venv/bin/python scripts/run_drift_deterministic.py` | `reports/drift_deterministic_rules.json` | E-018 | Exact deterministic rules on both candidate collections; label-free |
| `.venv/bin/python scripts/freeze_gpt01.py` | `reports/gpt01_freeze_preview.json` | E-021 | **Preview only** — what would be frozen. Unlocks nothing. `--freeze` has not been run |
| `.venv/bin/python scripts/run_gpt2_transfer.py --power` | `reports/gpt2_transfer_power.json` | E-021 | Label-free power simulation for the `gpt2` evaluation. Without `--power` the script refuses to run |
| `.venv/bin/python scripts/make_figures.py` | `reports/figures/*.png` | — | Four figures from the result files |
| `.venv/bin/python docs/reviews/round1/reviewer_dev_check.py .` | prints only | E-011 | The reviewer's own round-1 script, unmodified |

## Seeds

One base seed, `20261215` (`configs/dev_experiments.json`), from which every stream is derived:

| Use | Generator |
|---|---|
| Outer folds of nested CV, repeat `r` | `default_rng([seed, r])` |
| Inner (tuning) folds of nested CV, repeat `r` | `default_rng([seed, r, 1])` |
| Tuning folds when fitting on all DEV steps | `default_rng([seed, 99])` |
| Coefficient bootstrap: resampled steps | `default_rng([seed, 7])`; refit `b` tunes with `default_rng([seed + b, 99])` |
| Bootstrap interval of a paired difference | `default_rng(seed)`, 10,000 draws |
| Rule-scan null | `default_rng(seed)`, 5,000 draws |
| Rolling origin, tuning inside steps `< s` | `default_rng([seed, s])` |
| Recovery benchmark, simulated choices | `default_rng([seed, 2024])` |
| Drift diagnostics: fold seeds | `seed + 1000 + i`, i = 0 … 19 |
| Drift diagnostics: time permutations; stationary agents | `default_rng([seed, 31, trace])`; `default_rng([seed, 41, trace])` |
| `gpt2` power simulation | `default_rng([seed, 51])` |

## Data split and protected labels

| Partition | Labels read so far? | Guard |
|---|---|---|
| Set A (`gpt0`, `gpt1`, `sim0`–`sim6`), steps 0–69 (**DEV**) | Yes — all modelling to date | none needed |
| Set A, steps 70–99 (**LOCKED**) | **No**, apart from the disclosed exposures below | `dataset.load_choices` raises until `configs/final_eval_frozen.json` exists |
| Set B (`gpt2`), steps 0–69 | **No**, apart from the disclosed exposures below | `dataset.load_choices` raises until `reports/frozen/gpt01_content_models.json` exists |
| Set B (`gpt2`), steps 70–99 (**LOCKED**) | **No**, apart from the disclosed exposures below | both guards |

- Neither freeze file exists (checked by the build script; see "Protected-label checks" above). The lead has ruled that they are not to be created until the reviewer has completed round 2 and the `gpt2` transfer protocol is confirmed (D-029).
- **Disclosed exposures** (`docs/DATA_AUDIT.md` §0), all from the day-1 schema dump before the split was fixed: a histogram of the selected index and the first eight selected positions over all steps and traces; the notebook's published mean-intensity baseline reproduced on `sim3` over 100 steps; two consistency checks over all steps that output only booleans. None relates a selection to a patch property.
- `scripts/audit_data.py` predates `dmf.dataset` and reads the pickles with its own allow-list loader, not through `load_choices`. Its label-dependent diagnostics are restricted to set-A steps 0–69; its two all-step checks output booleans only. It is the one script in the package that is not behind the code guard.
- Candidate patches and coordinates of all 200 choice problems, LOCKED and `gpt2` included, are used label-free (features, proximity, and as stimuli in the recovery benchmark).
- No file in the package contains a per-step selection for a LOCKED step or for `gpt2`.
- `reports/gpt01_freeze_preview.json` is **not** the freeze file. It holds `gpt0`/`gpt1` coefficients fitted on set-A DEV and is ignored by the guard. `scripts/freeze_gpt01.py --freeze` and `scripts/run_gpt2_transfer.py` (without `--power`) have never been run; the latter exits immediately while the freeze file is absent.
- `reports/gpt2_transfer_power.json` and `reports/drift_deterministic_rules.json` use set-B DEV candidate patches with simulated or rule-generated choices. No `gpt2` label is involved.

## Known issues

1. **D-024 is not an approved rule (D-027), and its stated cause was wrong.** E-018: the sim1 "drift" gain is stable across 20 fold seeds, survives a wider penalty grid, is not reproduced by shuffled time (p = 0.005), and comes from four decisions; the same rule on set B shows nothing. Read as misspecification plus a few influential decisions. Whether the set-A candidate sequence has temporal structure of its own is untested. D-032 is a proposal, not an approved standard.
2. **Intervals of paired DEV differences** resample steps and hold folds and fitted models fixed. E-018 finds them close to nominal for stationary logit agents (5/180 above 0) but unreliable when a few decisions dominate, as for near-deterministic agents.
3. **Representation (E-020).** The menu of three representations was fixed after the display comparator had been seen on DEV, so the optimised numbers remain optimistic in that respect. For `gpt1` the selected representation is unstable (display 14, both 11 of 25 folds). For `gpt0` the 22-feature model is always selected although its gain over raw has an interval including 0, and it blurs the leading feature (95 % → 68 %).
4. **Recovery benchmark.** The `gpt*`-like scenarios are built from coefficients fitted to GPT DEV labels and are self-consistency checks; the two hand-written scenarios were designed after DEV results were known. The first milestone report read the 20 % top-feature rate for the `gpt1`-like scenario as a sample-size limit; the planted objective has near-tied coefficients (ratio 1.04), which is the larger part of the explanation (E-017a).
5. **Leading-feature evidence (E-019)** uses the same 70 decisions as E-014; its three views are not independent of each other.
6. **`gpt2` protocol** is a draft (D-031). Its power simulation is a best case: the simulated agent is the scored model.
7. **Comparator set** (distinctiveness, list position, display features) was chosen after DEV had been looked at (E-014).
8. **Single implementation.** The feature library and the patch-to-image reconstruction have each been implemented once.
9. **Session-scratch results** E-005, E-008, E-009, E-010 have no committed code. E-009 and E-008 are superseded; E-008's off-stimulus observation must not be quoted.
10. **`docs/DATA_AUDIT.md` header** lists the environment of the day-1 audit (numpy 2.4.4, scipy 1.17.1), which differs from the project environment listed in this manifest. The audit was rerun in the project environment with identical output.
11. **Result files written by `experiment.save_result`** all carry `"partition": "DEV (steps 0-69)"`. For the recovery benchmark, the power simulation and the deterministic-rule check the choices are simulated or rule-generated; the accurate description is in each file's own fields (`design`, `label_free`).
12. **`scripts/run_drift_diagnostics.py`** buffers its output until it exits and takes about 20 minutes; `--workers` sets the process count.
13. **Figures** are first versions built from DEV and benchmark results. No README and no notebook yet.

## Unfinished tasks

- Review round 2; confirmation of `docs/GPT2_TRANSFER_PROTOCOL.md` (D-029, D-031); decision on D-032.
- Which model is the frozen *interpretable* model for each trace (selected vs. raw; supplementary prompt 11).
- Freeze of the `gpt0`/`gpt1` models → `gpt2` zero-shot on set-B DEV → `gpt2`'s own model.
- `configs/final_eval_frozen.json`; the single LOCKED batch.
- Content-utility maps and decision sheets; README; abstract; video.
