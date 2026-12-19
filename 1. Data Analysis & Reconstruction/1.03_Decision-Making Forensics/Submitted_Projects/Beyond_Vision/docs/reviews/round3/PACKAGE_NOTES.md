## What this package is for

The separate review required before any LOCKED label is read (D-012, D-036), and a record of how the conditions of review round 2 were met. It contains the whole committed repository: code, tests, the approved `gpt2` transfer protocol, the freeze record, the `gpt2` DEV results, the draft final-evaluation protocol with its scripts, preview record and label-free dry run, figures and all logs. Raw data are not included.

Order of the commits that matter (`git log` in the manifest):

1. `51d880c` P0 corrections of round 2, approved transfer protocol, responses R2-01 … R2-12.
2. `951935f` preview and power simulation refreshed at that code state.
3. `9deb1fe` **the freeze record** of the `gpt0`/`gpt1` models. No `gpt2` label had been read.
4. `2200a41` the `gpt2` DEV transfer result — one run; console output and access log committed with it.
5. `04f7320` `gpt2`'s own model.
6. `b491dfb` final-evaluation protocol draft, scripts, preview, dry run.
7. the commit this package is built from: explanation-model summary, figures, README, round-3 notes.

A ZIP cannot prove commit order or a clean tree; those statements can be checked only against the repository.

## Reproducing

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python -m pytest -q
```

The eleven organiser files go in `data/`. All commands run from the project root. Scripts added since the round-2 package:

| Command | Result file | Log entry | Notes |
|---|---|---|---|
| `.venv/bin/python scripts/run_feature_probe.py` | `reports/feature_probe_synthetic.json`, `reports/figures/feature_probe.png` | E-022 | Label-free |
| `.venv/bin/python scripts/run_optimizer_checks.py` | `reports/optimizer_checks_dev.json` | E-023 | DEV, `gpt0` + `gpt1`; about 2 min |
| `.venv/bin/python scripts/freeze_gpt01.py` | `reports/gpt01_freeze_preview.json` | E-024 | Preview. `--freeze` was run once (commit `9deb1fe`) and refuses to run again |
| `.venv/bin/python scripts/run_gpt2_transfer.py --power` | `reports/gpt2_transfer_power.json` | E-024 | Label-free |
| `.venv/bin/python scripts/run_gpt2_transfer.py` | `reports/gpt2_transfer_dev.json` | E-025 | **Was run once; refuses to run again** while the result exists. To re-derive the numbers, delete nothing: read the result file, or apply the frozen models in a scratch copy |
| `.venv/bin/python scripts/run_gpt2_own.py` | `reports/gpt2_own_dev.json` | E-026 | Reads `gpt2` DEV labels (logged); about 2 min |
| `.venv/bin/python scripts/freeze_final.py` | `reports/final_eval_preview.json` | E-027 | Preview only. **`--freeze` has not been run and must not be before approval** |
| `.venv/bin/python scripts/run_locked_eval.py --dry-run` | `reports/locked_eval_dryrun.json` | E-027 | Label-free; simulated choices. **Without `--dry-run` it exits: no final record exists** |
| `.venv/bin/python scripts/run_explanation_models.py` | `reports/explanation_models_dev.json` | E-028 | About 3 min |
| `.venv/bin/python scripts/make_figures.py` | `reports/figures/*.png` | — | Seven figures; two read DEV choices for markers |

The scripts of the round-2 package are unchanged except `make_figures.py` and `make_review_package.py`. Result files written before this round were not regenerated; they predate the optimiser tally and therefore have no `optimizer` field.

Scripts that read `gpt2` DEV labels append a line to `reports/label_access_log.jsonl` each time they run, so rerunning them leaves the working tree modified. That is intended.

## Seeds

As in round 2 (base seed `20261215`), plus:

| Use | Generator |
|---|---|
| Optimiser checks, random starts | `default_rng([seed, 61])` |
| `gpt2` power simulation | `default_rng([seed, 51])` (unchanged) |
| LOCKED dry run, simulated choices | `default_rng([seed, 71])` |
| Bootstrap intervals in the transfer and final tables | `default_rng(seed)`, 10,000 draws (1,000 inside the simulations) |

## Data split and protected labels

| Partition | Labels read? | Guard |
|---|---|---|
| Set A (`gpt0`, `gpt1`, `sim0`–`sim6`), steps 0–69 (**DEV**) | Yes — all modelling | none needed |
| Set B (`gpt2`), steps 0–69 (**DEV**) | **Yes, since commit `9deb1fe`**: first by the single transfer run, then by `gpt2`'s own modelling. Every read is in `reports/label_access_log.jsonl` (listed in the manifest) | valid sealed record `reports/frozen/gpt01_content_models.json` |
| Set A and set B, steps 70–99 (**LOCKED**) | **No value has been read, extracted or used.** See the two qualifications below | valid sealed record `configs/final_eval_frozen.json` — **does not exist** |

Qualifications, stated because earlier reports said "never read" without them:

- **Schema-level exposure.** Until the round-2 fix (commit `51d880c`), `dmf.io.load_trace` range-checked `selected_candidate` at all 100 steps of a trace whenever candidates or DEV labels were loaded: a pass/fail check with no output. No selection value of a protected step was extracted or used. Together with the day-1 exposures (index histogram, first eight positions, the notebook's baseline on `sim3`, two boolean checks) this is listed in `docs/DATA_AUDIT.md` §0.
- **Unpickling loads whole records.** Reading a trace file materialises every field in memory. The guard controls which values project code looks at — only the requested steps, only through `load_choices`. It is logical protection, not cryptographic isolation, and a consistent record can be written by anyone who can write files. The audit trail is the git history.
- The negative-index hole found by the reviewer (`load_choices(trace, [-1])` returning step 99) was never exercised: no call in the repository passed a negative step.
- `scripts/audit_data.py` predates the guard and uses its own loader; its label-dependent diagnostics are restricted to set-A steps 0–69.
- Candidate patches and coordinates of all 200 choice problems, LOCKED included, are used label-free: features, proximity, the recovery benchmark, the stored LOCKED predictions in the preview record, and the dry run.
- No file in the package contains a per-step selection of a LOCKED step. `reports/figures/utility_maps_dev.png` shows where each GPT trace chose on DEV.

## Known issues

1. **Nothing here is held-out evidence.** All results are DEV. The LOCKED batch has not been run.
2. **`gpt1` model vs `gpt2` (E-025).** The pre-fixed reading is "negative alignment" for the predeclared primary model (−0.096, adjusted interval [−0.184, −0.009]); under the raw representation the same contrast is positive (+0.083 [0.026, 0.141]). The sign is representation-dependent. The `gpt0` result (−0.33) is not.
3. **`gpt2` explanation model.** Which edge feature leads depends on the view (`grad_mean` by bootstrap, `lap_var` by drop-one and alone); statements are at family level. Several display coefficients have very wide bootstrap intervals (`std` −0.93 [−3.65, −0.33]).
4. **Automatic selection is not always best.** For `gpt2`, selected − display = −0.034 [−0.058, −0.014]. The prediction model stays the selected one, as fixed.
5. **Scaled pooling model** is start- and anchor-dependent (E-023); its rows in E-013 and E-020 A are one local optimum. Conclusion unchanged under both anchors; quoted only as a limited comparator.
6. **`ridge_dark` / `stripe_peak` wording.** Earlier log entries and the first four figures' captions were written before D-038. The log has a corrections section; `coefficients_gpt01_dev.png` and `leading_feature_dev.png` keep the feature names and make no claim about dark lines, but predate the explanation/prediction split (they show raw models for both traces).
7. **Power on LOCKED (E-027).** `gpt0_ridge_dark_ablation` has 33 % power in the best case. The dry run's first scenario overstates power generally.
8. **Access-log detail.** A log line's `git_uncommitted` field is computed after the log file has been opened, so the first line lists the log file itself. The result files' own `run` metadata were computed beforehand and show a clean tree.
9. **Freeze-record verification after the fact.** `protocol.verify(..., strict=True)` on the `gpt0`/`gpt1` record still passes at this commit because none of the eleven hashed code files, the configuration or the protocol document has changed since; new code went into new files (`src/dmf/final.py`, new scripts). A later change to any hashed file will make the strict check fail by design; the non-strict check, which is what reading `gpt2` labels needs, does not depend on code hashes.
10. **Carried over from round 2:** DEV intervals are conditional on folds and fitted models; the representation menu, comparator set and feature library were chosen with DEV in view; recovery-benchmark scenarios are self-consistency checks; single implementation of features and of the patch-to-image reconstruction; session-scratch entries E-005, E-008, E-009, E-010 have no committed code; `docs/DATA_AUDIT.md` header lists the day-1 environment.
11. **Not done, by scope (D-036):** chronological inner tuning for the history model; a top-two-gap plot for sim1; any `gpt2` drift or history analysis; `gpt2` under raw + display leading-feature analysis.
12. **No notebook, abstract or video yet.** README is a first version.

## Unfinished tasks

- Review round 3 of the final-evaluation protocol; the lead's approving decision.
- `scripts/freeze_final.py --freeze --decision D-NNN` → commit → `scripts/run_locked_eval.py` once → commit. Planned for 17 December by 12:00 CET.
- Reproducible notebook, 1–2 page abstract, 2-minute video, final README. Submission by 17 December 22:00 CET (internal deadline).
