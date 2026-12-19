# `gpt2` zero-shot transfer protocol

- **Status:** APPROVED, version 1.0 (2026-12-15). Approved by the project lead after review round 2 (D-034), with the revisions of reviewer point R2-09. The draft that was reviewed is kept unchanged in `docs/archive/GPT2_TRANSFER_PROTOCOL_draft_2026-12-15.md`.
- **Implements:** D-013 (sequence), D-026 (representation), D-033 (roles), D-034 (scores and readings), D-036 (authorisation).
- **Code:** `scripts/freeze_gpt01.py`, `scripts/run_gpt2_transfer.py`, `src/dmf/protocol.py`. The SHA-256 of this document is written into the freeze record; the evaluation refuses to run if the document has changed since.
- **Scope:** `gpt2` DEV steps only. No LOCKED label is involved; the final evaluation has its own protocol and its own review.

## 1. Question

`gpt2` is the only GPT trace recorded on its own candidate sets (set B). Do the reward functions learned from `gpt0` and `gpt1` on set A rank the candidates that `gpt2` chose above the ones it did not choose?

This is a test on **the same image, independently drawn candidate sets, a separate run**. It is not a test on new image content: 95 % of set-B DEV candidates lie within 5 px of a set-A DEV candidate (E-012).

## 2. What is frozen before any `gpt2` label is read

`scripts/freeze_gpt01.py --freeze` writes `reports/frozen/gpt01_content_models.json`, which is committed at once. It refuses to run unless the git working tree is clean and the raw data match the audited SHA-256 values. The record holds, for models fitted on the 70 set-A DEV steps only:

| Key | Model |
|---|---|
| `gpt0/raw`, `gpt0/display`, `gpt0/both` | `gpt0`'s content model under each fixed representation |
| `gpt1/raw`, `gpt1/display`, `gpt1/both` | the same for `gpt1` |
| `gpt0/selected`, `gpt1/selected` | pointer to the representation chosen for that trace by 4-fold step-grouped CV (D-026 B) |
| `shared/raw`, `shared/display`, `shared/both` | one coefficient vector fitted to `gpt0` and `gpt1` together |

For each model: feature columns in order, standardiser mean and scale (from set-A DEV candidates), ridge penalty, coefficients. The record also holds the roles below, the full configuration, the optimiser status of every fit, the git commit, and SHA-256 values of the configuration file, this document, every file in `src/dmf/`, the two scripts, and the eleven raw data files. It carries a seal (SHA-256 of its own content).

**Roles, fixed in the record:**

| Role | Models | Use |
|---|---|---|
| Primary transfer sources | `gpt0/selected`, `gpt1/selected` | The three family statements of §4 and the readings of §6 |
| Fixed-representation sensitivity | `gpt0/<rep>` vs `gpt1/<rep>` for raw, display, both | Rank and log-score contrasts, reported next to the primary result |
| Explanation models | `gpt0/raw`, `gpt1/display` (D-033) | Their transfer rows are part of the sensitivity table; they are not a second primary analysis |
| Descriptive | `shared/<rep>` | Reported, no reading attached |

The reviewed preview selected the representation `both` for both traces (`gpt0`: λ = 1; `gpt1`: λ = 10), so the two primary models are representation-matched. The freeze script refuses to write a record in which either trace selects anything else; the protocol would then have to be amended and the power simulation rerun *before* freezing. Roles are never changed after a label is read.

**What unlocks the labels.** Not the existence of the file. `dmf.dataset.load_choices` requires a record with the expected schema and status, a named authorising decision, an intact seal, consistent models and roles, and a matching hash of the `gpt2` data file. Applying the record (`scripts/run_gpt2_transfer.py`) additionally requires every listed code, configuration and protocol file and every data file to be unchanged, and it takes the configuration from the record, not from disk. This is a logical safeguard against premature or accidental use, not cryptographic isolation: unpickling a trace file necessarily loads its records into memory; project code reads selection fields only through `load_choices`, only for the requested steps, and logs every protected read in `reports/label_access_log.jsonl`.

## 3. Evaluation set

The 70 set-B DEV steps (0–69) of `gpt2`. Steps 70–99 of set B stay LOCKED. Set-B candidate patches are used label-free, as they already are elsewhere.

## 4. Scores

Nothing is fitted. Each frozen model is applied as stored. Ranks are tie-averaged (`scipy.stats.rankdata`), in the evaluation and in the power simulation alike; the features produce no exact ties on these candidate sets.

| Score | Role | Note |
|---|---|---|
| **Mean normalised rank of the chosen candidate − 0.5** | **Primary for the transfer study** | 0 when the model's ordering is unrelated to `gpt2`'s choices, positive when it ranks them higher, negative when lower. Independent of the model's confidence |
| Paired rank difference, `gpt0` model − `gpt1` model | Primary contrast | Same steps, same choices |
| Mean log score − log(1/20) | Reported | A proper score of the probabilities. Under choices unrelated to the model its expectation is *below* 0 for any non-uniform model (by the size of the KL divergence from uniform); that is a correct property of the score, and the reason it cannot be read against 0 as a measure of alignment |
| Top-1 (hits out of 70, Wilson interval), top-3 | Reported | Top-1 remains the challenge's accuracy measure for the prediction task; chance is 5 % and 15 % |
| Model-implied top-1 | Reported | Calibration check against observed top-1 |

**One pre-specified family of three statements:** alignment of the `gpt0` model, alignment of the `gpt1` model, and the paired rank contrast between them. Each is reported with its nominal 95 % bootstrap interval (10,000 resamples of the 70 steps) and with a Bonferroni-adjusted interval (level 1 − 0.05/3 = 98.33 %). **The readings of §6 use the adjusted intervals.** The intervals are conditional on the frozen models.

Sensitivity, with nominal intervals and no reading attached: rank and log-score contrasts `gpt0` − `gpt1` under each fixed representation; all per-model rows, including the shared models.

## 5. What 70 decisions can show — simulated before reading any label

`scripts/run_gpt2_transfer.py --power` applies the preview models to the real set-B DEV candidate sets and replaces `gpt2`'s choices by 2,000 simulated choice vectors per scenario (`reports/gpt2_transfer_power.json`, E-024). Frequencies of the adjusted interval lying above / below 0:

| If `gpt2` chose … | `gpt0` model: rank − 0.5 | `gpt1` model: rank − 0.5 | Rank contrast | Reading "closer to `gpt0`" / "closer to `gpt1`" / "neither" |
|---|---|---|---|---|
| uniformly at random | +0.001; above 0.8 %, below 1.2 % | 0.000; above 1.1 %, below 0.8 % | +0.001; above 0.9 %, below 1.2 % | 0.4 % / 0.4 % / 98.2 % (one model only, no "closer": 1.1 %) |
| exactly like the `gpt0` model | +0.343; above 100 % | −0.101; below 75 % | +0.444; above 100 % | 100 % / 0 % / 0 % |
| exactly like the `gpt1` model | −0.141; below 95 % | +0.326; above 100 % | −0.468; below 100 % | 0 % / 100 % / 0 % |

Log score in the same simulations: under random choices the `gpt0` model scores −1.08 and the `gpt1` model −0.81 nats/decision relative to uniform, and the log-score contrast lies below 0 in 16 % of simulations at the nominal level. Reading that contrast as "more similar to `gpt1`" would be a false *similarity interpretation* under this null; it is not a flaw of the scoring rule. This is why similarity is read from ranks and predictive quality from the log score.

The two non-null scenarios are a best case — the simulated agent *is* the model being scored. A real agent that only partly resembles a model gives a smaller effect.

## 6. Readings fixed in advance

Applied by code (`run_gpt2_transfer.tables`) to the adjusted intervals; the sentences are stored in the script, whose hash is in the freeze record.

| Outcome | Statement |
|---|---|
| A model's rank − 0.5 interval is above 0 | "The model learned from that trace ranks `gpt2`'s chosen candidates higher than chance (positive alignment)" |
| Interval below 0 | "… ranks `gpt2`'s chosen candidates lower than chance (negative alignment)" |
| Interval includes 0 | "No detectable alignment (inconclusive; not evidence of none)" |
| Positive alignment with model X **and** the paired contrast favours X | "`gpt2`'s choices are ranked higher by the X model than by the other: closer to X than to the other on this measure" |
| Positive alignment with both, contrast includes 0 | "Positively aligned with both; the two are not distinguishable" |
| Positive alignment with one, contrast includes 0 | "Positively aligned with that model; no 'closer to' statement" |
| Neither positive | "No detectable positive alignment with either model. This is not evidence of a third objective" |

- From ranks alone the wording is "ranks chosen candidates higher", not "predicts choices". "Predicts" is reserved for the log score and top-1.
- No thresholds on effect size. No model, feature, representation, role or hyper-parameter changes after the labels are read. Anything computed beyond §4 is labelled exploratory.
- A transfer that shows nothing is a valid result. It is not a reason to revise the source models, and it is not described as `gpt2` having a different hidden objective, prompt or instruction. Whether `gpt2` has structure of its own is a question for its own model (§7).
- Wording, as everywhere: "behaves as if", "is predicted by".

## 7. Order of operations

1. P0 corrections of review round 2 committed; tests pass; preview and power simulation refreshed.
2. `python scripts/freeze_gpt01.py --freeze`; commit the record.
3. `python scripts/run_gpt2_transfer.py` — once. It refuses to run if `reports/gpt2_transfer_dev.json` exists. Commit the result and the access log.
4. Only then: `gpt2`'s own content model on set-B DEV with the unchanged pipeline, and the reverse transfer of that model to `gpt0` and `gpt1` on set-A DEV (same scores; descriptive, because the roles of this protocol cover one direction only).
5. Set-B LOCKED: untouched until the separately reviewed final freeze.

**Rules for step 4, fixed now, before any `gpt2` label is read:**

- *Prediction model:* representation and ridge penalty chosen by inner CV, exactly as for `gpt0` and `gpt1` (D-026 B). No new features, grids or model classes.
- *Explanation model:* an 11-feature single-representation model. Raw, unless the nested-CV paired difference display − raw (independent model, identical folds) has a 95 % interval above 0; then display. This rule gives raw for `gpt0` (−0.014 [−0.175, 0.151]) and display for `gpt1` (+0.225 [0.061, 0.391]), the choices approved in D-033. It uses DEV labels only.
- Feature-level statements about `gpt2` follow D-028: leading feature only if the bootstrap, drop-one and single-feature views agree; otherwise families and direction.

A three-way pooling comparison on shared folds is not possible, because `gpt2` answered different candidate sets. The three traces are compared through the transfer matrix (each trace's model scored on each other trace's DEV steps; the diagonal from nested CV).
