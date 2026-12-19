# Beyond Vision: Same Image, Different Revealed Preferences

*Reverse-engineering AI decision-making in autonomous microscopy* — team Beyond Vision, ML for Microscopy Hackathon 3, challenge 1.3 (Decision-Making Forensics), December 2026.

## Overview

**Research question.** What makes a microscopy patch valuable to an AI agent? An LLM agent was shown 20 patches of one AFM image and picked one, 100 times per run. From the candidates and the picks alone, we infer what each of three GPT runs behaves as if it values, as a small reward function that can be read, and test whether it predicts decisions that were held out.

**Key finding.** The same image, different revealed preferences:

- **Discover.** The three runs show three different preference patterns: positive curvature (`gpt0`), smoother patches that are bright for their own range (`gpt1`), fine-scale edges (`gpt2`). `gpt0` and `gpt1` answered identical candidate sets, so their difference is a difference in choice, not in what was offered.
- **Explain.** Each pattern is a conditional-logit reward function: a weighted sum of 11 image features per representation, turned into a choice probability over the 20 candidates.
- **Validate.** On 30 held-out decisions per run the frozen models score 20 %, 23 % and 47 % top-1 against 5 % chance; all four comparisons fixed in advance met their criterion; and the preferences transfer poorly from one run to another.

The reward functions are predictive descriptions of choices ("behaves as if"). They do not identify the agent's reasoning, its prompt or a unique underlying objective, and they were tested on unseen candidate sets of the same image, not on new images.

**Where to look.** Two-page abstract: [`docs/ABSTRACT.md`](docs/ABSTRACT.md) (PDF and Word versions in [`docs/abstract/`](docs/abstract/)) · full results: [`reports/final_results.md`](reports/final_results.md) · report notebook that needs no raw data: [`notebooks/final_report_aggregate.ipynb`](notebooks/final_report_aggregate.ipynb) · video script and slides: [`docs/VIDEO_SCRIPT.md`](docs/VIDEO_SCRIPT.md), `reports/video/` · [quick start](#quick-start) · [limits](#limits).

## Results on held-out decisions

30 held-out decisions per trace (steps 70–99), 20 candidates each, chance 5 %. Models were fitted on steps 0–69.

| | `gpt0` | `gpt1` | `gpt2` |
|---|---|---|---|
| Candidate sets | collection A | collection A (identical to `gpt0`'s) | collection B (its own) |
| **Top-1 of the frozen prediction model** | **6 / 30** (20 %; 95 % interval 10–37 %) | **7 / 30** (23 %; 12–41 %) | **14 / 30** (47 %; 30–64 %) |
| Exact one-sided binomial test against chance: unadjusted p, compared with the Bonferroni threshold 0.05 / 3 ≈ 0.0167 | p = 0.0033 — above chance | p = 0.0006 — above chance | p = 4 × 10⁻¹¹ — above chance |
| Top-3 | 14 / 30 | 15 / 30 | 21 / 30 |
| Organisers' example reward (largest mean intensity) | 0 / 30 | 4 / 30 | 9 / 30 |
| Best single-feature rule found on steps 0–69 | 1 / 30 | 2 / 30 | 4 / 30 |
| For comparison, development estimate (nested cross-validation, steps 0–69) | 31.7 % | 35.7 % | 55.1 % |

![Held-out accuracy](reports/figures/final_accuracy_locked.png)

The null hypothesis is independent uniform choice among the 20 candidates; the intervals are nominal Wilson intervals. For `gpt2`, 14 / 30 for the model against 9 / 30 for the organisers' example reward is a descriptive difference: no test of the model against that baseline was specified in advance, and "above chance" does not mean "above the baseline".

Four directional comparisons were fixed before the held-out decisions were scored. All four met their held-out confirmation criterion — the Bonferroni-adjusted 98.75 % bootstrap interval lies on the predicted side of zero:

| Pre-specified comparison | Held-out estimate [98.75 % interval] |
|---|---|
| `gpt0` and `gpt1`, which answered identical candidate sets, are better predicted by separate coefficients than by shared ones | +0.41 nats per decision [0.18, 0.63] |
| The positive-curvature feature carries predictive information for `gpt0` beyond the other ten features | +0.40 [0.14, 0.67] |
| The edges family carries predictive information for `gpt2` beyond the other eight features | +0.60 [0.10, 1.09] |
| The `gpt0` model ranks `gpt2`'s chosen candidates below chance | mean rank − 0.5 = −0.29 [−0.39, −0.16] |

The intervals are approximate (bootstrap over 30 steps, conditional on the fitted models). Meeting the criterion shows that a feature or family carries predictive information on these decisions; it is not evidence of a causal or physical mechanism or of the agent's true objective. The curvature ablation had 33 % power in the one scenario simulated beforehand; a positive outcome does not change that estimate.

## What each trace behaves as if it values

| | `gpt0` | `gpt1` | `gpt2` |
|---|---|---|---|
| Behaves as if it prefers | patches that score high on a positive-curvature proxy: dark valleys between brighter bands, band edges (an image statistic, not a detector of dark lines or domain walls). Secondary, conditional on the other features: lower mean intensity | smoother patches that are bright *relative to their own intensity range* (features of the per-patch rescaled patch, not absolute brightness); avoids curvature, gradients and bright extremes | fine-scale edge structure together with a lower spread of intensities, *both measured on the patch rescaled to its own intensity range* — spread relative to the patch's own range, not necessarily low absolute contrast in the AFM image |
| Level at which this is supported | one feature (`ridge_dark`) leads in 95 % of bootstrap refits; its ablation met the held-out criterion | an association at the level of direction and feature families; no single feature is identified | the edges family (its ablation met the held-out criterion); no single feature |

![Reward functions](reports/figures/final_reward_functions.png)
*(Figure `reports/figures/final_preference_maps.png` — preference maps — is not included in this copy: it shows held-out choices on the organisers' image or patches.)*
*(Figure `reports/figures/final_chosen_vs_predicted.png` — chosen against predicted — is not included in this copy: it shows held-out choices on the organisers' image or patches.)*

**The runs show different revealed preference patterns.** Only the three own-model point estimates are above chance (mean rank − 0.5 = +0.31, +0.29, +0.36); the six estimates for another trace's model are at or below chance (−0.29 to −0.03; such a model scores 0–2 top-1 hits of 30). This 3 × 3 pattern is descriptive: only one of the six cross-trace cells (`gpt2`'s choices under the `gpt0` model) was a pre-specified comparison, two of the cross-trace nominal intervals include zero, and on the development decisions the `gpt1` raw-feature model ranked `gpt2`'s choices slightly above chance (+0.08). The result is predictive heterogeneity between runs. It does not show that the runs share no preference component, and it is not evidence about prompts, instructions or internal objectives, which are unknown.

![Transfer](reports/figures/final_transfer_locked.png)

## Quick start

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python scripts/make_final_report.py --aggregate   # integrity checks, final tables, three figures: no raw data needed
.venv/bin/python -m pytest -q                               # tests that need the organisers' data are skipped without it
```

Everything can be read without running anything; the levels of reproduction and what each needs are in [Viewing and reproducing](#viewing-and-reproducing).

## Method in brief

- **Model.** Conditional logit over the 20 candidates of a step, ridge-regularised, on 11 patch-content features in four families (intensity, contrast, edges, texture). Each feature is a function of one patch only. Features can be computed on the raw patch, on the per-patch rescaled patch, or both; that choice is made by cross-validation inside the training data.
- **Two roles per trace.** An *explanation model* (11 features, one representation) is what gets interpreted. A *prediction model* (representation and penalty chosen automatically) is what gets scored. Both were frozen before the evaluation and are reported separately.
- **Development (steps 0–69).** Nested cross-validation grouped by step; paired out-of-fold log scores with a bootstrap over steps; coefficient intervals from a bootstrap of the whole pipeline, reported as stability. Checks on the method: a recovery benchmark with planted objectives, simulated agents as calibration cases, a scan of single-feature rules with a max-statistic null, optimiser convergence checks, a label-free probe of what two features respond to.
- **Held-out evaluation (steps 70–99).** One sealed record holds the models, the comparators, the list of analyses and every prediction. The evaluator checks the record against the code, the protocol and the data, recomputes the predictions, rehearses the scoring on synthetic labels, and only then scores the held-out decisions — in a single run ([`docs/FINAL_EVAL_PROTOCOL.md`](docs/FINAL_EVAL_PROTOCOL.md)).

## Limits

- One image, densely re-sampled: 94–95 % of held-out candidates lie within 5 px of a training candidate. Results are for unseen candidate sets of the same image, not new image content.
- 100 decisions per trace: 70 for development, 30 held out. Intervals are wide.
- The reward functions are descriptions of behaviour ("behaves as if"). They say nothing about the agent's internal reasoning, prompt or instructions, and what the agent was shown (layout, scaling, colour map, history) is unknown.
- `ridge_dark` is a positive-curvature proxy and `stripe_peak` is spectral concentration. Neither detects domain walls or periodic stripes, and no physical interpretation is claimed.
- The feature library, the representation menu and the comparators were chosen with the development data in view. Features within a family are correlated. No causal claim, no identified "true" reward, no noise ceiling.
- On the 30 held-out decisions per trace the models look over-confident: they imply 33 %, 34 % and 55 % top-1 and score 20 %, 23 % and 47 %. This is an observation on a small sample, not a general statement about calibration.
- Held-out accuracy is below the development estimates (31.7 %, 35.7 %, 55.1 %), and the single-feature rules chosen on the development data fail on held-out decisions (1, 2 and 4 of 30).
- `gpt2`: the difference between the model (14 / 30) and the organisers' mean-intensity reward (9 / 30) was not tested.
- Uncertainty is approximate: bootstrap over 30 steps, conditional on the fitted models, steps treated as exchangeable; the accuracy tests and the four comparisons are two separate families, with no joint 5 % guarantee across them.
- The recovery benchmark with planted objectives ([`docs/RECOVERY_BENCHMARK.md`](docs/RECOVERY_BENCHMARK.md)) shows what the method can and cannot identify at this sample size. It is not evidence about GPT and not a noise ceiling.
- Not pre-specified, reported as found: `gpt1`'s raw-feature model scored more top-1 hits (10 / 30) than its pre-specified prediction model (7 / 30), with a lower log score. The pre-specified model is the one reported; nothing was re-selected after the results.
- The simulated traces went through the same pipeline as calibration cases: three near-deterministic rules are recovered (30, 30 and 26 of 30 by a single-feature rule); for `simulated3`–`6` the pipeline explains 8–20 of 30 and the rest is unexplained.

## Viewing and reproducing

What can be done depends on what you hold. Two inputs are **not distributed** with this repository: the organisers' raw data (eleven files, `data/`), and `reports/locked_eval_per_step.json`, the step-by-step record of the single held-out evaluation, which contains the held-out choices.

| Level | Needs | What it gives |
|---|---|---|
| **1. View** | nothing | [`reports/final_results.md`](reports/final_results.md), the figures in `reports/figures/`, the executed notebooks (rendered by GitHub or any notebook viewer), the abstract and the logs |
| **2. Rebuild the aggregate report** | Python environment only | every final table, the three final figures that are functions of the summary files (contrasts, reward functions, transfer), and all integrity checks that do not need the raw data |
| **3. Full reconstruction** | the organisers' data in `data/` **and** the per-step file | additionally the accuracy figure (lower row), the preference maps and the chosen-against-predicted figure; the development experiments need `data/` only |

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

# level 2 — no raw data, no per-step file
.venv/bin/python scripts/make_final_report.py --aggregate   # integrity checks, reports/final_results.md, 3 figures
.venv/bin/python scripts/build_notebook.py --aggregate      # notebooks/final_report_aggregate.ipynb, executed
.venv/bin/python -m pytest -q                               # tests that need data/ are skipped when it is absent

# level 3 — with data/ and reports/locked_eval_per_step.json
.venv/bin/python scripts/make_final_report.py               # all final tables and figures
.venv/bin/python scripts/build_notebook.py                  # notebooks/final_report.ipynb, executed
.venv/bin/python scripts/make_figures.py                    # development figures (data/ only)
```

Level 2 verifies the seals of both freeze records, the hashes of the frozen code, configuration and protocol, and the links between record, reviewed preview, result, attempt marker and access log. It cannot compare the raw-data hashes (listed in the record and in `reports/data_audit_summary.json`) or recount individual choices. With the raw data in `data/` the same command also checks those hashes.

**No command reruns the held-out evaluation.** The aggregate route opens no held-out choice; the full route takes them only from the saved per-step file. `scripts/run_locked_eval.py` refuses a second run, and the numbers in `reports/locked_eval.json` are the ones from the single run of 16 December. The notebooks are built and executed by `scripts/build_notebook.py` without Jupyter; to re-execute one interactively, install Jupyter separately (`pip install -r requirements-notebook.txt` — it is not in `requirements.txt`).

Each experiment is one script in `scripts/` writing one JSON file to `reports/`; [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) maps every quoted number to its script and result file (the held-out evaluation is E-030). Base seed 20261215.

## Label protection

The last 30 decisions of every trace were held out until the single evaluation. The modelling pipeline (`src/dmf/` and the experiment scripts) takes labels through `dmf.dataset.load_choices`, which refuses held-out steps until a sealed, verified freeze record exists (`src/dmf/protocol.py`) and logs every protected read (`reports/label_access_log.jsonl`). The record for the `gpt2` transfer test was committed before any `gpt2` label was read by the pipeline; the record for the final evaluation was committed before the evaluation, and the log shows ten held-out reads, one per trace, all in that run.

This is a logical safeguard against premature use, not isolation, and it has known limits, all of them recorded in [`docs/DATA_AUDIT.md`](docs/DATA_AUDIT.md) §0:

- the lower-level function `dmf.io.load_selections` can be called directly, and unpickling a trace file brings the whole record, labels included, into memory;
- the first-day schema dump printed a histogram of the selected list index and the range of positions over all 100 steps of every trace, before the split was fixed;
- the first-day audit reproduced the organisers' published accuracy of the mean-intensity reward on `simulated3` over all 100 steps, and ran two pass/fail consistency checks over the selection fields of every step of every trace;
- until review round 2 the loader range-checked every selection whenever a trace was opened.

Apart from these, no held-out selection was extracted, stored, or related to a patch property before the evaluation. No script in this repository executes the organisers' notebook, which reads every field of every step.

## Layout

| Path | Content |
|---|---|
| `notebooks/final_report_aggregate.ipynb` | the final report from the summary files only, executed: integrity checks, tables, aggregate figures |
| `notebooks/final_report.ipynb` | the full final report, executed; rebuilding it needs the raw data and the per-step file |
| `src/dmf/` | data access and guards, features, choice model, evaluation, stored models, freeze records, final evaluation |
| `scripts/` | one script per experiment; freeze and evaluation scripts; figures; final report (`--aggregate` for the distributed version); video slides; abstract builder; review-package and submission-export builders |
| `tests/` | protected-label behaviour is tested on fabricated data only. Research repository (with the organisers' data): 94 passed. Restricted copy (no raw data): 76 passed, 18 skipped. Public copy (no raw data, no imagery): 74 passed, 20 skipped. The skipped tests read the organisers' data or check files that the copy leaves out |
| `configs/final_eval_frozen.json`, `reports/frozen/` | the two sealed freeze records |
| `reports/` | result files, figures, `final_results.md`; `reports/video/` holds the slides for the video and their alternates without organiser imagery (`*_public.png`) |
| `docs/` | abstract (Markdown source; `.docx`, `.html`, `.pdf` in `docs/abstract/`), research plan, decision log, experiment log, review log, data audit, the two evaluation protocols, recovery benchmark, video script, submission checklist |
| `1.3_README.md`, `Introduction.md`, `llm_decision_making.ipynb` | the organisers' files, unmodified |

Reports from an independent reviewer and the responses to them are in `docs/reviews/` and [`docs/REVIEW_LOG.md`](docs/REVIEW_LOG.md).
