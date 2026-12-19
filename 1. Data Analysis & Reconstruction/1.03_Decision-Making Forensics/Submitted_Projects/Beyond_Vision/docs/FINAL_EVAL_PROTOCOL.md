# Final (LOCKED) evaluation protocol

- **Status:** v1.0, **approved** by the project lead on 2026-12-16 (D-041) after the separate review (round 3, `docs/reviews/round3/PEER_REVIEW_ROUND_3.md`) and the corrections that review required (D-039, D-040; responses R3-01 … R3-10 in `docs/REVIEW_LOG.md`). The reviewed draft is archived unchanged as `docs/archive/FINAL_EVAL_PROTOCOL_draft_2026-12-15.md`.
- **What changed since the reviewed draft:** one fixed baseline row added (§2, §5); the freeze is bound to the seal of the checked preview (§2); stored predictions are checked for completeness before any label is read, the scoring path is rehearsed on synthetic labels, and an attempt marker allows exactly one run (§2, §8); step-by-step results are saved in the one run (§2); §3, §4 and §6 state the inference and the simulation results exactly. **No model, role, representation, endpoint, contrast or family changed** (`reports/final_eval_preview.json` against the reviewed preview: models, roles, contrasts and all 46 earlier prediction matrices identical; E-029).
- **Implements:** D-012 (one frozen batch), D-033 (two roles per trace), D-035 (reporting), D-039 … D-041.
- **Code:** `src/dmf/final.py`, `scripts/freeze_final.py`, `scripts/run_locked_eval.py`, `src/dmf/protocol.py`. The SHA-256 of this document goes into the freeze record; the evaluator refuses to run if the document has changed since.

## 1. What is evaluated

Steps 70–99 of every trace: 30 decisions each for `gpt0`, `gpt1`, `gpt2` and `simulated0`–`simulated6`. Every model is fitted on steps 0–69 of its own trace (the shared model on `gpt0` + `gpt1`), stored as numbers, and applied without refitting. The evaluator fits nothing.

This is a test on **later decisions of the same run, on the same image, with candidate sets not used for fitting**. It is not a test on new image content: 94–95 % of LOCKED candidates lie within 5 px of a DEV candidate (E-012).

## 2. What the freeze record contains, and how it is used

`scripts/freeze_final.py --freeze --decision D-NNN --preview-seal SHA` writes `configs/final_eval_frozen.json`. It refuses unless all of these hold:

- `D-NNN` is a row of `docs/DECISION_LOG.md` in which the project lead authorises the final freeze, with status approved;
- `SHA` is the intact seal of the committed preview `reports/final_eval_preview.json`;
- every hash in that preview — each file of `src/dmf/`, the two scripts, the configuration, this document, the eleven raw data files — matches the current file, and no source file is missing from it;
- the git working tree is clean and the raw data match the audited hashes;
- every fit converged;
- the record rebuilt at freeze time equals the preview in **every** part that is not a timestamp or the authorisation: models, comparators, roles, analysis, stored predictions, feature names, configuration, all hashes, the seal of the `gpt0`/`gpt1` freeze record, optimiser tally, package versions.

The record holds:

| Part | Content |
|---|---|
| `models` | Per trace: `raw`, `display`, `both` (11 or 22 columns) and `selected` (pointer). `gpt0`, `gpt1` and `shared` are copied unchanged from the `gpt0`/`gpt1` freeze record; `gpt2` and the simulated traces are fitted by the same procedure. For each: columns in order, standardiser, ridge penalty, coefficients |
| `comparators` | `gpt0/raw-without-ridge_dark`, `gpt0/raw-ridge_dark-only`, `gpt2/display-without-edges`, `gpt2/display-edges-only` (each with its own penalty chosen by the same CV on DEV); per trace `rule/<trace>`: the single content feature and direction with the most DEV hits; and `baseline/mean-max`: **the official notebook's example reward, "pick the candidate with the largest raw mean intensity"** — fixed, not fitted, the same for every trace (D-039) |
| `roles` | Prediction model per trace = `<trace>/selected`. Explanation model: `gpt0/raw`, `gpt1/display`, `gpt2/display` |
| `analysis` | The rows, primary endpoints, contrasts and families of §3–§5, as data. The evaluator computes exactly this list |
| `locked_predictions` | Every predictor's scores for the 30 LOCKED candidate sets it is applied to (48 matrices of 30 × 20), computed from candidate patches only |
| `reviewed_preview_sha256` | The seal of the preview the freeze was checked against |
| hashes, environment | configuration, this document, every file in `src/dmf/`, the two scripts, the eleven raw data files; the seal of the `gpt0`/`gpt1` freeze record; git commit; optimiser status; Python and package versions |

The evaluator (`scripts/run_locked_eval.py`) does the following, in this order, and stops at the first failure:

1. refuses if a result file, a per-step file or an attempt marker exists;
2. verifies the record strictly (seal, schema, authorisation, and the hashes of code, configuration, protocol and data against the current files) and checks its structure (every predictor named in the analysis is stored; primary endpoints are probabilistic models; no log score is asked of a rule);
3. makes, for every trace, the guard checks that the label loader will make when asked for LOCKED steps; checks the stored predictions — exactly the expected predictors for each collection, each matrix 30 × 20, all values finite — then recomputes every one from the candidate patches and requires agreement to 1e-9;
4. requires a clean git working tree, and runs the complete scoring and serialisation path once on **synthetic** labels;
5. writes `reports/locked_eval_attempt.json` (exclusive creation). Steps 1–4 read no label; from this point the evaluation counts as started;
6. reads the LOCKED labels of the ten traces through `dmf.dataset.load_choices` (each read is logged);
7. writes `reports/locked_eval_per_step.json` and `reports/locked_eval.json` (exclusive creation, never overwritten).

If anything fails after step 5, the script cannot be run again: a second attempt would need the lead's explicit authorisation and the manual removal of the marker, both recorded in the decision log. This is logical protection, not isolation (see `README.md`, "Label protection").

`reports/locked_eval_per_step.json` holds, for every trace and LOCKED step, the selected index and each predictor's first choice, top three, the place and rank of the selected candidate, and (for probabilistic models) its log probability. Figures of chosen against predicted patches are built from this file and the candidate patches, so no label is read again after the one run. The file contains the labels of the LOCKED steps — data derived from the organisers' files — and is kept out of review packages; whether it is published with the repository is the lead's decision. Its hash is stored in `reports/locked_eval.json`.

## 3. Endpoints

**Primary (the challenge's prediction task): top-1 accuracy of each GPT trace's prediction model**, as exact counts out of 30 with Wilson intervals. One family of three one-sided exact binomial tests against chance (5 %), Bonferroni-adjusted: a trace is reported as "predicted above chance on held-out decisions" if p < 0.05 / 3, which 5 or more hits out of 30 achieve (P(X ≥ 5) = 0.0156; P(X ≥ 4) = 0.0608), and otherwise as "not distinguishable from chance on held-out decisions". The test assumes independent choices under the uniform null. The Wilson intervals are nominal 95 % intervals for each trace separately; they are not simultaneous.

Reported for every row of §5 alongside: top-3 count, mean rank − 0.5 with interval, and for probabilistic models the mean log score − log(1/20) with interval and the model-implied top-1 (calibration). Rules and the fixed baseline are orderings: they get top-1, top-3 and rank, and no log score. Log score and rank are complementary; they do not replace the endpoint.

**Baselines, kept apart in every table:** (a) uniform choice, 5 %; (b) `baseline/mean-max`, the official notebook's example reward, fixed; (c) `rule/<trace>`, the best single-feature rule found on that trace's DEV steps; (d) the explanation model; (e) the prediction model. (b) is the organisers' starting point, not a model of this project. For `simulated3` its accuracy over all 100 steps (1 %) was already known from the official notebook and reproduced in the first-day audit (`DATA_AUDIT.md` §0); that row is therefore not a blind result.

Tie rule: ranks are tie-averaged; top-k uses a stable sort, so an exact tie goes to the lower list index. The stored predictions contain no exact tie (checked again after adding the baseline: 0 of 1,440 step-by-predictor rows).

## 4. Contrasts

All are paired differences on the same 30 steps, with a percentile bootstrap over steps (10,000 resamples). The intervals are approximate: they are conditional on the fitted models (no uncertainty from fitting on 70 decisions is included), they treat steps as exchangeable, and with 30 steps their coverage is not exact (§6, point 3). A log-score contrast compares two predictors on one trace's choices; where a contrast spans two traces the per-step differences are averaged over the traces first.

**Confirmatory — one family of four, each with a direction fixed from DEV; read from Bonferroni-adjusted two-sided intervals (98.75 %), nominal 95 % intervals alongside. This family and the primary family of §3 are separate, each at 5 %; no joint 5 % error rate across the two is claimed:**

| Id | Statement tested | Contrast | DEV evidence |
|---|---|---|---|
| `heterogeneity_raw` | `gpt0` and `gpt1` are better predicted by their own coefficients than by shared ones | log score, own raw model − shared raw model, averaged over the two traces; expected > 0 | +0.398 [0.266, 0.517] (E-013) |
| `gpt0_ridge_dark_ablation` | The positive-curvature feature carries predictive information for `gpt0` beyond the other ten | log score, `gpt0/raw` − `gpt0/raw-without-ridge_dark`; expected > 0 | +0.236 [0.091, 0.374] (E-019) |
| `gpt2_edges_family_ablation` | The edges family carries predictive information for `gpt2` beyond the other eight features | log score, `gpt2/display` − `gpt2/display-without-edges`; expected > 0 | +0.623 [0.404, 0.841] (E-026) |
| `gpt2_ranked_by_gpt0_model` | The `gpt0` model ranks `gpt2`'s chosen candidates lower than chance | mean rank of `gpt2`'s choices under `gpt0/selected` − 0.5; expected < 0 | −0.332 [−0.386, −0.271] (E-025) |

Reading, generated by code: "confirmed on held-out decisions" if the adjusted interval excludes 0 in the expected direction; "direction consistent with DEV, not confirmed" if the estimate has the expected sign and the interval includes 0; "not consistent with DEV, inconclusive" if the sign is opposite and the interval includes 0; "reversed on held-out decisions" if the interval excludes 0 in the opposite direction. A positive ablation result supports incremental predictive information; it is not a causal or physical attribution.

**Descriptive — nominal intervals, no reading attached:** heterogeneity under display and under raw + display; `ridge_dark` alone and the edges family alone against uniform; `gpt1` display − raw; each GPT trace's prediction model − its explanation model, and − uniform; the cross-trace rank matrix (each GPT trace's prediction model on each other GPT trace's choices).

**Sensitivity check for `gpt2_ranked_by_gpt0_model`, fixed here and never promoted:** an exact test of "the ranks of the chosen candidates are uniform", from the exact distribution of the sum of 30 independent uniform rank positions (valid when the predictor's scores have no ties, as here). It is reported next to the bootstrap interval. The reading of the contrast comes from the bootstrap interval as specified above, whatever the exact test gives; if the two disagree, both are stated.

The raw representation is the confirmatory heterogeneity contrast; display and raw + display are descriptive sensitivity analyses (D-039). `gpt0_ridge_dark_ablation` stays confirmatory although its simulated power is low (§6, point 2); a non-confirmation will not be read as absence of the preference (D-039).

`gpt1` has no confirmatory feature-level contrast: its DEV estimates do not single out a feature or family (D-028, E-019).

## 5. Rows of the report table

| Trace | Predictors scored on its 30 LOCKED decisions |
|---|---|
| `gpt0` | selected; raw (explanation); display; both; shared × 3; **mean-intensity baseline**; best DEV rule; raw without `ridge_dark`; `ridge_dark` only; `gpt1`'s and `gpt2`'s prediction models |
| `gpt1` | selected; raw; display (explanation); both; shared × 3; **mean-intensity baseline**; best DEV rule; `gpt0`'s and `gpt2`'s prediction models |
| `gpt2` | selected; raw; display (explanation); both; **mean-intensity baseline**; best DEV rule; display without edges; edges only; `gpt0`'s and `gpt1`'s prediction models |
| `simulated0`–`6` | selected; raw; **mean-intensity baseline**; best DEV rule |

Simulated traces are descriptive. `simulated0`–`2` are calibration cases (near-deterministic rules); `simulated3`–`6` went through the same pipeline with no dedicated feature work, and what the pipeline does not explain is reported as unexplained. For `simulated0` and `simulated6` the best DEV rule is itself "largest mean", so the two baseline rows coincide.

## 6. What 30 decisions can show — simulated before reading any label

`scripts/run_locked_eval.py --dry-run` runs the full tables on the real LOCKED candidate sets with simulated choices (`reports/locked_eval_dryrun.json`, E-027, repeated unchanged in E-029; 400 simulations per scenario, 1,000 bootstrap resamples each).

Stored and recomputed predictions agree exactly (difference 0).

| If the traces chose … | Top-1 hits of 30, prediction model (mean; 5th–95th pct) and how often "above chance" | `heterogeneity_raw` | `gpt0_ridge_dark_ablation` | `gpt2_edges_family_ablation` | `gpt2_ranked_by_gpt0_model` |
|---|---|---|---|---|---|
| exactly like their own stored prediction models (best case) | `gpt0` 9.8 (6–14), 99 %; `gpt1` 10.2 (6–15), 99 %; `gpt2` 16.2 (12–20), 100 % | confirmed 97 % | **confirmed 33 %**; consistent, not confirmed 65 % | confirmed 82 % | confirmed 99.5 % |
| uniformly at random | 1.3–1.6; above chance 1.5 %, 1.5 %, 2.5 % | confirmed 0 %; reversed 90 % | confirmed 0 %; reversed 29 % | confirmed 0 %; reversed 86 % | **confirmed 1.8 % (7 of 400)**; reversed 0.5 % (2 of 400) |
| `gpt0` and `gpt1` both like the shared raw model | `gpt0` 3.1, 21 %; `gpt1` 2.2, 5.5 % | **confirmed 0 %**; reversed 91 % | confirmed 0 % | (unaffected) | (unaffected) |
| `gpt0` like its raw model without `ridge_dark`; `gpt2` like its display model without the edges family | `gpt0` 5.8, 71 %; `gpt2` 6.4, 82 % | confirmed 52 % | **confirmed 0 %**; reversed 22 % | **confirmed 0 %**; reversed 78 % | confirmed 63 % |

What this says about the design, before any label:

1. **The primary endpoints are well powered in the best case** (≥ 99 %). Under random choices "above chance" was declared in 1.5 %, 1.5 % and 2.5 % of 400 simulations; the exact rate of the test is 1.56 % per trace.
2. **`gpt0_ridge_dark_ablation` is under-powered in the scenario simulated: 33 %.** This number belongs to one scenario — the agent is the stored model, 30 decisions — and is not a general ceiling on power. Even if the DEV finding is true, the likely outcome is "direction consistent with DEV, not confirmed". That outcome will be reported as exactly that, with the estimate, the interval and n = 30; it is not evidence that the preference is absent, and DEV evidence is not upgraded to confirmed evidence.
3. **False confirmations under the simulated nulls — corrected statement.** The draft said that no confirmatory statement was confirmed in any simulation in which it was false by construction. That was wrong for the rank contrast: **under uniformly random choices `gpt2_ranked_by_gpt0_model` was "confirmed" in 7 of 400 simulations (1.75 %) and "reversed" in 2 (0.5 %)**, against a nominal 0.625 % per tail. With 400 simulations the 7 / 400 has an exact 95 % interval of 0.7–3.6 %, so the percentile bootstrap on 30 steps is probably somewhat anti-conservative for this contrast; the exact uniform-rank test (§4), which has the stated level by construction, fell below the same one-sided level in 5 of 400 (1.25 %; interval 0.4–2.9 %, compatible with its level). The three log-score contrasts had 0 of 400 confirmations in the simulated nulls relevant to each (random choices; shared-model agent; agent without the term). That is a statement about those particular simulated agents, not an error guarantee: under them a model with an extra term or its own coefficients loses log score, which makes a false confirmation unlikely there.
4. **"Reversed" is not evidence for the comparator.** Under random choices the sharper model loses by construction (the same property of the log score as in the transfer study), so "reversed" means only that the DEV direction does not hold on these decisions.
5. The first scenario is a best case — the simulated agent is the stored model. Real agreement will be lower.

## 7. Fixed in advance

- No model, feature, representation, penalty, role, endpoint, contrast or row is changed after the freeze. No new model is built from LOCKED data. Anything computed afterwards is labelled exploratory and kept out of the tables above.
- The primary model of either role is not redefined in the light of LOCKED results; in particular the explanation model is not swapped for whichever representation scores better.
- A failed confirmation is reported as such, next to the DEV evidence. Negative and unconfirmed results are reported in the same tables as positive ones.
- DEV results (nested cross-validation on steps 0–69, model-selection evidence) and LOCKED results (30 held-out decisions, scored once) are never mixed in one number and are labelled wherever they appear.
- The primary metric is not redefined, and no model is refitted or adjusted to raise accuracy, after the LOCKED results are seen (D-041).
- DEV-versus-LOCKED limitations are stated with the results: same image and overlapping candidates; 30 decisions per trace; the feature library, the representation menu and the comparators were chosen with DEV in view; early schema-level exposure of labels (`DATA_AUDIT.md` §0), including a silent range check of every selection until the round-2 fix.
- Wording: "is predicted by", "behaves as if", "ranks chosen candidates higher". No statement about internal reasoning, prompts, shared or different hidden objectives, physical mechanisms, or a noise ceiling.

## 8. Order of operations

1. Review of the draft, the two scripts, `src/dmf/final.py` and the preview record — done (round 3).
2. Corrections required by the review; tests on mock labels; preview and label-free dry run rebuilt; check that models, roles and earlier predictions are unchanged (E-029) — done before the commit that contains this version.
3. The lead's authorisation is recorded (D-041).
4. `python scripts/freeze_final.py --freeze --decision D-041 --preview-seal <seal of the committed preview>`; commit the record.
5. `python scripts/run_locked_eval.py` — once; commit `reports/locked_eval.json`, `reports/locked_eval_per_step.json`, `reports/locked_eval_attempt.json` and the access log.
6. No modelling afterwards. Figures, abstract, README and video are built from the committed results.

## 9. Open points of the draft — how they were settled

1. The confirmatory family of four is kept (review round 3; D-039).
2. Raw is the confirmatory heterogeneity representation; the others are descriptive (D-039).
3. The notebook's mean-intensity reward is added as a fixed baseline row for every trace (D-039).
4. The record is bound to the checked preview, predictions are validated before any label is read, the run is single-attempt, and step-by-step results are saved (D-040).
