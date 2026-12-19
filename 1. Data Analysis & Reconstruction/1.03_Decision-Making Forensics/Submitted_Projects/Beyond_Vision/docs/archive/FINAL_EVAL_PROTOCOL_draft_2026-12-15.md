# Final (LOCKED) evaluation protocol

- **Status:** DRAFT for separate review (review round 3). **Not approved. Not executed.** No LOCKED label may be read until the reviewer has examined this document, `scripts/freeze_final.py`, `scripts/run_locked_eval.py` and `reports/final_eval_preview.json`, and the project lead has approved the final evaluation in a new decision (D-012, D-036).
- **Implements:** D-012 (one frozen batch), D-033 (two roles per trace), D-035 (reporting), R2-06 of review round 2.
- **Code:** `src/dmf/final.py`, `scripts/freeze_final.py`, `scripts/run_locked_eval.py`, `src/dmf/protocol.py`. The SHA-256 of this document goes into the freeze record; the evaluator refuses to run if the document has changed since.

## 1. What is evaluated

Steps 70–99 of every trace: 30 decisions each for `gpt0`, `gpt1`, `gpt2` and `simulated0`–`simulated6`. Every model is fitted on steps 0–69 of its own trace (the shared model on `gpt0` + `gpt1`), stored as numbers, and applied without refitting. The evaluator fits nothing.

This is a test on **later decisions of the same run, on the same image, with candidate sets not used for fitting**. It is not a test on new image content: 94–95 % of LOCKED candidates lie within 5 px of a DEV candidate (E-012).

## 2. What the freeze record contains

`scripts/freeze_final.py --freeze --decision D-NNN` writes `configs/final_eval_frozen.json`. It requires the id of the lead's approving decision, a clean git tree, raw data matching the audited hashes, converged fits, and models, roles, analysis and predictions identical to the reviewed preview. The record holds:

| Part | Content |
|---|---|
| `models` | Per trace: `raw`, `display`, `both` (11 or 22 columns) and `selected` (pointer). `gpt0`, `gpt1` and `shared` are copied unchanged from the `gpt0`/`gpt1` freeze record; `gpt2` and the simulated traces are fitted by the same procedure. For each: columns in order, standardiser, ridge penalty, coefficients |
| `comparators` | `gpt0/raw-without-ridge_dark`, `gpt0/raw-ridge_dark-only`, `gpt2/display-without-edges`, `gpt2/display-edges-only` (each with its own penalty chosen by the same CV on DEV), and per trace `rule/<trace>`: the single content feature and direction with the most DEV hits |
| `roles` | Prediction model per trace = `<trace>/selected`. Explanation model: `gpt0/raw`, `gpt1/display`, `gpt2/display` |
| `analysis` | The rows, primary endpoints, contrasts and families of §3–§4, as data. The evaluator computes exactly this list |
| `locked_predictions` | Every predictor's scores for the 30 LOCKED candidate sets it is applied to, computed from candidate patches only |
| hashes | configuration, this document, every file in `src/dmf/`, the two scripts, the eleven raw data files; the seal of the `gpt0`/`gpt1` freeze record; git commit; optimiser status |

The evaluator (`scripts/run_locked_eval.py`) verifies the record strictly, recomputes every prediction from the candidate patches and requires agreement with the stored one to 1e-9 **before** reading any label, reads the LOCKED labels of the ten traces through `dmf.dataset.load_choices` (each read is logged), scores the stored predictions, and writes `reports/locked_eval.json` atomically. It refuses to run if that file exists. As for the `gpt2` record, this is logical protection, not cryptographic isolation.

A preview of exactly these contents — not a freeze, rejected by the guard — is in `reports/final_eval_preview.json`.

## 3. Endpoints

**Primary (the challenge's prediction task): top-1 accuracy of each GPT trace's prediction model**, as exact counts out of 30 with Wilson 95 % intervals. One family of three one-sided exact binomial tests against chance (5 %), Bonferroni-adjusted: a trace is reported as "predicted above chance on held-out decisions" if p < 0.05 / 3, which 5 or more hits out of 30 achieve (P(X ≥ 5) = 0.0156), and otherwise as "not distinguishable from chance on held-out decisions".

Reported for every row of §5 alongside: top-3 count, mean rank − 0.5 with interval, mean log score − log(1/20) with interval, model-implied top-1 (calibration). Log score and rank are complementary; they do not replace the endpoint.

Tie rule: ranks are tie-averaged; for top-k an exact tie goes to the lower list index. The stored predictions contain no exact tie.

## 4. Contrasts

All are paired differences on the same 30 steps, with a bootstrap over steps (10,000 resamples), conditional on the fitted models. A log-score contrast compares two predictors on one trace's choices; where a contrast spans two traces the per-step differences are averaged over the traces first.

**Confirmatory — one family of four, each with a direction fixed from DEV; read from Bonferroni-adjusted intervals (98.75 %), nominal 95 % intervals alongside:**

| Id | Statement tested | Contrast | DEV evidence |
|---|---|---|---|
| `heterogeneity_raw` | `gpt0` and `gpt1` are better predicted by their own coefficients than by shared ones | log score, own raw model − shared raw model, averaged over the two traces; expected > 0 | +0.398 [0.266, 0.517] (E-013) |
| `gpt0_ridge_dark_ablation` | The positive-curvature feature carries predictive information for `gpt0` beyond the other ten | log score, `gpt0/raw` − `gpt0/raw-without-ridge_dark`; expected > 0 | +0.236 [0.091, 0.374] (E-019) |
| `gpt2_edges_family_ablation` | The edges family carries predictive information for `gpt2` beyond the other eight features | log score, `gpt2/display` − `gpt2/display-without-edges`; expected > 0 | +0.623 [0.404, 0.841] (E-026) |
| `gpt2_ranked_by_gpt0_model` | The `gpt0` model ranks `gpt2`'s chosen candidates lower than chance | mean rank of `gpt2`'s choices under `gpt0/selected` − 0.5; expected < 0 | −0.332 [−0.386, −0.271] (E-025) |

Reading, generated by code: "confirmed on held-out decisions" if the adjusted interval excludes 0 in the expected direction; "direction consistent with DEV, not confirmed" if the estimate has the expected sign and the interval includes 0; "not consistent with DEV, inconclusive" if the sign is opposite and the interval includes 0; "reversed on held-out decisions" if the interval excludes 0 in the opposite direction. A positive ablation result supports incremental predictive information; it is not a causal or physical attribution.

**Descriptive — nominal intervals, no reading attached:** heterogeneity under display and under raw + display; `ridge_dark` alone and the edges family alone against uniform; `gpt1` display − raw; each GPT trace's prediction model − its explanation model, and − uniform; the cross-trace rank matrix (each GPT trace's prediction model on each other GPT trace's choices).

`gpt1` has no confirmatory feature-level contrast: its DEV estimates do not single out a feature or family (D-028, E-019).

## 5. Rows of the report table

| Trace | Predictors scored on its 30 LOCKED decisions |
|---|---|
| `gpt0` | selected; raw (explanation); display; both; shared × 3; best DEV rule; raw without `ridge_dark`; `ridge_dark` only; `gpt1`'s and `gpt2`'s prediction models |
| `gpt1` | selected; raw; display (explanation); both; shared × 3; best DEV rule; `gpt0`'s and `gpt2`'s prediction models |
| `gpt2` | selected; raw; display (explanation); both; best DEV rule; display without edges; edges only; `gpt0`'s and `gpt1`'s prediction models |
| `simulated0`–`6` | selected; raw; best DEV rule |

Simulated traces are descriptive. `simulated0`–`2` are calibration cases (near-deterministic rules); `simulated3`–`6` went through the same pipeline with no dedicated feature work, and what the pipeline does not explain is reported as unexplained.

## 6. What 30 decisions can show — simulated before reading any label

`scripts/run_locked_eval.py --dry-run` runs the full tables on the real LOCKED candidate sets with simulated choices (`reports/locked_eval_dryrun.json`, E-027; 400 simulations per scenario).

Stored and recomputed predictions agree exactly (difference 0).

| If the traces chose … | Top-1 hits of 30, prediction model (mean; 5th–95th pct) and how often "above chance" | `heterogeneity_raw` | `gpt0_ridge_dark_ablation` | `gpt2_edges_family_ablation` | `gpt2_ranked_by_gpt0_model` |
|---|---|---|---|---|---|
| exactly like their own stored prediction models (best case) | `gpt0` 9.8 (6–14), 99 %; `gpt1` 10.2 (6–15), 99 %; `gpt2` 16.2 (12–20), 100 % | confirmed 97 % | **confirmed 33 %**; consistent, not confirmed 65 % | confirmed 82 % | confirmed 99.5 % |
| uniformly at random | 1.3–1.6; above chance 1.5 %, 1.5 %, 2.5 % | confirmed 0 %; reversed 90 % | confirmed 0 %; reversed 29 % | confirmed 0 %; reversed 86 % | confirmed 1.8 %; reversed 0.5 % |
| `gpt0` and `gpt1` both like the shared raw model | `gpt0` 3.1, 21 %; `gpt1` 2.2, 5.5 % | **confirmed 0 %**; reversed 91 % | confirmed 0 % | (unaffected) | (unaffected) |
| `gpt0` like its raw model without `ridge_dark`; `gpt2` like its display model without the edges family | `gpt0` 5.8, 71 %; `gpt2` 6.4, 82 % | confirmed 52 % | **confirmed 0 %**; reversed 22 % | **confirmed 0 %**; reversed 78 % | confirmed 63 % |

What this says about the design, before any label:

1. **The primary endpoints are well powered in the best case** (≥ 99 %) and hold their error rate under random choices (1.5–2.5 % per trace against a nominal 1.67 %).
2. **`gpt0_ridge_dark_ablation` is under-powered: 33 % in the best case.** With 30 decisions the likely outcome, even if the DEV finding is true, is "direction consistent with DEV, not confirmed". That outcome will be reported as exactly that and not as a failure of the finding; the contrast stays in the family because it was asked for in review and its direction is fixed.
3. **No confirmatory statement was confirmed in any simulation in which it was false by construction** (0 of 400 each). The log-score contrasts are conservative in that direction: a model with an extra term or its own coefficients loses log score when the extra structure is absent.
4. **"Reversed" is not evidence for the comparator.** Under random choices the sharper model loses by construction (the same property of the log score as in the transfer study), so "reversed" means only that the DEV direction does not hold on these decisions.
5. The first scenario is a best case — the simulated agent is the stored model. Real agreement will be lower.

## 7. Fixed in advance

- No model, feature, representation, penalty, role, endpoint, contrast or row is changed after the freeze. No new model is built from LOCKED data. Anything computed afterwards is labelled exploratory and kept out of the tables above.
- The primary model of either role is not redefined in the light of LOCKED results; in particular the explanation model is not swapped for whichever representation scores better.
- A failed confirmation is reported as such, next to the DEV evidence.
- DEV-versus-LOCKED limitations are stated with the results: same image and overlapping candidates; 30 decisions per trace; the feature library, the representation menu and the comparators were chosen with DEV in view; early schema-level exposure of labels (`DATA_AUDIT.md` §0), including a silent range check of every selection until the round-2 fix.
- Wording: "is predicted by", "behaves as if", "ranks chosen candidates higher". No statement about internal reasoning, prompts, shared or different hidden objectives, physical mechanisms, or a noise ceiling.

## 8. Order of operations

1. Review of this protocol, the two scripts, `src/dmf/final.py` and the preview record. Revisions, if any; preview and dry run rebuilt.
2. The lead approves in a new decision.
3. `python scripts/freeze_final.py --freeze --decision D-NNN`; commit the record.
4. `python scripts/run_locked_eval.py` — once; commit `reports/locked_eval.json` and the access log.
5. No modelling afterwards. Figures, abstract, README and video are built from the committed results.

## 9. Open points for the reviewer and the lead

1. Is the confirmatory family the right one — four statements, of which `gpt1` has none of its own beyond its share in the heterogeneity contrast?
2. Is the raw representation the right one for the confirmatory heterogeneity contrast (display and raw + display are descriptive)?
3. The rule baseline is the best single content feature on DEV. Should the notebook's mean-intensity reward be added as a fixed baseline row for every trace?
4. The record stores predictions as well as parameters and the evaluator requires both to agree. Is anything else needed for the record to be executable without judgement?
