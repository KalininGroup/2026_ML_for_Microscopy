# Review Log

Record of independent review rounds. The reviewer (ChatGPT) receives documents, not conclusions to endorse.
For each point: the reviewer's comment, the response, and the evidence that settles it. Agreement between two models settles nothing; a reproducible number does.

## How to run a review round

1. Send the reviewer the listed documents unedited.
2. File the reviewer's report verbatim under `docs/reviews/roundN/`.
3. Each point gets a disposition: **accepted**, **accepted with refinement**, **rejected (with evidence)**, **needs experiment** (→ `EXPERIMENT_LOG.md` entry), or **needs organiser input**.
4. Accepted points that change the protocol create a new `DECISION_LOG.md` entry.

## Round 1 — research plan and data audit

- **Sent:** 2026-12-15 — `docs/RESEARCH_PLAN.md` v0.1 (archived as `docs/archive/RESEARCH_PLAN_v0.1.md`), `docs/DATA_AUDIT.md`, logs, `CLAUDE.md`, `scripts/audit_data.py`, `reports/data_audit_summary.json`
- **Received:** 2026-12-15 — `docs/reviews/round1/PEER_REVIEW_ROUND_1.md`, `docs/reviews/round1/reviewer_dev_check.py` (both filed unedited)
- **Reviewer recommendation:** approve with targeted revisions
- **Project lead:** approved D-005 … D-011 with the reviewer's revisions (recorded as D-012 … D-018)

### Prompts that were suggested to the reviewer

1. Is the DEV/LOCKED split sufficient to prevent leakage? What leakage path remains?
2. Does 0/70 agreement between `gpt0` and `gpt1` justify modelling them separately?
3. Is the conditional logit the right likelihood? What does IIA cost here?
4. Which hypotheses are not falsifiable as written?
5. Is the "model-based noise ceiling" argument sound?
6. Which claims are stronger than the data can support?
7. What would you cut to fit three days?

### Independent check of the reviewer's code and numbers (E-011)

Before running it I read `reviewer_dev_check.py`: it reads labels only for set-A traces at steps 0–69, never loads a `gpt2` selection, and writes nothing. Run unmodified from the project (`python docs/reviews/round1/reviewer_dev_check.py .`):

| Reviewer's reported value | My re-run | Match |
|---|---|---|
| 11/11 SHA-256 hashes | 11/11 | yes |
| Set A identical across nine traces; 0 matching B sets | True; 0 | yes |
| `gpt0`/`gpt1` agreement 0/70; 0.95⁷⁰ = 0.02758 | 0; 0.027584 | yes |
| sim0 mean-max 69/70, sim1 mean-min 69/70, sim2 std-min 57/70 | 69, 69, 57 | yes |
| Paired Laplacian-rank difference 0.4263, Monte-Carlo p ≈ 1e-5 | 0.42632, 1.0e-5 | yes |
| Shared: 5.7 % / 5.7 %, log p −2.9946 / −2.9664 | identical | yes |
| Partial: 14.3 % / 24.3 %, −2.6853 / −2.6409 | identical | yes |
| Independent: 15.7 % / 22.9 %, −2.6850 / −2.6395 | identical | yes |

Every number reproduces. Points where the reviewer's experiment and mine differ in substance, not in arithmetic:

- **The reviewer's "shared model is at chance" does not hold with a richer feature set.** With four features the shared model scores 5.7 %. With the eleven content features of plan v0.2 and nested CV, the shared model reaches 14.0 % / 11.1 % top-1 and −2.79 / −2.91 nats; shared − uniform = +0.147 nats/decision [0.060, 0.233] (E-013). So `gpt0` and `gpt1` are *not* purely opposite: a small common component exists. This strengthens the reviewer's own caution in R2 and weakens the stronger reading of my v0.1 plan.
- The reviewer's partial-pooling penalty (0.5 on the common part, 2 on the deviation) is fixed by hand. In E-013 both penalties are tuned inside each training fold, which makes "how much pooling the data want" an output rather than an input.
- As the reviewer states, the script imports my `basic_features`, so it verifies the *statistics*, not the *features*. The reviewer could not rerun the coordinate reconstruction (no `igor2`). Both remain single-implementation results.

### Responses to R1–R12

| ID | Disposition | Response and evidence | Where it landed |
|---|---|---|---|
| **R1** | **Accepted** | The plan said "no label-dependent statistic has been computed yet" for `gpt2`, while the audit's own §0 lists a selection-index histogram and eight positions for all traces. The two statements were inconsistent; the audit table was the accurate one. Wording is now "no analysis relating a selection to a patch property on LOCKED steps or on `gpt2`, beyond the disclosed exposures". | `DATA_AUDIT.md` §0; plan §6.1; D-012, D-013 |
| **R2** | **Accepted, with one refinement** | Independent coefficients are now a *baseline model*, and H1 is stated as predictive heterogeneity. The four-model comparison was run (E-013): independent − shared = +0.398 nats/decision [0.266, 0.517]; independent − scaled = +0.281 [0.183, 0.371]; independent − partial = −0.001 [−0.019, 0.017]. **Refinement:** the 0/70 figure is stronger than "under independent uniform choices". For *any* common per-step choice distribution p with independent draws, P(agree) = Σpⱼ² ≥ 1/20, so P(0 of 70) ≤ 0.95⁷⁰ = 0.0276; uniform is the case most favourable to a shared distribution. The remaining assumptions are independence of the two runs and that this comparison was not pre-specified. I agree it does not identify prompts or latent objectives. | plan §5.4 (H1), §5.2; D-014 |
| **R3** | **Accepted** | "Working model", not data-generating process. A set-context comparator (distance from the set centroid in within-set z-scored feature space) was added and tested (E-014): +0.014 [−0.013, 0.041] for `gpt1`, −0.013 [−0.034, 0.005] for `gpt0` — no detectable gain. No mixed/nested logit. The centering remark was already in v0.1 §5.4 (H6); the scaling remark is new and correct. | plan §4.2, §5.4 (H6) |
| **R4** | **Accepted** | Library cut from ≈ 25 planned features to 11 content features in 4 families, fixed before fitting. Folds are grouped by step with all traces' answers to that step together (`evaluate.grouped_folds`, tested). Scaling and tuning are inside training folds; quoted DEV numbers come from nested CV and are labelled model-selection evidence. Classical LR tests are dropped in favour of paired out-of-fold log-score differences with a bootstrap over steps. Coefficient intervals come from a bootstrap of the full pipeline (scaling + tuning + fit) and are reported as stability. The scan's null reruns the whole scan on random labels. | plan §5.3, §6.4; `src/dmf/evaluate.py` |
| **R5** | **Accepted** | A frozen evaluation file (`configs/final_eval_frozen.json`) listing primary and comparator models, metrics, ablations and report tables must exist before LOCKED labels can be read; `dataset.load_choices` raises otherwise (tested). All LOCKED evaluations run in one batch. History features are teacher-forced one step ahead (`features.history_features`, tested not to use the current or later choices) and will be evaluated only with chronological folds, separately from the content-only primary model. | plan §6.1, §6.6; `src/dmf/dataset.py` |
| **R6** | **Accepted** | "Noise ceiling" and "attainable accuracy bound" are removed. The quantity is now "model-implied expected top-1" (mean maximum predicted probability), stated as meaningful only under the fitted model. I had written that a missing feature cannot be excluded, but the label claimed more than the caveat allowed. The recovery benchmark is described as recoverability under simulated assumptions; an omitted-feature scenario is added as optional. | plan §6.5, §5.5 |
| **R7** | **Accepted** | All six reformulations adopted. The H4 criticism is correct and was a genuine error in my reasoning: "stripes are frequent among rejected candidates" is uninformative because 19 of 20 candidates are always rejected. H4 is now tested through the texture family's coefficients and ablation. | plan §5.4 |
| **R8** | **Accepted** | "Uniform i.i.d." is now "consistent with". Proximity was recomputed against the actual training candidates (set-A DEV): within 5 px for 94.2 % of A-LOCKED, 95.3 % of B-DEV, 94.7 % of B-LOCKED candidates; **100 % of every evaluation candidate overlaps at least one training candidate** (E-012). All held-out results are therefore labelled "same image, unseen candidate sets". A spatially separated test is listed as optional and will be stated as a limitation if not run. | `DATA_AUDIT.md` §5; plan §6.7 |
| **R9** | **Accepted** | Adopted as written: "domain-wall-like"; preference maps show content utility only; display-variant results are "relative predictive evidence for a representation", not stimulus reconstruction. This caution matters immediately: display features improve the `gpt1` model by +0.239 nats [0.087, 0.395] (E-014), and rescaled features are also simply a different functional form (ratio features), so the result cannot be read as "GPT saw autoscaled patches". | plan §5.3, §5.4 (H5), §7 |
| **R10** | **Accepted, with one clarification** | Docstring corrected; steps are re-keyed in ascending numeric order with an assertion; shape and finiteness asserted; unique image matches enforced in `dataset.py`. Re-running the audit after the change gives identical output, so dictionary order was not causing errors. **Clarification:** safety never rested on the string heuristic. The allow-list in `find_class` is enforced on every load regardless of the scan. Agreed that neither makes arbitrary pickles safe; only the hash-verified official files are opened. | `scripts/audit_data.py`; `src/dmf/io.py` |
| **R11** | **Accepted** | The "unrelated trace must be at chance" control was badly specified: E-013 shows a shared model beats chance. Replaced by (a) uniformly random labels through the full pipeline (unit test: nested CV on random labels stays near chance) and (b) the full-scan max-statistic null. Transfer between traces is reported as evidence about similarity. | plan §5.5 |
| **R12** | **Accepted** | GPT traces first. sim0–2 serve as calibration; sim3–6 run through the same pipeline with no extra feature work, and unexplained behaviour is reported as such. Embeddings, mixture models, symbolic search, dashboard and spatial tests are deferred. | plan §9 |

**Rejected points:** none. Two were refined (R2, R10). I looked for grounds to reject and did not find any that the data support; the reviewer's cautions were mostly directed at places where my v0.1 wording outran the evidence.

### Points the reviewer did not raise that this round uncovered

- A real bug in my first feature implementation: `scipy.ndimage.sobel` on a stacked array smooths across neighbouring patches. Caught by a unit test before any result was produced; fixed with explicit kernels (E-012).
- The truncated Gaussian second-derivative kernel leaks overall brightness into the ridge feature. Caught by a unit test; fixed by removing the patch mean first.
- Representation choice (raw vs. display features) is now a consequential modelling decision for `gpt1`. It must be made inside the training folds, not by me looking at DEV results. Open item for round 2.

### Self-critique carried into round 1 (kept from v0.1)

- The hypotheses about `gpt0` and `gpt1` came from looking at DEV selections, including by eye. They are post hoc with respect to DEV; only LOCKED and `gpt2` can confirm them.
- A temporal 70/30 split gives 30 test decisions per agent. That is a deliberate trade of precision for cleanliness, and it may be the wrong trade.
- "Per-trace objectives" could be an artefact of high sampling temperature around one vague prompt. Opposite-signed weights argue against it but do not exclude it.
- The feature library encodes my reading of the image (walls, stripes, uniform areas). A different reading would give a different, equally "interpretable" answer.
- The same model family (Claude) wrote the audit, the plan and the hypotheses.

## Round 2 — implementation and DEV results

- **Files:** `src/dmf/features.py`, `src/dmf/choice.py`, `src/dmf/evaluate.py`, `src/dmf/dataset.py`, `tests/`, `scripts/run_scan.py`, `scripts/run_pooling.py`, `scripts/run_per_trace.py`, `reports/*.json`, `scripts/run_history_drift.py`, `scripts/run_recovery.py`, `docs/EXPERIMENT_LOG.md` (E-011 … E-017), `docs/DECISION_LOG.md` (D-020 … D-029), `docs/RECOVERY_BENCHMARK.md`, `docs/RESEARCH_PLAN.md` v0.2 — sent as one package, see below
- **Suggested prompts:**
  1. Is the nested CV in `evaluate.nested_cv` free of leakage (scaling, tuning, shared steps)?
  2. Is the gradient in `choice.fit` correct for the `scaled` and `partial` parameterisations?
  3. Are the eleven features what their descriptions say? In particular `ridge_dark` and `stripe_peak`.
  4. How should the raw-vs-display representation be chosen for the frozen model without biasing the LOCKED evaluation?
  5. Is "independent − partial ≈ 0, independent − shared ≫ 0" correctly summarised as predictive heterogeneity with a small shared component?
  6. Is anything in the frozen-evaluation design (plan §6) still open to post hoc choice?
  7. Is the 0.05-nat threshold of D-024 a reasonable answer to the sim1 false positive, or should DEV comparisons use repeated fold seeds instead?
  8. Does the recovery benchmark (E-017) support D-025, and is the omitted-feature scenario a fair test?


**Status of the questions when the package was built.** The lead has since ruled on three of them; the reviewer is still asked to answer all eight independently.

- Prompt 4: the lead approved choosing the representation in the inner CV loop, with a controlled comparison under fixed representations reported separately (D-026). The reviewer is asked whether this leaves any path for bias into the LOCKED evaluation.
- Prompt 7: the lead did **not** approve the 0.05-nat threshold as a rule (D-027). The reviewer is asked what a sound procedure would be, and whether the sim1 gain has causes other than the bootstrap.
- Prompt 8: D-025 was approved in principle and replaced by D-028. Design and provenance of every scenario are in `docs/RECOVERY_BENCHMARK.md`.

**Package:** built by `scripts/make_review_package.py` from a committed state; commit hash, environment, file hashes, test output and protected-label status are in `REVIEW_PACKAGE_MANIFEST.md` inside the ZIP (copy: `docs/reviews/round2/`).

**Update snapshot (`BeyondVision_Review_Round2_update1.zip`).** Built later the same evening from a newer commit; a superset of the first package. It adds results that bear directly on prompts 4, 7 and 8:

- Prompt 4 → E-020 (`scripts/run_representation.py`, `reports/representation_dev.json`), D-030, three new tests.
- Prompt 7 → E-018 (`scripts/run_drift_diagnostics.py`, `scripts/run_drift_deterministic.py` and their reports). The cause named in D-024 is not supported. Proposed replacement: D-032.
- Prompt 8 → E-019 (`scripts/run_leading_feature.py`, `reports/leading_feature_dev.json`): evidence on the leading feature from the real traces.

Supplementary prompts, added after the first package was built (the eight above are unchanged):

9. `docs/GPT2_TRANSFER_PROTOCOL.md`: is the protocol complete and free of post hoc choice? Is rank a sound primary score given E-021, and are the readings in its §6 fixed tightly enough?
10. E-018: is "misspecification plus a few influential decisions" the right reading of the sim1 result, or does the permutation p = 0.005 point to temporal structure in the set-A candidate sequence that should be tested?
11. E-020 B: inner CV picks the 22-feature representation for `gpt0` in 25/25 folds although the gain over raw has an interval including 0, and the leading-feature share falls from 95 % to 68 %. Should the frozen *interpretable* model be the selected one, or the raw one with the selected one reported as the predictive comparator?
12. D-032: is the proposed reporting standard (interval + placebo + influence + fold-seed range, no threshold) adequate?

### Round 2 — report received

- **Received:** 2026-12-15 — `docs/reviews/round2/PEER_REVIEW_ROUND_2.md` (filed unedited). Reviewed snapshot: `BeyondVision_Review_Round2_update1.zip`, commit `693d66f`.
- **Reviewer recommendation:** approve the core methodology; conditionally approve the `gpt2` transfer after the P0 corrections and the lead's approval; no permission to open LOCKED labels.
- **Project lead:** approved the explanation/prediction split (D-033), the transfer protocol with rank as primary score (D-034), the revised reporting protocol (D-035, conditional), the feature wording (D-038), and authorised the `gpt2` DEV transfer once the P0 items are fixed (D-036). LOCKED stays closed; the final evaluation gets its own review.

### What was checked rather than taken on trust

| Reviewer's statement | Check | Result |
|---|---|---|
| `load_choices('gpt0', [-1])` returns the last label without a freeze (shown with a mock loader) | Read `dataset.load_choices` as shipped: the guard tested `steps.max() >= 70` and then indexed a Python list with the raw values. Reproduced on mock data in `tests/test_protocol.py` | **Confirmed.** A real hole. No call in the repository used a negative step |
| "Labels never read" is literally false at the lowest level | Read `io.load_trace` as shipped: it range-checked `selected_candidate` at all 100 steps on every call, including candidate-only calls for `gpt2` | **Confirmed.** The check produced no output and no value was extracted; the statement in earlier reports was nevertheless too strong. Corrected in `EXPERIMENT_LOG.md` and `DATA_AUDIT.md` §0 |
| Synthetic probe values for `ridge_dark` and `stripe_peak` | Rebuilt the five images from the reviewer's description (`scripts/run_feature_probe.py`) | **Reproduced** to 1e-4 for flat, dark line, bright line and step edge; stripes 0.2387 vs the reviewer's 0.2395 (phase of the sinusoid is not specified) |
| Partial pooling: common vector = λ_dev / (λ + A·λ_dev) × Σ of the total vectors | Derived from the first-order conditions (λ·c = −Σ g_a, λ_dev·d_a = −g_a ⇒ λ·c = λ_dev·Σ d_a) and tested numerically at a tight-tolerance optimum | **Confirmed**; residual < 1e-4 (`test_partial_pooling_common_vector_is_a_shrunken_sum`) |
| Replicated DEV numbers (raw shared, raw independent, selected) | Compared with `reports/pooling_gpt01_dev.json` and `reports/representation_dev.json` | **Identical** to the digits given: 14.0 / 11.1 %, 27.4 / 25.7 %, 31.7 / 35.7 % top-1; log scores −2.792 / −2.905, −2.362 / −2.540, −2.248 / −2.309 |
| The scaled objective is non-convex, anchor-asymmetric and may need more than one start | E-023: ten random starts, reversed anchor, nested CV under both anchors | **Confirmed and worse than suspected**: start- and anchor-dependent optima at half of the grid points; see R2-02 |
| The archive alone does not prove the commit history or a clean tree | True by construction. The manifest's claim can be checked only against the repository | Accepted as a limit of ZIP-based review; noted in the round-3 package notes |

### Responses to R2-01 … R2-12

| ID | Disposition | Response and evidence | Where it landed |
|---|---|---|---|
| **R2-01** Nested CV | **Accepted** | No leakage path found by either side. The limits are adopted as stated: the feature library and the three-representation menu were informed by DEV, so outer-fold numbers are model-development evidence; intervals are conditional on folds and fitted models; repeats are averaged before the step bootstrap, so 350 out-of-fold predictions are never counted as 350 decisions. H8 (history) is described as one-step conditional prediction with teacher-forced histories and randomly grouped inner folds — not a fully chronological tuning procedure — and is not a headline result. The optional chronological-inner sensitivity run is not done (scope, D-036). | Wording in plan §12; D-035 |
| **R2-02** Gradients, optimiser | **Accepted** | (1) `choice.fit` no longer discards the optimiser's status: non-finite results raise, non-convergence is counted and warned about, and every result file carries the tally (`choice.fit_report`). (2) E-023: all convex fits converge; default and tight tolerances differ by ≤ 0.007 per coefficient and ≤ 2.5e-5 nats/decision. (3) The scaled model is start- and anchor-dependent: at 4 of 8 grid points random starts reach worse optima, at one all ten reach a better optimum than the default start, and reversing the anchor changes the fitted direction. It is now labelled a limited comparator. Its conclusion survives both anchors: independent − scaled = +0.281 [0.183, 0.371] / +0.217 [0.091, 0.333] (raw), +0.410 / +0.406 (raw + display). (4) Partial pooling is described as shrinkage; the common vector is fixed by the penalty ratio (identity tested), not separately identified. (5) Fixed-representation joint fits share one penalty-selection policy across traces and are kept distinct from separately tuned per-trace prediction. | E-023; `src/dmf/choice.py`; two tests; `scripts/run_optimizer_checks.py` |
| **R2-03** Features | **Accepted** | `ridge_dark` responds to positive curvature in general: step edge 0.140 > dark line 0.102 > bright line 0.055 at equal amplitude; `stripe_peak` is 0.67–0.76 for a single line or edge. My descriptions ("strength of thin dark lines", "periodic stripes") claimed more than the features measure. Descriptions, plan wording and H2 are revised; the names stay because result files use them. Added beyond the reviewer's probe: on the real image the highest-`ridge_dark` candidates are high-contrast banded regions, which is what a statement about `gpt0` should refer to. Range sensitivity: the smallest patch range is 0.092 (set A) / 0.067 (set B), so display rescaling never divides by a near-zero range; the clip at 1.0 in `stripe_peak` is reached by 0 of 2,800 DEV candidates. No feature value changed, so earlier results stand. | D-038; E-022; `reports/figures/feature_probe.png`; one test |
| **R2-04** Representation | **Accepted** | Two roles, fixed before LOCKED: explanation model (`gpt0` raw; `gpt1` display, family level) and prediction model (inner-CV selection). The reviewer's distinction between the two `gpt0` comparisons is kept: selected − raw +0.076 [−0.021, 0.165] is the separately tuned per-trace policy; both − raw +0.078 [0.005, 0.149] is the controlled joint-penalty comparison. Neither interval crossing zero is read as equivalence. For `gpt2`, the rule that picks the explanation representation was written into the protocol *before* any `gpt2` label was read (raw unless display − raw has an interval above 0) — one step stricter than the reviewer asked. | D-033; protocol §7 |
| **R2-05** Heterogeneity | **Accepted** | "Predictive heterogeneity with a small shared component" is withdrawn. Stated instead: independent beats shared under all three representations (development evidence of heterogeneous predictive preferences); partial vs independent is inconclusive; shared beating uniform shows that one common scoring function has predictive value, not that the traces share an internal goal, and not how large a "common preference" is. No statement about hidden prompts or objectives. | Plan §12; D-035 |
| **R2-06** LOCKED plan | **Accepted** | Correct: the final evaluation was described but not executable, and its evaluator was not in the snapshot. It now exists as a separate protocol with a freeze script (run in preview mode only) and an evaluator that verifies a sealed record strictly, scores predictions stored in the record after checking that recomputing them gives the same numbers, never refits, and refuses to overwrite: `docs/FINAL_EVAL_PROTOCOL.md`, `scripts/freeze_final.py`, `scripts/run_locked_eval.py`, `src/dmf/final.py`; preview record and label-free dry run in E-027. Fixed there: prediction-primary and explanation models per trace with all weights, scalers and columns; baseline and tie rule; the heterogeneity contrast (independent vs shared under one fixed representation); the raw-`gpt0` `ridge_dark` ablation and the ridge-alone comparator, fitted on DEV and applied without refitting; exact counts out of 30 with Wilson intervals; top-1 as the official endpoint, log score and rank alongside. Neither the freeze nor the evaluator has been run on real LOCKED labels; they are tested on mock labels. **Submitted for separate review before any LOCKED access.** | `docs/FINAL_EVAL_PROTOCOL.md`; round-3 package |
| **R2-07** D-024 / D-032 | **Accepted** | The reviewer is right that item (2) of my D-032 was over-general: "permute the added term over steps" is not a valid placebo for list position (identical rows), history (must come from a valid sequence) or set context (defined by the candidate set). The time permutation of E-018 is valid for its own null but tests association with the observed order, not drift in the agent. Fold-seed ranges are sensitivity; 5/180 is limited calibration. The influence note now gives the signed sum and the absolute-contribution share. No further drift runs. | D-035 |
| **R2-08** Recovery | **Accepted** | Nothing to add to the reviewer's reading. The family-level restriction for `gpt1` rests on the instability of the real DEV estimates (E-019), not on the simulation alone; the omitted-nonlinearity scenario shows misspecification in one case, not a general halving of accuracy. The benchmark is reported as four scenarios with provenance and is not extended. | `docs/RECOVERY_BENCHMARK.md` unchanged |
| **R2-09** Transfer protocol | **Accepted, with one correction to my own draft** | My draft called the log-score contrast "biased" under the random-choice null. That was wrong: the log score is a proper score and its expected deficit for a sharp model is the KL divergence, as the reviewer says; what fails is reading the contrast as *similarity*. Protocol v1.0 says so. Implemented: predeclared primary sources (`gpt0/selected`, `gpt1/selected`, both the `both` representation — the freeze refuses anything else); rank contrasts under every fixed representation; tie-averaged ranks in scoring and power; readings generated by code with the reviewer's wording; "closer to" requires positive alignment and a favourable contrast; non-detection is "no detectable alignment", never a third objective. Where the reviewer left a choice open (multiplicity), the three primary statements are one family read with Bonferroni-adjusted intervals, nominal intervals alongside. Refreshed power (E-024): under random choices a "closer to" reading occurs in 0.8 % of simulations. | D-034; D-037; protocol v1.0; E-024; three tests |
| **R2-10** sim1 | **Accepted** | Reading adopted as corrected by the reviewer: a counterexample to inferring drift from the tested model gain; association with observed order, not a causal temporal structure; for the GPT traces "no evidence of drift in the tested models", not stationarity. The optional top-two-gap plot is not made (not a blocker; scope). | D-035 |
| **R2-11** Primary explanation | **Accepted** | Raw `gpt0` as explanation model, selected model as prediction primary. The 95 % vs 68 % leader share is a stability diagnostic and compares an 11-column with a 22-column competition; it is not a probability that the feature is "true". The `ridge_dark` ablation of the raw `gpt0` model becomes a predefined held-out comparator, fitted on DEV and applied without refitting. `gpt1`'s display model is read at family level; raw-model signs are not carried over to it. | D-033; `docs/FINAL_EVAL_PROTOCOL.md` |
| **R2-12** D-032 | **Accepted** | See R2-07. D-024 and D-032 stay on record; D-035 is a new entry. | D-035 |

**P0 items (reviewer's list of four, the lead's list of eight):**

| # | Item | Done by | Test / evidence |
|---|---|---|---|
| 1 | Negative-index hole; step range, dtype and trace-name validation | `dataset._validated_steps`, trace check in `load_choices` and `io._load_raw` | `test_invalid_step_arrays_are_rejected`, `test_negative_index_cannot_reach_a_locked_label`, `test_unknown_trace_is_rejected` |
| 2 | Freeze verification beyond existence | `dmf.protocol.verify`: schema, status, authorising decision, seal, model and role consistency, data hash | `test_gpt2_needs_a_valid_record_not_just_a_file`, `…rejects_defective_records` (7 cases), `…rejects_unsealed_and_altered_records`, `…rejects_changed_data`, `test_locked_steps_need_a_valid_final_record` |
| 3 | Candidate reading separated from label validation; access status recorded accurately | `io.load_candidates` / `io.load_selections`; `reports/label_access_log.jsonl`; corrections in `EXPERIMENT_LOG.md`, `DATA_AUDIT.md` §0 | `test_candidate_loading_never_reads_selection_fields`, `test_label_validation_is_scoped_to_the_requested_steps`, `test_valid_gpt01_record_unlocks_gpt2_dev_only_and_logs_the_read` |
| 4 | Freeze and verify parameters, columns and order, config, protocol, data and code hashes | `scripts/freeze_gpt01.py` (record contents, clean-tree and data checks); strict mode of `protocol.verify` | `test_strict_verification_detects_changed_files` (3 files × edit and delete) |
| 5 | Rank contrasts under fixed representations | `run_gpt2_transfer.tables` → `sensitivity_fixed_representation` | `test_transfer_tables_report_rank_contrasts_for_every_fixed_representation` |
| 6 | One tie rule for evaluation and power | `scipy.stats.rankdata` in both | `test_ranks_average_ties_in_scoring_and_in_the_power_simulation` |
| 7 | No silent overwrite of transfer results | `protocol.write_once` (atomic, fails if the file exists); the script also exits early | `test_write_once_never_overwrites` |
| 8 | Optimiser convergence checked and recorded | `choice.fit_report`; E-023 | `test_fit_records_optimiser_status_and_warns_when_not_converged` |

All protected-label tests run on fabricated traces in a temporary directory (`tests/conftest.py`). Test count: 58.

**Rejected points:** none. One point corrects my own draft more strongly than the reviewer put it (R2-09, "biased"); two go one step further than asked (R2-04: the `gpt2` explanation rule fixed before its labels are read; R2-02: both the multi-start and the anchor check were run, and the comparator was also relabelled). Two optional suggestions were not taken up, for scope: a chronological inner-tuning sensitivity run (R2-01) and a top-two-gap plot for sim1 (R2-10).

## Round 3 — `gpt2` DEV results and the final-evaluation protocol

- **Purpose:** the separate review that D-012 and D-036 require before any LOCKED label is read, and a check of how the round-2 conditions were met.
- **Package:** `BeyondVision_Review_Round3.zip`, built by `scripts/make_review_package.py --round 3` from a committed state; manifest inside the ZIP and in `docs/reviews/round3/`.
- **Key files:** `docs/FINAL_EVAL_PROTOCOL.md`, `scripts/freeze_final.py`, `scripts/run_locked_eval.py`, `src/dmf/final.py`, `reports/final_eval_preview.json`, `reports/locked_eval_dryrun.json`; `src/dmf/protocol.py`, `src/dmf/dataset.py`, `src/dmf/io.py`, `tests/test_protocol.py`, `tests/test_final.py`; `docs/GPT2_TRANSFER_PROTOCOL.md`, `reports/frozen/gpt01_content_models.json`, `reports/gpt2_transfer_dev.json`, `reports/gpt2_own_dev.json`, `reports/label_access_log.jsonl`; `reports/optimizer_checks_dev.json`, `reports/feature_probe_synthetic.json`, `reports/explanation_models_dev.json`; `docs/EXPERIMENT_LOG.md` (E-022 … E-027), `docs/DECISION_LOG.md` (D-033 … D-038), this log's round-2 responses; `README.md`; `reports/figures/`.
- **Suggested prompts:**
  1. P0 items: is the label guard now sound? Is there any remaining path by which code in this repository could read a `gpt2` or LOCKED selection without a valid record, and is "logical protection, not cryptographic isolation" an accurate description?
  2. Was the `gpt2` transfer executed as the approved protocol says — freeze committed first, one run, readings generated by code — and are the readings reported without embellishment? In particular: is "negative alignment" with the `gpt1` model stated with the right caution, given that its sign changes with the representation?
  3. `gpt2`'s own model: is the explanation representation (display) the outcome of the pre-fixed rule, and is the family-level statement the right level given that the bootstrap leader (`grad_mean`) and the drop-one/alone leader (`lap_var`) disagree?
  4. `docs/FINAL_EVAL_PROTOCOL.md`: is the evaluation executable without judgement? Are the primary endpoints, the four confirmatory contrasts, their directions and the reading rules fixed tightly enough, and is anything still open to post hoc choice?
  5. Is it acceptable to keep `gpt0_ridge_dark_ablation` confirmatory when its best-case power at 30 decisions is 33 % (E-027), given that this is stated in advance?
  6. Is a single Bonferroni family of four for the contrasts, separate from the family of three for the top-1 endpoints, a defensible structure?
  7. `scripts/freeze_final.py` and `scripts/run_locked_eval.py`: any way the record could differ from the reviewed preview, or the evaluator could score something other than the stored predictions?
  8. The scaled pooling model is start- and anchor-dependent (E-023). Is "limited comparator; conclusion holds under both anchors" sufficient, or should it be dropped from the report?
  9. Wording of the three behavioural summaries in `README.md` — do any of them claim more than E-019, E-026 and `reports/explanation_models_dev.json` support?
  10. What limitations should the final abstract state that the README does not?

### Round 3 — report received

- **Report:** `docs/reviews/round3/PEER_REVIEW_ROUND_3.md` (2026-12-16), on the package built from commit 446b507. Disposition: core research and DEV results accepted; the final evaluation conditionally approved, subject to a pre-access checklist and the lead's explicit authorisation; no further model search requested.
- **Lead's decisions on it:** D-039 (three open points), D-041 (authorisation of the freeze and one evaluation), D-042 (record of the evening of 15 December). Implementation: D-040. Checks: E-029.
- **What the reviewer did with data:** re-scored the already released `gpt2` DEV transfer and reran the `gpt2` DEV nested CV in a scratch copy of the package, with its own reader for the image file. This was a re-computation of DEV results outside this repository; it is not a second run of the one-off transfer command, and `reports/gpt2_transfer_dev.json` is unchanged (same file as in commit 2200a41). The reviewer states that it extracted and scored no LOCKED selection. Its numbers match ours to the digits it gives. As in earlier rounds, agreement between the reviewer and this project is not counted as evidence about the traces.

### What was checked rather than taken on trust (round 3)

| Reviewer's statement | Check | Result |
|---|---|---|
| The legacy audit script touches `selected_candidate`, `selected_patch`, `position` of every step | Read `scripts/audit_data.py` | Correct: two all-step boolean checks (already listed in `DATA_AUDIT.md` §0) were still in the code and would run again on any rerun. Restricted (D-040 a); not rerun |
| "0 in every false scenario" is wrong: 7 / 400 false confirmations of the rank contrast under uniform choice | `reports/locked_eval_dryrun.json`, rerun | Correct: confirmed 7 / 400 (1.75 %, exact 95 % interval 0.7–3.6 %), reversed 2 / 400, against 0.625 % per tail. My draft sentence was wrong. P(≥ 7 of 400 at 0.625 %) = 0.014, so the bootstrap on 30 steps is probably somewhat anti-conservative here |
| P(X ≥ 5) = 0.0156355101, P(X ≥ 4) = 0.0607715613 | `scipy.stats.binom.sf` | Both reproduced to the digits given |
| A NaN can defeat a max-difference check | Read the code; test | Correct for the comparison itself (`max` of an array with NaN propagates NaN, and `NaN > tol` is false). A sealed record cannot hold NaN or ±inf (`protocol.seal` serialises with `allow_nan=False`; tested), so the route was closed one step earlier, but only by accident of the JSON settings. Explicit key, shape and finiteness checks added |
| Preview hashes stale for three files | `freeze_final.stale_hashes` on the reviewed preview | Correct: the preview of b491dfb predates the last edits of `run_locked_eval.py`, `final.py` and the protocol. Preview rebuilt; the freeze now refuses a stale preview |
| The result-file check does not stop a retry after a crash | Read the code; mock test of an interrupted run | Correct. Attempt marker added; the interrupted mock run cannot be repeated |

### Responses to R3-01 … R3-10

| # | Reviewer's point | Disposition | Response / evidence |
|---|---|---|---|
| **R3-01** | Guard adequate as a logical safeguard for the main pipeline; the legacy audit script is a remaining path; `io.load_selections` is a low-level bypass by design; README's "only through" is unconditional; the notebook must not be run on the full traces | **Accepted** | `scripts/audit_data.py` drops the protected fields on loading, checks only steps 0–69 of set A, and cannot overwrite the audit summary (D-040 a; test `test_audit_script_drops_protected_fields_of_gpt2_and_of_locked_steps`, mock data). It was **not** executed after the change. README "Label protection" now says which code path is guarded and lists the known limits, including two the reviewer did not name: the first-day histogram of the selected index over all steps, and the reproduction of the notebook's all-step accuracy on `simulated3`. No script in the repository executes the notebook (searched `src/`, `scripts/`, `tests/`). `io.load_selections` stays callable; stated |
| **R3-02** | Transfer: execution order consistent; exact single invocation cannot be proved from the archive; say "no robust positive transfer among the designated models"; reverse transfer descriptive | **Accepted** | README reworded with both models' numbers and the representation dependence of the `gpt1` sign. "Run once" is supported by the script's refusal to rerun, the write-once result and one access-log line with that purpose; it is not provable from an archive, and the README does not claim more than "run once, with models and readings frozen beforehand" |
| **R3-03** | `gpt2` explanation: display by the pre-fixed rule; family-level reading; no switch of primary model; no ceiling claim | **Accepted, no change needed** | Roles unchanged (D-033, D-039). "Why is not known" stays in the README |
| **R3-04** | Protocol: endpoints and contrasts are enumerated and implemented; keep them; add baseline, preview binding, attempt protection, small-sample reporting | **Accepted** | D-039, D-040. The rebuilt preview differs from the reviewed one only by the baseline (one comparator, one row per trace, two prediction matrices) and by descriptive fields; models, roles, contrasts, families and all 46 earlier matrices are identical (E-029) |
| **R3-05** | Keep the curvature ablation confirmatory; 33 % is scenario-specific; non-confirmation is not evidence of no effect | **Accepted** | Protocol §4 and §6 point 2 reworded; D-039 (1) |
| **R3-06** | Two separate families are defensible; state assumptions; Wilson nominal; bootstrap approximate; no global 5 % claim; the "0 in every false scenario" sentence is wrong | **Accepted; one addition of my own** | Protocol §3, §4, §6 point 3 corrected, with the counts. Addition: an exact uniform-rank test is reported next to the rank contrast as a sensitivity check fixed before any label (in the dry run under random choices it fell below the one-sided level in 5 / 400 against the bootstrap's 7 / 400). It never changes the reading: replacing the pre-specified inference now, after a simulation, would itself be a post hoc change |
| **R3-07** | Stale preview hashes; freeze compares five sections only; validate keys, shapes, finiteness and the analysis; attempt marker; preflight on synthetic labels; per-step output | **Accepted; one deviation in form** | D-040 b–e. Deviation: the per-step data are in a separate write-once file, hash-bound to the result, not inside the result file — they contain LOCKED labels and the lead's packaging rule excludes derived data with protected labels. Mock tests: complete run; refusal of a second run; interrupted run not repeatable; eight kinds of defective record refused before the marker and before any read; dirty tree and missing record refused. Environment recorded in the record |
| **R3-08** | Scaled model: limited DEV-only comparator with caveat, or drop from the headline figure | **Accepted** | Kept as a DEV-only comparator with the start/anchor caveat (E-023); it is not part of the LOCKED analysis and will not appear in the headline figures or the abstract's numbers |
| **R3-09** | README: transfer statement too broad; "every held-out candidate overlaps" → measured 94–95 % within 5 px; `gpt0` "lower brightness" is a secondary conditional association; `gpt1` display mean is relative to each patch's stretch | **Accepted** | All four corrected in `README.md`. The same wording rules apply to the final README, abstract and video |
| **R3-10** | Limitations for the abstract | **Accepted** | Carried into the final abstract and README after the evaluation: one image with dense spatial reuse; 70 / 30 decisions; unknown prompt, display and history; DEV-guided feature and model choices; collinear features; no causal, physical or true-reward identification and no noise ceiling; early limited label exposure; approximate uncertainty; recovery benchmark is a method check; transfer across runs is not transfer to new samples |

### Points this round uncovered that the reviewer did not raise

1. **The `simulated3` baseline row is not blind.** The notebook's mean-intensity accuracy on `simulated3` over all 100 steps (1 %) is published by the organisers and was reproduced on day 1; with the DEV count known, the LOCKED count of the new baseline row for that trace is determined. Stated in the protocol §3. It affects one descriptive row of one simulated trace and no model.
2. **The decision-id check was only a prefix test, and my first replacement was still too loose** (a row that merely mentioned the authorising row passed). It now requires the authorising title and the lead's approved status; tested.
3. **`README.md` said the organisers' notebook "has not been executed"** in my first correction; what can be verified is that no script executes it. Reworded to the verifiable statement.

## Round 4 — final conclusions and deliverables (to send)

- **Purpose:** after the single LOCKED evaluation (E-030), a check that the conclusions and the deliverables say what the results support. No new analysis is requested; nothing in the models, roles or metrics may change (D-041).
- **Package:** `BeyondVision_Review_Round4.zip`, built by `scripts/make_review_package.py --round 4` from a committed state. `reports/locked_eval_per_step.json` is left out because it contains the LOCKED labels.
- **Key files:** `reports/final_results.md`, `reports/locked_eval.json`, `notebooks/final_report.ipynb`, `README.md`, `docs/ABSTRACT.md`, `docs/VIDEO_SCRIPT.md`, `reports/figures/final_*.png`, `docs/FINAL_EVAL_PROTOCOL.md`, `configs/final_eval_frozen.json`, `reports/locked_eval_attempt.json`, `reports/label_access_log.jsonl`, `docs/EXPERIMENT_LOG.md` (E-029, E-030), `docs/DECISION_LOG.md` (D-039 … D-042).
- **Suggested prompts:**
  1. Chain of custody: does `reports/locked_eval.json` name the seal of `configs/final_eval_frozen.json`, does that record name the preview's seal and match the packaged code, protocol and configuration, and does the access log show exactly ten LOCKED reads in one run? Is anything in the package inconsistent with "frozen first, evaluated once, nothing changed afterwards"?
  2. Do the numbers in `README.md`, `docs/ABSTRACT.md`, `docs/VIDEO_SCRIPT.md` and the notebook's reading paragraphs all match `reports/locked_eval.json`? Please list any number that does not.
  3. Is "all three GPT traces are predicted above chance on held-out decisions" stated with the right qualifications (30 decisions, wide intervals, same image, lower than the DEV estimates, over-confident models)?
  4. Are the three behavioural descriptions worded at the level the evidence supports — `gpt0` one leading feature with a confirmed ablation, `gpt1` direction and families only, `gpt2` the edges family — and is anything in them a claim about mechanism, physics or the agent's reasoning?
  5. "All four pre-specified statements were confirmed": is that reported without overstatement, in particular the `gpt0` ablation whose simulated power was 33 %, and the approximate nature of the bootstrap intervals?
  6. Transfer: is "each trace is ranked above chance only by its own model" a fair summary of the 3 × 3 table, given that only one of the six cross-trace values was a pre-specified statement and two of the intervals include 0?
  7. Is the unplanned observation that `gpt1`'s raw model scored more top-1 hits (10 / 30) than its pre-specified prediction model (7 / 30) disclosed adequately, and is it right not to act on it?
  8. The organisers' mean-intensity baseline scores 9 / 30 on `gpt2`. Is that reported prominently enough, and does any text imply more separation between the model (14 / 30) and that baseline than 30 decisions can show? (No test of that difference was pre-specified.)
  9. Are DEV and LOCKED numbers kept apart everywhere, including figure captions?
  10. Abstract and video: anything missing that a judge would need, or anything that should be cut to stay within two pages and two minutes?

### Round 4 — report received

- **Report:** `docs/reviews/round4/PEER_REVIEW_ROUND_4.md` (2026-12-16), on `BeyondVision_Review_Round4.zip` (commit 55b1114). Disposition: scientific pass; publication and packaging conditional on three release checks; no change to frozen results, code, labels, roles or endpoints; no further full review.
- **Lead's decisions:** D-043 (modelling closed; delivery work; nothing pushed, published or submitted without the lead). Implementation: D-044. Checks: E-031.
- The reviewer did not have the per-step file or the raw labels and did not recount choices or re-bootstrap intervals; its agreement with the tables is agreement between the summary file and the documents, which is what was asked.

### What was checked rather than taken on trust (round 4)

| Reviewer's statement | Check | Result |
|---|---|---|
| One-sided binomial probabilities 0.003282485595, 0.000573488987, 4.13714057349 × 10⁻¹¹ | `scipy.stats.binom.sf(k − 1, 30, 0.05)` | Reproduced to the digits given (E-031). They are unadjusted p-values compared with 0.05 / 3; the README heading said "Bonferroni, 3 traces" without saying which — corrected |
| `freeze_commit` in the result is the source commit the record was built from (bd02b08), not the commit that contains the record (abbf351) | `reports/locked_eval.json`, `git log` | Correct. bd02b08 = code state; abbf351 = commit containing the sealed record, and the commit the evaluation ran at; c807913 = commit containing the result. The export manifest lists the three with these descriptions |
| In a clean extraction: 65 passed, 6 failed, 12 errors | Copied the tracked files without `data/` and the per-step file to an empty directory and ran the suite | Reproduced exactly. The 18 tests read `data/`. They are now skipped when `data/` is absent (73 passed, 18 skipped in the same copy with the new tests) |
| `make_final_report.sources()` needs the per-step file unconditionally; README commands and the notebook's first cell fail in a label-free copy | Ran both in the clean copy | Correct. Aggregate mode added and tested in the clean copy (D-044 a, b) |
| Two cross-trace nominal intervals include zero; DEV `gpt1` raw model on `gpt2` was positive | `reports/locked_eval.json`; E-025 | Correct: `gpt1` model on `gpt0` [−0.135, 0.058], `gpt2` model on `gpt1` [−0.144, 0.077]; DEV `gpt1` raw on `gpt2` +0.083 [0.026, 0.141] |
| Abstract 975 whitespace-delimited tokens; narration 285 words | Counted | Correct. Now 761 tokens including table markup (713 words; 2 pages A4 at 10.5 pt with room to spare) and 251 words |
| The per-step file is in the local Git history, so removing it from HEAD or ignoring it does not make the repository pushable | `git log --all -- reports/locked_eval_per_step.json` | Correct: added in c807913 |

### Responses to the ten questions and R4-release-1 … 3

| # | Reviewer's point | Disposition | Response / evidence |
|---|---|---|---|
| **Q1** | Chain of custody: pass, as archive evidence rather than proof of every historical action; keep sealed records byte-for-byte | **Accepted** | No sealed or hashed file was edited in this round; strict verification of both records passes after it (E-031). The limits of what an archive can prove are already stated in the README ("Label protection") |
| **Q2** | Numbers consistent; say "raw one-sided p-values compared with the Bonferroni threshold 0.05 / 3"; a pooled 27 / 90 would be descriptive only | **Accepted** | README table row, notebook section 1 and the abstract table now say "unadjusted" and name the threshold. No pooled figure is used anywhere |
| **Q3** | Above chance: pass; state the uniform-independence null, 30 decisions, nominal Wilson intervals, same image; over-confidence is apparent on a small sample, not a general calibration defect; the two families give no joint guarantee | **Accepted** | README (after the accuracy table; "Limits"), both notebooks (sections 1 and 8), abstract ("Small samples") |
| **Q4** | `gpt0`: curvature proxy, not a line or wall detector; `gpt1`: family-level association; `gpt2`: edges and lower spread **within the per-patch rescaled representation**; ablations show predictive contribution, not mechanism | **Accepted** | The earlier wording "low overall contrast" for `gpt2` could be read as absolute contrast in the image; its explanation model uses the rescaled patch, where `std` is spread relative to the patch's own range. Reworded in README, abstract, both notebooks, video script and the slide notes. The sealed protocol and the result files keep their wording (D-043 point 2) |
| **Q5** | Four comparisons: pass; say "met their held-out confirmation criterion"; 33 % power estimate unchanged by the outcome; intervals approximate and conditional | **Accepted** | Wording changed in README, abstract, notebooks, slide 7 and narration. The generated reading strings in `reports/locked_eval.json` and `reports/final_results.md` ("confirmed on held-out decisions") are the pre-specified labels and are not edited |
| **Q6** | Transfer: descriptive apart from one cell; no "not one agent with one taste"; prefer "only the own-model point estimates were above chance"; do not imply absence of shared components | **Accepted** | Figure title changed (D-044 g); README paragraph, notebook section 6, abstract and narration rewritten; the video line is now "The runs show different revealed preference patterns" |
| **Q7** | `gpt1` raw 10 / 30 against 7 / 30: report, do not switch | **Accepted, no change of substance** | Kept in README, abstract and notebooks with the lower log score |
| **Q8** | Baseline 9 / 30 on `gpt2`: descriptive gap, not tested; include the counts in abstract and video | **Accepted** | Abstract table row and sentence; README sentence under the accuracy table and a limit; slide 4 shows the baseline bars with "not tested" in its footnote; narration names the counts and "a gap we did not test" |
| **Q9** | DEV and LOCKED kept apart; keep the rule's failure and the simulated traces as limits; legends legible in crops | **Accepted** | The rule's failure is now also a README limit. Video slides are drawn for 1920 × 1080 with the partition named in every title, subtitle or legend; slide 7 shows DEV in grey and LOCKED in black with both named in the subtitle |
| **Q10** | Abstract to 650–750 words; narration 235–255 words; schematic and 70 / 30 timeline; show the four values; larger text | **Accepted** | `docs/ABSTRACT.md` (713 words), `docs/abstract/` (`.docx`, `.html`, `.pdf`); `docs/VIDEO_SCRIPT.md` (251 words); `reports/video/` nine slides including `02_model.png`, `03_protocol.png`, `07_contrasts.png` with the four values |
| **R4-release-1** | Do not push the existing history; separate clean export from an audited allowlist; a label-free copy is not a data-free copy; document commit ids as provenance; inspect before any push | **Accepted; one extension** | D-043 point 3, D-044 c. Extension: two profiles, because the choice between an access-controlled and a public location is still open and the two need different contents. Nothing is pushed. The research repository is untouched by the export script |
| **R4-release-2** | Aggregate reporting mode that needs neither the per-step file nor raw data; distinguish viewing, aggregate reconstruction and full authorised reconstruction; test in a clean directory; declare Jupyter if used; add new files, do not edit frozen inputs | **Accepted** | D-044 a, b, d; README "Viewing and reproducing"; E-031. `requirements-notebook.txt` declares Jupyter. A fresh-environment run of the aggregate notebook in Jupyter is recorded in `docs/SUBMISSION_CHECKLIST.md` |
| **R4-release-3** | Check the submission instructions and deadline; judges' access; no publishing without the lead; Google Docs summary, PDF backup, two-minute video | **Partly done; the rest is the lead's** | The official files in the repository give no submission procedure (searched `1.3_README.md`, `Introduction.md`); the challenge repository linked from `1.3_README.md` was read on 2026-12-16 by an automated fetch: public, MIT licence file, no submission instructions, no deadline, no statement on data sharing found. The lead confirms the portal and the rules (as agreed on 15 December). Everything that can be prepared without that is in `docs/SUBMISSION_CHECKLIST.md` |

### Points this round uncovered that the reviewer did not raise

1. **Leaving out the per-step file does not make a copy free of held-out choices.** `final_preference_maps.png` marks where all 30 held-out picks of each trace lie on the image; `final_chosen_vs_predicted.png` shows the chosen patch for steps 70–81 of each trace; `notebooks/final_report.ipynb` embeds both. These were in the round-4 review package, whose notes said the per-step file was left out "because it contains the LOCKED labels" — true of that file, but the package as a whole did contain held-out choices in figure form. The figures were made after the evaluation, as deliverables the lead asked for, so nothing was exposed before the test; the point is about distribution. The export script therefore classifies every image and notebook, and the `public` profile drops these files, the video slide `06_maps.png` and the full notebook.
2. **The freeze record's `locked_predictions` are model outputs for the held-out candidate sets, not labels**, and stay in both profiles; together with the organisers' data they let a reader recompute any score, which is intended. Stated in the export manifest.
3. **A fresh Git repository made from the export carries the committer's name and e-mail address.** Stated in the manifest and the checklist; it matters only for a public push.
4. **Test count in the documents:** 83 → 91 after the tests of the aggregate mode and the export (`tests/test_report_and_export.py`); README updated.
5. **Two tracked run logs (`reports/gpt2_transfer_dev.log`, `reports/gpt2_own_dev.log`) end with the absolute path of the project folder on the research machine** (a "wrote …" line). They were in the round-3 and round-4 review packages as they are. The research copies are not edited (the transfer log belongs to a result that is never rewritten); the export replaces the absolute path by a relative one and lists the two files as changed.

## Presentation review — final delivery material (to send)

**Scope (D-045).** Not a fifth scientific round: the reviewer reads the finished material as a judge who knows microscopy and machine learning but not this project, and comments on communication and visual design. Results, frozen models, protocol and wording are as committed; abstract, narration and slides are not edited before the review's suggestions arrive.

**Package:** `BeyondVision_Final_Presentation.zip` (project root, git-ignored), built by `scripts/make_presentation_package.py`; manifest copy in `docs/reviews/presentation/PRESENTATION_MANIFEST.md` (commit, counts, shot table, figure conclusions, content classes, open items, known issues, per-file hashes).

**What the package contains that a public copy would not:** `reports/video/01_title.png`, `reports/video/06_maps.png`, `reports/figures/final_preference_maps.png` and `reports/figures/final_chosen_vs_predicted.png` show the organisers' AFM image or patches; the last three also show held-out choices. They are included because the lead asked for all nine slides and all six figures for this internal review. The step-by-step file is not included.

**Counted for the manifest (no experiment):** abstract 713 words (761 whitespace-delimited tokens), PDF 2 pages; narration 251 words over a 1:56 shot list, the pace a shot needs ranging from 100 to 158 words per minute; nine slides of 1920 × 1080 pixels; six figures at 200 dpi, PNG only (no vector version exists).

**Left as it is on purpose:** `README.md` and `docs/SUBMISSION_CHECKLIST.md` say 91 tests. That is the count in the two submission copies (built from `d34c682`); the research repository has 94 after the three tests of the packaging script. Both files are part of the package under review and are not edited now; the count is updated when the copies are rebuilt after the review.

### Presentation review — report received and response (D-046)

The reviewer's findings reached this project as the lead's instruction "Final Presentation & Submission Refinement" (no separate report file). File integrity was confirmed by the reviewer; the science was judged complete and the material too close to a conventional academic report for a two-minute competition video.

| Point | Response | Where |
|---|---|---|
| One title and subtitle; Discover / Explain / Validate | **Accepted** | slides (section label on every slide), abstract, README, video script |
| Slide 1: research question, the four facts, shared candidates of `gpt0`/`gpt1`; public alternate | **Accepted** | `01_title.png` shows one development decision with both runs' picks on the same 20 candidates; `01_title_public.png` is a marked schematic |
| Slide 2: flow and formulas, 11 / 22 features, relative probability among 20 | **Accepted** | `02_model.png` |
| Slide 3: 70 / 30, simplified steps, no absolute statement on label access | **Accepted** | `03_protocol.png` says "not used to build or select models" and "evaluate once"; the earlier "labels opened once" is gone |
| Slide 4: three numbers as the focus; chance, baseline, intervals; significance against chance only | **Accepted** | `04_accuracy.png` |
| Slide 5: three cards, visual examples with source stated | **Accepted** | `05_rewards.png`; examples are label-free model output from the organisers' image, so the slide has an alternate `05_rewards_public.png` |
| Slide 6: keep the maps, improve layout and legend; public alternate | **Partly** | legend, labels and text are new; the maps themselves could not be redrawn or enlarged without the step-by-step file of held-out choices, which the lead's boundary excludes, so the earlier panels are reused. `06_maps_public.png` shows counts only |
| Slide 7: four comparisons, two scales kept apart, about 15 s | **Accepted** | `07_contrasts.png`; 15 s in the shot list |
| Slide 8: 3 × 3 matrix, diverging scale centred on 0, pre-specified cell marked | **Accepted** | `08_transfer.png`; the text keeps "shared preference components are not excluded" |
| Slide 9: dark closing slide with 3 / 3, 4 / 4, contribution and scope; no invented link | **Accepted** | `09_limits.png` |
| Narration 220–230 words, 110–120 s, no shot above 145 words per minute, continuous and per shot, replacement sentences | **Accepted** | `docs/VIDEO_SCRIPT.md`: 229 words, 113 s, 108–134 words per minute |
| Abstract: limited revision, result figure, label wording, two pages checked on the PDF | **Accepted**, with one difference | `docs/ABSTRACT.md` (863 words), `docs/abstract/`. The figure stands at the foot of page 1, next to the sentence that cites it, not on page 2 |
| README opening for a judge; test counts by version | **Accepted** | `README.md` |
| No AI-assistance statement added | **Followed** | nothing added; records unchanged |

**Checked by rendering, not assumed:** every slide and alternate was rendered and looked at after each change (overflowing footnotes, overlapping labels on slides 2, 6, 7, 8 and 9 were found this way and corrected); both pages of the abstract PDF were rendered and looked at.

**One request stopped at the boundary.** The first attempt to render the slides would have redrawn slide 6 through the route that opens `reports/locked_eval_per_step.json`. It did not run. The slide script was then changed so that it reads the summary files only and never opens that file; slide 6 uses the panels of the previous render.
