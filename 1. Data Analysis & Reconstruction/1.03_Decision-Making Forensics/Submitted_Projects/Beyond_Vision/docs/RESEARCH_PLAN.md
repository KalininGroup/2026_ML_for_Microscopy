# Research Plan — Decision-Making Forensics (Challenge 1.3)

- **Team:** Beyond Vision (individual entry) · **Hackathon:** ML for Microscopy 3, 15–17 Dec 2026
- **Version:** 0.2.1, 2026-12-15 (evening) · **Status:** approved by the project lead with review-round-1 revisions; implementation in progress. v0.2.1 adds §11 (status after milestone 2) and leaves §0–§10 as written, apart from the companions line and §10
- **Supersedes:** v0.1 (`docs/archive/RESEARCH_PLAN_v0.1.md`), which keeps the full comparison of ten candidate approaches and the critique of the preliminary workflow
- **Companions:** `DATA_AUDIT.md`, `DECISION_LOG.md` (D-012 … D-032), `EXPERIMENT_LOG.md` (E-001 … E-021), `REVIEW_LOG.md`, `RECOVERY_BENCHMARK.md`, `GPT2_TRANSFER_PROTOCOL.md` (draft)

Labels: **[O]** official requirement · **[V]** verified by code · **[D]** DEV-only result (model-selection evidence, not independent validation) · **[A]** assumption · **[?]** unresolved.

---

## 0. What changed since v0.1

| Change | Source |
|---|---|
| Independent per-trace models are a *baseline*, compared with shared, scaled and partially pooled models. Claims are about predictive heterogeneity, not latent objectives or prompts. | R2, D-014 |
| Feature library cut to 11 content features in 4 families, fixed before fitting. | R4, D-015, D-020 |
| Nested step-grouped CV for every quoted DEV number; paired out-of-fold log scores replace likelihood-ratio tests; coefficient intervals from a bootstrap of the whole pipeline. | R4 |
| A frozen evaluation file must exist before LOCKED labels can be read; one batch; enforced in code. | R5, D-012 |
| "Noise ceiling" replaced by "model-implied expected top-1". | R6 |
| Hypotheses H1, H2, H4, H5, H9, H10, H11 reformulated. | R7 |
| All held-out results are "same image, unseen candidate sets". | R8 |
| History features: teacher-forced, chronological folds only, never in the headline model. | R5, D-017 |
| Negative control is random labels through the full pipeline, not "another trace must be at chance". | R11 |
| GPT traces first; hard simulated traces are not chased. | R12, D-019 |
| Deliverables and deadlines added (§9). | lead, D-019 |

---

## 1. The problem and the data in five facts

1. **[O]** An agent picks 1 of 20 AFM patches per step; we must give an interpretable reward function, say which image properties drive it, predict held-out picks (chance 5 %), and state limitations.
2. **[V]** 1,000 decisions = 200 distinct choice problems. `gpt0`, `gpt1`, `sim0`–`sim6` answer the same 100 sets (set A); `gpt2` answers 100 others (set B).
3. **[V]** A patch is an exact 20×20 crop of the globally min-max-normalised Amplitude2ᵀ image; every candidate's coordinates are recoverable. Candidate generation is consistent with uniform random centres, independent of selections.
4. **[V]** Every held-out candidate overlaps at least one training candidate in the image. Nothing here can test generalisation to new image content.
5. **[?]** Unknown: whether the GPT traces share a prompt, model or temperature; what GPT was shown; whether it saw its own history; how accuracy will be judged.

## 2. Model

Working model — a description of behaviour, not a claim about how choices were generated:

```
U_a(x) = β_a · φ(x)            P(agent a picks j at step t) = softmax_j  U_a(x_tj)
```

φ(x) is the standardised content-feature vector of one patch. Ridge penalty on β. Four ways to tie agents together on shared steps (`src/dmf/choice.py`):

| Model | β_a | Meaning |
|---|---|---|
| shared | w | one preference |
| scaled | exp(θ_a) · w | one preference direction, agent-specific sharpness |
| partial | c + d_a, with a separate penalty on d_a | common core plus penalised deviations |
| independent | free | baseline (D-014) |

Not identifiable, whatever the fit **[A]**: utility scale versus noise; anything constant within a set; monotone transforms for a deterministic agent; which of several collinear features "is" the cause; preferences outside this image; internal reasoning. IIA is assumed; one set-context comparator tests it (§5).

## 3. Features (`src/dmf/features.py`, frozen by D-020)

Each feature is a function of one patch only: no pixels outside it, no fitted constants, no labels.

| Family | Feature | Meaning |
|---|---|---|
| intensity | `mean` | overall brightness |
| contrast | `std` | global contrast |
| | `mad` | contrast of the bulk of the patch (ignores thin features) |
| | `entropy` | 16-bin intensity histogram entropy |
| | `dark_tail` | median − 5th percentile |
| | `bright_tail` | 95th percentile − median |
| edges | `grad_mean` | mean Sobel gradient magnitude |
| | `lap_var` | variance of the Laplacian |
| | `ridge_dark` | 95th percentile of positive principal curvature at σ = 1 px (thin dark lines) |
| texture | `stripe_peak` | share of spectral power around the dominant frequency |
| | `coherence` | structure-tensor coherence |

Collinearity is strong inside the contrast and edges families (|r| up to 0.9), so contributions are reported per family and coefficients as stability, not as causes.

Comparators, never part of the headline reward (D-017):

| Comparator | Question |
|---|---|
| Display variant: the same 11 features on per-patch min-max-rescaled patches | Does a brightness/contrast-invariant representation predict better? |
| Distinctiveness: distance from the set centroid in within-set z-scored feature space | Does the rest of the set matter (IIA)? |
| List position: linear index, row and column of an assumed 4×5 layout | Presentation bias? |
| History: distance to the previous / nearest earlier own selection, teacher-forced | Exploration or revisiting, beyond content? |
| Off-stimulus channels | Interpretation aid only (D-016) |

## 4. Hypotheses and where they stand

DEV status is model-selection evidence. Only LOCKED and `gpt2` can confirm anything.

| ID | Hypothesis (as reformulated after R7) | Test | DEV status |
|---|---|---|---|
| H1 | **Predictive heterogeneity:** trace-specific coefficients predict `gpt0`/`gpt1` better than shared ones | paired out-of-fold log scores across the four pooling models | **Supported [D]:** independent − shared +0.398 nats [0.266, 0.517]; independent − partial −0.001 [−0.019, 0.017]. A shared component also exists: shared − uniform +0.147 [0.060, 0.233] (E-013) |
| H2 | `gpt0` prefers an isolated dark ridge **beyond** generic contrast (domain-wall-like; physics unconfirmed) | edges-family ablation; sign and stability of `ridge_dark` with contrast features in the model | **Supported [D]:** `ridge_dark` +1.57 [0.67, 2.14], sign stable in all resamples; edges ablation costs 0.315 nats [0.137, 0.485]; `std`, `mad`, `coherence` negative (E-014) |
| H3 | `gpt1` prefers homogeneous patches | sign and stability of contrast/edge coefficients | **Partly [D]:** `ridge_dark` −, `bright_tail` −, `grad_mean` −, `mean` + are stable in sign, but no single family is individually necessary (E-014) |
| H4 | Striped texture is treated differently from generic contrast | texture-family coefficients and ablation (not counts of rejected stripes) | **Weak [D]:** `coherence` negative and stable for `gpt0`; texture ablation 0.096 [−0.010, 0.200] for `gpt0`, 0.006 for `gpt1` |
| H5 | A per-patch-rescaled representation predicts a GPT trace better than raw intensities — relative predictive evidence for a representation, not a reconstruction of the stimulus | display vs. raw, paired | **`gpt1` yes, `gpt0` no [D]:** +0.239 [0.087, 0.395] vs −0.034 [−0.172, 0.111]. Uncertain interpretation (E-014) |
| H6 | Choices depend on distinctiveness within the set | + distinctiveness | **No detectable effect [D]** |
| H7 | List-position bias | + index terms | **No detectable effect [D]** |
| H8 | History dependence beyond content | + history terms, rolling-origin forecasts | **No detectable effect [D]:** `gpt0` +0.081 [−0.047, 0.208], `gpt1` −0.031; sim0–2 controls ≈ 0 (E-016) |
| H9 | No detectable drift within a trace | content × time interactions; rolling-origin accuracy | **No detectable drift [D]:** `gpt0` −0.085, `gpt1` −0.033 (E-016). The same test gave a false positive on deterministic sim1 → D-024 |
| H10 | Each simulated trace is reproduced by a rule from the tested library | scan + content model | sim0, sim1 (±mean, 69/70) and sim2 (−std, 57/70; 92 % with the content model) yes; sim3–6 only partly (40–58 %). Not pursued (D-019) |
| H11 | Residual unpredictability of GPT traces under the tested models is large | model-implied vs. observed top-1; comparator gaps | `gpt0` 26.9 % observed / 30.0 % implied; `gpt1` 25.4 % / 21.1 % [D]. The recovery benchmark shows a missing nonlinear feature also lowers implied top-1 (E-017), so this says nothing about intrinsic randomness |

## 5. Method validation

1. **Unit tests** (`tests/`, 18 passing): patch↔image identity, LOCKED and `gpt2` guards, fold grouping, feature behaviour on synthetic patches, gradient check, planted-objective recovery, pooling models on synthetic opposite agents, random labels → near chance.
2. **Calibration traces:** sim0–2 through the same pipeline (≥ 90 % nested-CV top-1).
3. **Recovery benchmark (done, E-017):** if a GPT trace behaved exactly as its fitted model, 70 decisions would recover the coefficient direction (cosine 0.88 `gpt0`-like, 0.79 `gpt1`-like) and give near-oracle accuracy on new sets; the leading feature is recoverable for `gpt0`-like (83 %) but not for `gpt1`-like (20 %) objectives (D-025). An objective outside the library loses about half the attainable top-1. Recoverability under simulated assumptions only.
4. **Negative controls:** uniformly random labels through the full pipeline; the full-scan max-statistic null. Transfer between traces is evidence about similarity, not a null.

## 6. Evaluation protocol

### 6.1 Partitions (D-012, D-013)

- DEV = steps 0–69, LOCKED = steps 70–99, synchronised across traces.
- So far there has been no analysis relating a selection to a patch property on LOCKED steps or on `gpt2`, beyond the exposures disclosed in `DATA_AUDIT.md` §0.
- `dataset.load_choices` refuses LOCKED steps until `configs/final_eval_frozen.json` exists, and refuses `gpt2` until `reports/frozen/gpt01_content_models.json` exists.

### 6.2 On DEV

- Folds over steps; a step carries every trace's answer with it.
- Scaling and hyper-parameters are fitted inside training folds; quoted numbers come from nested CV (5 × 5-fold outer, 4-fold inner).
- Model comparisons: paired difference of out-of-fold log scores per step, 95 % bootstrap over steps.
- Coefficients: bootstrap of the whole pipeline; report interval and sign stability.
- Everything on DEV is model-selection evidence.

### 6.3 `gpt2` sequence

1. Freeze `gpt0` and `gpt1` content models fitted on all set-A DEV steps.
2. Zero-shot: score set-B DEV with both frozen models. Reported as "same image, independently drawn sets, separate run".
3. Fit `gpt2`'s own content model on set-B DEV (nested CV), and the three-trace pooling comparison where applicable.
4. Set-B LOCKED waits for the final batch.

### 6.4 Freeze, then one LOCKED batch

`configs/final_eval_frozen.json` will fix, before any LOCKED label is read:

- primary model per GPT trace (content features; representation chosen per D-021 once reviewed) and its hyper-parameter procedure;
- comparators: uniform; best single rule chosen on DEV; shared model; frozen cross-trace transfer; `gpt0`/`gpt1` → `gpt2` zero-shot;
- metrics: top-1 with counts, Wilson interval and exact binomial test vs 5 %; top-3; mean log score; mean rank; model-implied top-1;
- the list of tables and figures;
- SHA-256 of `src/dmf/*.py` and the config.

All LOCKED evaluations run in one script, once. No tuning afterwards. Anything done later is labelled exploratory.

### 6.5 Reading the numbers

- 30 LOCKED decisions per trace: an observed 30 % has a 95 % interval of about 17–48 %. Log score and rank carry more information than top-1.
- "Model-implied expected top-1" is the mean maximum predicted probability. It is what the fitted model expects of itself; it cannot separate omitted features from stochastic behaviour.
- History models are evaluated separately, with chronological folds and teacher-forced features.

## 7. Outputs

Per GPT trace: an objective card (one sentence, formula with standardised weights and intervals, family contributions, DEV and LOCKED metrics, typical hits and informative misses); a content-utility map over all 20×20 windows of the image (content utility only — not choice probability, which depends on the rival candidates); decision sheets for actual vs. predicted picks.

Across traces: the pooling comparison plot (shared vs. individual); the agreement matrix; comparator results as a bias audit.

Wording: "behaves as if", "is predicted by", "domain-wall-like". No statements about internal reasoning. The official summary sentence is completed per trace.

## 8. Limitations to state in the submission

100 decisions per trace, 30 locked · one image; held-out sets reuse training image content · no replicate runs under a known common objective · stimulus format unknown · observational, collinear features · hypotheses about `gpt0`/`gpt1` were formed on DEV · sim3–6 only partly explained · analysis and review both done by LLMs.

## 9. Schedule and deliverables

**Deadlines (D-022, Swedish local time, CET = UTC+1):** official 2026-12-18 05:59 CET; internal 2026-12-17 22:00 CET. Submission portal to be confirmed by the organisers.

**Deliverables [O, as currently understood]:** ≈ 2-minute video · 1–2 page English abstract (Google Docs preferred) · repository or shared-drive link.

| When | Work | Done when |
|---|---|---|
| **Day 1 (15 Dec) — done** | Audit; review round 1; data layer with protocol guards; feature library; rule scan; conditional logit; four-model pooling comparison; per-trace models, ablations, comparators; 18 tests | E-011 … E-015 logged |
| **Day 2 am (16 Dec)** | Review round 2 on code and DEV results; settle D-021. (History, drift and recovery benchmark were finished on day 1: E-016, E-017.) | D-021 decided |
| **Day 2 pm** | Freeze `gpt0`/`gpt1` models → `gpt2` zero-shot on set-B DEV → `gpt2` own model; write `configs/final_eval_frozen.json`; figure code developed on DEV | Freeze file exists, is reviewed, and is committed (D-023) |
| **Day 3 am (17 Dec), until 12:00** | One LOCKED batch; final tables; figures (pooling plot, content-utility maps, actual-vs-predicted sheets) | Results table final; no further modelling |
| **Day 3 12:00–16:00** | Abstract draft (1–2 pages); README; runnable submission notebook; clean-clone reproduction test | One command reproduces every reported number |
| **Day 3 16:00–20:00** | Video: script (≈ 300 words), slides/figures, recording, one retake; final review round on abstract and claims | Video ≤ 2 min, abstract in Google Docs |
| **Day 3 20:00–22:00** | Publish repository, check links from a logged-out browser, submit | Internal deadline met with 8 h margin to the official one |

Scope rules for day 2–3: nothing new enters after the freeze; if day 2 runs late, the recovery benchmark and history analysis are cut before the `gpt2` sequence or the freeze.

Deferred unless the core is finished (D-019): embeddings, mixture models, symbolic search, dashboard, spatially separated test.

## 10. Open items

| Item | Owner |
|---|---|
| ~~D-021: how the raw/display representation is chosen~~ — settled by D-026 (2026-12-15) | done |
| Review round 2 (package sent 2026-12-15); `docs/GPT2_TRANSFER_PROTOCOL.md` to be confirmed before any freeze (D-029) | reviewer → lead |
| D-032: how to state uncertainty of DEV comparisons, replacing the unapproved D-024 | reviewer → lead |
| Questions to the organiser (v0.1 §11) on experimental conditions: not to be sent for now (D-029). Submission portal and assessment procedure: the lead confirms on 16 or 17 Dec | lead |
| Remote repository for the code deliverable (local git done, D-023) | lead to authorise before pushing |

## 11. Status after milestone 2 (2026-12-15, evening)

Lead decisions D-026 … D-029 followed milestone report 2. Sections 0–10 are left as written; where they differ from this section, this section is current.

**Protocol changes**

- Representation (D-026): raw, display and raw + display are a hyper-parameter chosen in the inner CV loop. Controlled comparisons (fixed representation) and optimised prediction (selected representation) are separate experiments with separate meanings.
- D-024 is not a rule (D-027). §4's "false positive on deterministic sim1 → D-024" is superseded by E-018. Proposed reporting standard: D-032.
- Claims (D-028): `gpt1` — direction and families only. `gpt0` — a leading feature may be stated from real-trace evidence (E-019), never from the simulated recovery rate, and stays provisional until LOCKED.
- Sequence (D-029): no freeze and no `gpt2` label until review round 2 is complete and the lead has confirmed `docs/GPT2_TRANSFER_PROTOCOL.md` (draft, D-031). This replaces the timing in §9, row "Day 2 pm"; the order of steps in §6.3 is unchanged.

**Hypotheses — DEV status now** (model-selection evidence)

| ID | Update |
|---|---|
| H1 | Holds under every fixed representation: independent − shared +0.398 / +0.418 / +0.409 nats (raw / display / both); independent − partial ≈ 0 throughout (E-020 A). The shared component is larger under display and both (+0.233, +0.294 over uniform). |
| H2 | Real-trace evidence added (E-019): `ridge_dark` leads in 95 % of bootstrap refits (68 % under raw + display); leaving it out costs 0.236 nats [0.091, 0.374]; alone it is the best single feature. |
| H3 | No stable leading feature for `gpt1` (E-019). Statements stay at the level of direction and families. |
| H5 | `gpt1`: display − raw +0.225 [0.061, 0.391]; `gpt0`: −0.014 [−0.175, 0.151] (E-020 A). With selection inside CV, `gpt1` reaches 35.7 % top-1, `gpt0` 31.7 % (E-020 B). Still "relative predictive evidence for a representation". |
| H9 | No detectable drift for `gpt0`, `gpt1`; time-permutation p = 0.84, 0.66 (E-018). |
| H11 | Unchanged. The recovery benchmark is documented in `RECOVERY_BENCHMARK.md` and is not read as GPT's randomness or as a ceiling. |

**`gpt2` transfer.** Draft protocol with a label-free power simulation (E-021): rank of the chosen candidate is proposed as the primary score, because a confident model unrelated to `gpt2` scores about one nat below uniform on the log score.

**Tests:** 23 passing. **Figures (first versions, DEV):** `reports/figures/`.

**Next, once round 2 is back and the protocol is confirmed:** freeze `gpt0`/`gpt1` → `gpt2` zero-shot on set-B DEV → `gpt2`'s own model → `configs/final_eval_frozen.json` → one LOCKED batch (17 Dec, by 12:00 CET) → abstract, README, video.

## 12. Status after review round 2 (2026-12-15, night)

Review round 2 (`docs/reviews/round2/PEER_REVIEW_ROUND_2.md`) approved the core method; the lead's decisions are D-033 … D-036 and D-038. Sections 0–11 are left as written; where they differ from this section, this section is current.

**Protocol changes**

- **Two roles per trace (D-033).** Explanation model: `gpt0` raw 11 features; `gpt1` display 11 features, read by family and direction. Prediction model: representation and penalty chosen by inner CV. Frozen and evaluated separately; never redefined after LOCKED results.
- **`gpt2` transfer (D-034, protocol v1.0).** Rank of the chosen candidate is the primary score of the transfer study; three primary statements read with Bonferroni-adjusted intervals; top-1 stays the accuracy measure of the prediction task. §6.3 and §11's "draft" are superseded.
- **Reporting DEV comparisons (D-035).** Descriptive: interval (conditional on folds and models), influence note, fold-seed range as sensitivity; permutation p-values only for a stated null with exchangeable units. No threshold. D-024 stays rejected.
- **Label protection (D-036, D-037).** A freeze record must be valid, not merely present; candidate loading never touches selection fields; protected reads are logged. Earlier statements that protected labels were "never read" are corrected in `EXPERIMENT_LOG.md`: a silent range check had touched every selection.
- **Sequence (D-036).** P0 fixes → commit → freeze → one `gpt2` DEV transfer → `gpt2`'s own model → final-evaluation protocol and script, reviewed separately → LOCKED. This replaces D-029.

**Wording changes**

- §3 and H2: `ridge_dark` is a positive-curvature (dark-valley) proxy and `stripe_peak` is spectral concentration (D-038, E-022). H2 now reads: "`gpt0` behaves as if it prefers candidates with strong positive-curvature structure — dark valleys between brighter bands, edges — beyond generic contrast." "Domain-wall-like" is dropped unless the organisers confirm the physics.
- H1: "independent beats shared under every fixed representation; partial vs independent is inconclusive; a single shared scoring function still beats uniform". Not "a small shared component", not shared or different internal goals.
- H8: one-step conditional prediction with teacher-forced histories; inner tuning is not chronological; not a headline.
- H9: "no evidence of drift in the tested models", not stationarity. The sim1 result is a counterexample to reading the tested model gain as drift (E-018).
- The scaled pooling model is a limited comparator: its fit depends on the starting point and on which trace anchors the scale (E-023). Independent − scaled is positive under both anchors.

**Tests:** 58 passing; protected-label behaviour is tested on fabricated traces only.

**`gpt2` (E-025, E-026) — DEV evidence, provisional until LOCKED**

- Zero-shot transfer, run once under the frozen protocol: the `gpt0` model ranks `gpt2`'s chosen candidates far below chance (rank − 0.5 = −0.332, adjusted interval [−0.386, −0.271]), the `gpt1` model slightly below (−0.096 [−0.184, −0.009]; sign depends on the representation). Reading as fixed in advance: no detectable positive alignment with either model; not evidence of a third objective.
- Own model: 55.1 % top-1 (selected), 56.9 % (display); explanation model = display by the pre-fixed rule; edges family carries the prediction (drop costs 0.623 [0.404, 0.841]); low overall contrast is preferred. Family-level statement; no single leading feature.
- The three GPT traces are mutually non-aligned in the rank matrix: no off-diagonal entry is clearly positive.

**Final evaluation.** `docs/FINAL_EVAL_PROTOCOL.md` (draft), `scripts/freeze_final.py` (preview only), `scripts/run_locked_eval.py` (dry run only), preview record and dry-run results (E-027). Awaiting separate review and the lead's approval; no LOCKED label read. §6.4 is superseded by that document.

**Tests:** 64 passing.

## 13. Status after review round 3 (2026-12-16, night)

Review round 3 (`docs/reviews/round3/PEER_REVIEW_ROUND_3.md`) accepted the core research and the DEV results and approved the final evaluation conditionally. The lead's decisions are D-039, D-041 and D-042; the corrections are D-040 and E-029. Sections 0–12 are left as written; where they differ from this section, this section is current.

- **Models and roles:** unchanged. Explanation: `gpt0` raw, `gpt1` display, `gpt2` display. Prediction: `<trace>/selected`.
- **Final evaluation:** `docs/FINAL_EVAL_PROTOCOL.md` v1.0. Three primary endpoints (top-1 of the GPT prediction models against 5 %, exact binomial, Bonferroni 3); four confirmatory contrasts in a separate family; a fixed mean-intensity baseline row for every trace; one attempt; step-by-step results saved in the same run.
- **After the evaluation:** no modelling. Deliverables in this order: results table; reward functions of the three GPT traces; findings with evidence; preference maps; chosen-against-predicted figure; transfer analysis; reproducible notebook; README; abstract (1–2 pages); video narrative and figures. The narrative follows the test results; DEV and LOCKED numbers are kept apart.
- **Timing:** freeze and evaluation on the night of 16 December, ahead of the plan's "17 Dec, by 12:00"; authorised by D-041 for this session.
