# Research Plan — Decision-Making Forensics (Challenge 1.3)

- **Team:** Beyond Vision (individual entry) · **Hackathon:** ML for Microscopy 3, 15–17 Dec 2026
- **Version:** 0.1, 2026-12-15 · **Status:** proposal awaiting approval by the project lead and independent review
- **Companion documents:** `DATA_AUDIT.md` (evidence), `DECISION_LOG.md`, `EXPERIMENT_LOG.md`, `REVIEW_LOG.md`

Status labels: **[O]** official requirement · **[V]** verified by code · **[P]** preliminary observation from DEV data · **[A]** assumption · **[M]** proposed method · **[?]** unresolved.

---

## 1. Summary for the reviewer

1. **[V]** The 1,000 recorded decisions are answers to only **200 distinct choice problems**. Nine traces (`gpt0`, `gpt1`, `sim0`–`sim6`) received byte-identical candidate sets ("set A"); `gpt2` received its own ("set B").
2. **[V]** Every candidate patch is an exact 20×20 crop of the globally min-max-normalised, transposed Amplitude2 channel, so the image coordinates of all 4,000 candidates are recoverable.
3. **[P]** On 70 development steps with identical candidates, `gpt0` and `gpt1` chose the same patch **zero** times and lean in opposite directions (`gpt0` towards patches with local structure, `gpt1` towards featureless patches). "What the LLM values" is therefore probably **not one objective** across the GPT traces.
4. **[P]** Simulated traces are heterogeneous: two are almost exactly argmax / argmin of mean intensity, one is close to minimum contrast, four are not explained by a single simple statistic.
5. **[M]** Core method: a **per-trace discrete-choice (conditional logit) model over a small, hypothesis-driven library of interpretable patch features**, preceded by an exhaustive single-rule scan and followed by a black-box "ceiling probe" that is used only to measure what the interpretable model leaves unexplained.
6. **[M]** Scientific credibility comes from three things the starter notebook lacks: a split fixed before any modelling, a **planted-objective recovery benchmark** that shows what the method can and cannot recover at n ≈ 70, and explicit tests of rival explanations (index bias, history, stimulus normalisation, set context).
7. **[?]** The largest unknowns are outside the data: whether the GPT traces share a prompt, and what GPT was actually shown. Both are put to the organisers (§11).

---

## 2. Understanding of the challenge

### 2.1 The scientific problem

An agent repeatedly faces a finite set of 20 alternatives and picks one. We see the alternatives and the pick, never the objective. We must produce a quantitative function over patches whose ordering reproduces the picks, say which image properties drive it, and show it predicts picks we did not use to build it. **[O]**

Formally this is *revealed-preference estimation* (equivalently single-step inverse reinforcement learning, or learning-to-rank with top-1 feedback). It is not image classification: a patch has no label of its own; it is chosen or rejected only relative to 19 specific rivals.

### 2.2 Required outputs **[O]**

Interpretable reward function · relevant image characteristics and their contributions · predictions on unseen candidate sets · accuracy against the 5 % baseline · actual-vs-predicted visualisation · interpretation with limitations · reproducible code · the completed summary sentence.

### 2.3 Six judging criteria **[O]**

Objective discovery, prediction accuracy, interpretability, generalisation, scientific evidence, creativity. Four of six are about explanation and evidence, not accuracy.

### 2.4 What will separate strong from weak submissions (my judgement)

| Weak | Strong |
|---|---|
| Pools all traces, trains a classifier/CNN, reports one accuracy | Treats each trace as an agent, shows the traces differ, and says how it knows |
| Random split of candidate rows | Split by choice problem, fixed in advance, shared sets kept together |
| "Feature importance" as the explanation | A short formula per agent, with uncertainty, that survives held-out testing and rival explanations |
| Reports accuracy only | Reports what accuracy is *attainable* given the agent's noise, and which claims the data cannot support |
| Ignores the simulated traces or pools them | Uses them as blind calibration cases for the method |

### 2.5 Stated assumptions and missing information

Stated **[O]**: 20 candidates per step; one is chosen; no GPT calls needed; only pre-decision information may be used.

Not stated **[?]**: the prompt(s); model and temperature; whether the three GPT traces are replicates; the stimulus format; whether GPT had memory of earlier steps; what the simulated agents compute; the meaning of `score`; how prediction accuracy will be judged.

---

## 3. Verified data facts that shape the design

Details and reproduction in `DATA_AUDIT.md`.

| Fact | Design consequence |
|---|---|
| Two candidate-set collections: A (9 traces) and B (`gpt2`) **[V]** | Partition by step index, identically for every trace on the same collection |
| Candidate sets are independent of selections **[V]** | The environment adds no sequential dependence; steps are exchangeable unless the agent has memory |
| Patch = exact crop of global-min-max Amplitude2ᵀ; all candidate coordinates recoverable **[V]** | Position and neighbourhood features are legitimate; absolute brightness is meaningful in the data (not necessarily in what GPT saw) |
| Centres uniform i.i.d.; each pixel covered ≈ 12 times; 98 % of B candidates within 5 px of an A candidate **[V]** | Memorising models can fake generalisation; headline model must be a function of patch content |
| `score` ≡ 1.0; `selected_patch` ≡ `patches[selected_candidate]` **[V]** | Both excluded from inputs |
| `gpt0` vs `gpt1`: 0/70 agreement, opposite feature leanings **[P]** | No pooling of GPT traces by default |
| Simulated traces cluster into ≥ 4 behaviours **[P]** | No pooling of simulated traces; use as graded calibration cases |

---

## 4. Mathematical formulation

### 4.1 Unit of analysis

The **decision** (one choice set). For agent *a* and step *t*: candidate set C_t = {x_t1 … x_t20}, choice y_at ∈ {1…20}. Sample size per agent is **100 decisions**, not 2,000 patches. Candidates are alternatives inside an observation, not observations.

Across agents on set A, step is a *crossed* factor: the same C_t appears nine times. For any statement about one agent this does not matter; for any pooled or comparative statement the step is the resampling unit.

### 4.2 Model family

Random-utility model with a deterministic part linear in features φ:

```
U_a(x | C_t, h_t) = β_a · φ(x, C_t, h_t) + ε          ε ~ i.i.d. Gumbel
P(y_at = j)       = exp(β_a · φ_tj) / Σ_k exp(β_a · φ_tk)
```

- φ may depend on the patch alone, on the whole set C_t (context), and on the history h_t of earlier steps — all available before the decision.
- β_a absorbs the inverse temperature: a near-deterministic agent has large ‖β‖, a noisy agent small ‖β‖.
- A deterministic rule "argmax f" is the limit ‖β‖ → ∞; the single-rule scan of §5.1 covers that limit directly.
- This is the maximum-entropy IRL solution for a one-step decision problem, and the Plackett–Luce model truncated at the first rank. I will call it a conditional logit throughout.

### 4.3 What is and is not identifiable

| Quantity | Identifiable? | Reason |
|---|---|---|
| Sign and relative size of β within an agent | Yes, up to sampling error | drive choice probabilities |
| Absolute scale of utility vs. noise level | **No** | only β/temperature enters |
| Additive constants, any feature constant within a set | **No** | cancels in the softmax; set-level features matter only through interactions |
| Monotone transform of f for a deterministic agent | **No** | argmax is invariant; only "chosen ≥ each rival" is observed, never the ranking of the 19 rejected |
| Which of several correlated features is "the" cause | **No** | mean / median / percentiles, and std / range / entropy / edge energy, are collinear on this image; attribution is reported per feature *family* |
| Preferences outside the support of this image | **No** | one sample, one scan, one channel |
| The agent's internal reasoning | **No** | behaviour only; a function that predicts choices is a behavioural summary |
| The agent's noise ceiling | **No** for GPT | no known replicates; only a model-based bound (§6.5) |

Assumptions needed for any inference **[A]**: (i) within a trace the objective is stationary, or its change is modelled; (ii) independence of irrelevant alternatives, unless context features are added; (iii) the features we compute are functions of what the agent could perceive; (iv) errors are independent across steps given features and modelled history. Each is tested where the data allow (§5.4).

---

## 5. Methodology

### 5.0 Critique of the preliminary eight-phase workflow

The workflow is a reasonable generic ML outline. For this dataset I would change six things:

1. **EDA before a locked split contaminates the evaluation.** With 100 decisions per agent, looking at everything in Phase 2 and holding out in Phase 5 leaves nothing untouched. The split comes first (done: §6.1).
2. **It treats "GPT" as one agent.** DEV evidence says otherwise. The agent, i.e. the trace, is the modelling unit; pooling is a hypothesis to test, not a default.
3. **It has no check on the method itself.** Without one, low accuracy is uninterpretable: wrong model, missing feature, or noisy agent? A planted-objective recovery benchmark (§5.5) answers this and is cheap.
4. **Feature engineering precedes hypotheses.** A large feature list searched against 70 decisions will always "find" something. Features are introduced by hypothesis family, and the search is corrected for multiplicity (§6.4).
5. **The role of the simulated traces is unspecified.** They are the only cases where a crisp answer probably exists; they should be solved first, as a difficulty ladder.
6. **Phases 7–8 as a tail.** In three days, engineering quality has to be a by-product of how the pipeline is built (one data table, one feature module, one model module, a few tests), not a later phase.

Two things the workflow omits entirely: the shared-candidate-set structure, and the question of what stimulus GPT received.

### 5.1 Candidate approaches

| # | Approach | Principle | Fit to this data | Interpretability | Compute | Effort | Main weakness |
|---|---|---|---|---|---|---|---|
| **A** | **Single-rule scan** | For each feature f and direction, accuracy and chosen-rank of "argmax ±f" | Excellent for deterministic simulated agents; diagnostic for all | Maximal (one feature) | seconds | low | Multiple comparisons; misses combinations |
| **B** | **Sparse conditional logit** | §4.2 with L1/elastic-net, standardised features | Correct likelihood for "1 of 20"; 5–10 parameters per 70 decisions is estimable | High: signed weights with intervals | seconds | low–medium (≈ 50 lines with `scipy.optimize`; prototyped) | Linear in features; collinearity blurs attribution |
| **C** | Small symbolic search | Best subsets of size ≤ 3 and simple compositions (products, ratios, \|z\|) scored by CV likelihood | Captures composite simulated objectives | High | minutes | medium | Search space grows fast → overfitting unless tightly bounded |
| **D** | Pairwise ranking (RankSVM / Bradley–Terry) | Chosen beats each of 19 rivals | Works, but the 19 pairs per step are not independent | High (linear) | seconds | low | No calibrated probabilities; redundant with B |
| **E** | Gradient-boosted ranker + SHAP | Trees on the same features, listwise/pairwise loss | Detects non-linearities and interactions | Medium (post-hoc) | seconds–minutes | low | 70 decisions per agent: high variance; SHAP is not a reward function |
| **F** | Pretrained embedding + linear choice head (ResNet/CLIP/DINO) | Replace hand features with a visual embedding | Tests whether hand features miss visual content | Low | minutes on CPU for 4,000 tiny images | medium | 512-d vs 70 decisions; memorises locations (§3); weak science |
| **G** | End-to-end CNN scorer | Siamese scorer with listwise loss | Poor: far too little data | Low | CPU-feasible but pointless | medium | Overfits; uninterpretable |
| **H** | Mixture / switching choice model | 2-component latent-class logit or change-point | Tests "one trace, several strategies" | Medium | seconds | medium–high | Fragile at n = 100; only if residual analysis calls for it |
| **I** | Bayesian conditional logit | Posterior over β (Laplace or MCMC) | Honest uncertainty on small n | High | seconds (Laplace) | medium | Mostly duplicates a cluster bootstrap |
| **J** | VLM-assisted hypothesis generation or replay | Ask a vision model to describe chosen-vs-rejected, or to follow the discovered rule | Creative; replay would be a real behavioural test | Narrative | API cost | medium | Not required; subject–instrument overlap if GPT-family; unverifiable prompts |

### 5.2 Recommendation

**Core: A → B, with C restricted to what A and B leave unexplained.** Reasons:

- The likelihood matches the data-generating structure exactly (one pick among 20), which classifiers and pairwise methods only approximate.
- The parameter count matches the evidence (≈ 70 training decisions per agent).
- The output *is* the deliverable: `R(x) = Σ β_k φ_k(x)` with intervals, plus a single-feature argmax rule wherever one suffices.
- It runs in seconds on a 2020 Intel laptop; no GPU, no API.

**Comparators, not solutions: E and, time permitting, F.** Their job is one number per agent — the gap between black-box and interpretable held-out likelihood. A small gap says the interpretable model is adequate; a large gap says a feature is missing and tells us where to look (errors the black box gets right). They are never the headline model.

**Deferred: H, I, J.** H only if residuals show structure; I is replaced by a cluster bootstrap; J is a post-hackathon extension.

**Rejected: D** (dominated by B) **and G** (data too small).

### 5.3 Feature library (hypothesis-driven, ≈ 25 features in 7 families)

Each feature is a deterministic function of pre-decision information, documented with a one-line physical meaning, and unit-tested on synthetic patches.

| Family | Examples | Motivating hypothesis |
|---|---|---|
| Intensity | mean, median, 10th/90th percentile, min, max | sim0/sim1; brightness preference |
| Contrast / dispersion | std, range, histogram entropy, bimodality | sim2/sim3; "uniform" vs "contrasty" |
| Edges and lines | gradient energy, Laplacian variance, **dark-ridge strength** (Hessian eigenvalue), ridge length/curvature, number of connected dark-line segments | gpt0: thin dark line on smooth background |
| Periodic texture | dominant FFT peak ratio, stripe orientation coherence (structure tensor), stripe period | striped lamellar domains appear to be avoided by both GPT traces |
| Homogeneity | residual std after low-pass, fraction of pixels within ±δ of the median | gpt1: featureless patches |
| Geometry | x, y, distance to image centre / border, candidate index, row/column in a 4×5 layout | nuisance and layout bias |
| Context and history | within-set z-score and \|z\| (distinctiveness), distance to the set centroid in feature space, distance to previous / nearest earlier selection, "already visited" flag | odd-one-out choice; exploration or revisiting |

Two deliberate variants:

- **Display variants.** Every content feature is computed on the raw patch and on the per-patch min-max-normalised patch (what `imshow` without `vmin/vmax` renders). Which variant explains a GPT trace better is evidence about the stimulus.
- **Off-stimulus covariates.** Height / phase / frequency statistics at the candidate location are kept in a separate group, used only to *interpret* (e.g. "phase flips here, so this is a domain wall") or to test whether a simulated agent used hidden channels. Any result relying on them is flagged.

### 5.4 Hypotheses

None of these is a finding. "Support" and "contradict" refer to held-out or cross-validated evidence, not to the DEV observations that suggested them.

| ID | Hypothesis | Rationale | Supported if | Contradicted if | Test | Rival explanation to rule out |
|---|---|---|---|---|---|---|
| **H1** | The GPT traces do not share one objective | [P] 0/70 agreement on identical sets; opposite leanings | Per-trace models beat a pooled model on held-out likelihood; cross-trace transfer ≈ chance or below | Pooled model predicts each trace as well as its own | Transfer matrix; likelihood-ratio test of trace × feature interactions | One objective with very high noise (then weights would agree in sign) |
| **H2** | `gpt0` prefers patches containing an isolated thin dark line (domain wall) on a smooth background | [P] visual inspection; Laplacian variance rank 0.71 | Ridge features carry the largest positive weight and beat generic variance features out of sample | Generic contrast predicts as well; stripes are chosen as often as walls | Family ablation; nested model comparison | It prefers "any structure"; or centre-of-patch content |
| **H3** | `gpt1` prefers homogeneous, featureless patches | [P] entropy / Laplacian rank ≈ 0.28 | Homogeneity weight positive and stable under bootstrap | Preference vanishes once brightness is controlled | Same as H2 | It prefers a brightness band; uniformity is a by-product |
| **H4** | Striped lamellar texture is treated as its own category | [P] stripes frequent among rejected candidates | Periodicity features add held-out likelihood beyond contrast | No gain | Add/remove family | Stripes simply have intermediate contrast |
| **H5** | GPT responded to per-patch-normalised appearance, not absolute intensity | The notebook's plotting autoscales each patch | Display-variant features dominate raw-variant ones for GPT traces but not for simulated ones | Raw mean/percentile features carry weight | Paired-variant comparison | Collinearity between variants |
| **H6** | Choices depend on distinctiveness within the set | LLMs often pick the odd one out | \|z\| or centroid-distance terms improve held-out likelihood | No gain | Add context family | Absolute extremes are also distinctive |
| **H7** | Choices carry index or layout bias | Known LLM position effects; [P] second-half lean 41/70 and 44/70, n.s. | Index/row terms significant and stable | Not distinguishable from zero | LR test on nuisance terms | Chance fluctuation at n = 70 |
| **H8** | Choices depend on the agent's own history (exploration or revisiting) | An "exploration" agent might avoid visited regions | History terms significant **after** content features are in the model | Effect disappears once content is controlled | LR test; compare with the same statistic for deterministic simulated agents | Spatial clustering of preferred content ([P] sim0 shows the raw effect too) |
| **H9** | Preferences are stationary within a trace | [P] no drift across DEV halves | Step × feature interactions ≈ 0; rolling-origin accuracy flat | Clear trend or change-point | Interaction terms; early-fit → late-predict | — |
| **H10** | Each simulated trace is a simple scalar statistic, possibly composite or noisy | [P] sim0, sim1 ≈ ±mean; sim2 ≈ −contrast | A one- to three-term rule reaches ≈ 100 % | Accuracy plateaus well below 100 % for every rule in the library | Scan → sparse logit → bounded symbolic search | The agent uses hidden channels, position or randomness |
| **H11** | GPT choices are substantially stochastic given any patch description | [P] best single feature ≈ 19 % | The fitted model is well calibrated while accuracy stays moderate, and the black-box probe does no better | A richer model predicts much better | Calibration curve; interpretable-vs-black-box gap | A missing feature (cannot be fully excluded) |

### 5.5 Validating the method itself

1. **Planted-objective recovery benchmark.** Using the real candidate sets, simulate agents with known β and known temperature (deterministic, mildly noisy, as noisy as GPT appears). Run the identical pipeline. Report: sign recovery, weight error, support recovery, and held-out accuracy as a function of noise and of n. This gives (a) evidence that the method works, (b) the attainable accuracy for an agent of a given noise level, (c) a direct picture of which weights are not identifiable because of collinearity.
2. **The seven simulated traces as blind cases**, ordered by apparent difficulty: sim0, sim1 → sim2 → sim4, sim6 → sim3 → sim5. Explain the two 69/70 near-misses before trusting anything fancier.
3. **Negative controls.** Shuffled selections within sets must give ≈ 5 %; a trace's model applied to an unrelated trace must not beat chance by more than the agreement table predicts.

---

## 6. Experimental design

### 6.1 Split — fixed on 2026-12-15, before any modelling

| Partition | Steps | Use |
|---|---|---|
| **DEV** | 0–69 of every trace | all exploration, feature design, model selection (by cross-validation inside DEV) |
| **LOCKED** | 70–99 of every trace | evaluated **once**, with a frozen pipeline, at the end |

- Same step indices for all nine set-A traces, so no locked candidate set is ever seen in training.
- Temporal rather than random, because the official wording is "future decisions" and because it also guards against undetected drift.
- `gpt2` (set B): **no label-dependent statistic has been computed yet.** Proposal: apply the same 70/30 split; additionally, before fitting anything on `gpt2`, apply the frozen `gpt0` and `gpt1` models to `gpt2`'s DEV steps as a zero-shot test of whether it shares either objective. That is the cleanest "unseen candidate sets" test available in this dataset.
- Locked exposure so far is listed in `DATA_AUDIT.md` §0.

Alternative considered: hold out `gpt2` entirely as the test set. Rejected as the default because, given H1, a pooled GPT model has no clear meaning; kept as a secondary analysis.

### 6.2 Baselines

Uniform random (5 %) · always-same-index · shuffled-label model (empirical null for the whole pipeline) · notebook mean-intensity rule, both directions · best single-feature rule chosen on DEV · another trace's model (transfer) · black-box probe (upper comparator).

### 6.3 Metrics

| Metric | Why |
|---|---|
| **Top-1 accuracy** [O] | official metric; Wilson interval and exact binomial test against 5 % |
| Top-3 / top-5 accuracy | less granular than top-1 on 30 decisions |
| **Mean log-likelihood per decision** (uniform = −3.00 nats) | uses the whole predicted distribution; the most powerful metric here |
| Mean within-set rank of the chosen patch / MRR | robust, comparable across agents |
| Calibration (predicted top-1 probability vs. hit rate) | needed for the noise-ceiling argument |

With 30 locked decisions, an observed 30 % has a 95 % interval of roughly 17–48 %. Top-1 on LOCKED is reported as required, but claims rest on likelihood and rank, and on DEV cross-validation as a second, less pristine estimate.

### 6.4 Guarding against forking paths

- Model selection uses repeated 5-fold CV **over steps** inside DEV. Scalers and any selection step are refit inside each fold.
- The single-rule scan reports a **max-statistic permutation p-value**: selections are permuted within sets, the whole scan is rerun, and the best observed rule is compared with the distribution of best rules under the null.
- The feature library is frozen before the LOCKED evaluation; the commit hash and config are recorded in `EXPERIMENT_LOG.md`.
- Every experiment, including failed ones, is logged.

### 6.5 Uncertainty and the noise ceiling

- **Cluster bootstrap over steps** for weights, family contributions and metrics.
- **Stability selection:** frequency with which each feature enters the sparse model across bootstrap resamples; unstable features are not interpreted.
- **Noise ceiling, stated as a model-based bound, not a measurement:** if the fitted model is calibrated, its own mean maximum choice probability is the accuracy an oracle with that model could reach. If the black-box probe does not beat it, remaining errors are *consistent with* agent stochasticity. A missing feature can never be excluded.

### 6.6 Ablation and sensitivity

Family-wise removal (drop one family, refit, Δ held-out likelihood) · raw vs. display variants · with/without nuisance terms · with/without history terms · regularisation path · CV seed sensitivity · rolling-origin (fit on first *k*, predict next 10).

### 6.7 Generalisation, and its limits

| Test | What it shows | What it does not show |
|---|---|---|
| LOCKED steps of the same trace | The preference persists on unseen sets and later in time | Anything beyond this image |
| Frozen `gpt0`/`gpt1` model on `gpt2` | Whether an objective transfers to independently drawn sets and a separate run | Independence of image content (98 % near-duplicate patches) |
| Cross-trace transfer matrix | Which agents share objectives | — |
| Leave-one-image-region-out (coarse spatial blocks) | Whether a content-based model relies on location | Generalisation to other samples |

---

## 7. Interpretation and deliverables

Per agent:

1. **Objective card.** One-sentence statement, the formula with standardised weights and bootstrap intervals, family contributions, held-out metrics, attainable-accuracy bound, the three most typical correct predictions and the three most informative failures.
2. **Preference map.** The fitted reward evaluated on every 20×20 window of the AFM image — a heat-map of "where this agent wants to measure", one per agent, on a common layout. This is the visual answer to "what does it value".
3. **Decision sheets.** For selected steps, the 20 candidates with predicted probability, actual and predicted pick, and per-feature contributions to the utility difference between them.

Across agents: agreement matrix and transfer matrix as a "behavioural fingerprint" figure; raw-vs-display evidence about the stimulus.

Wording discipline: "behaves as if", "is predicted by", "is consistent with". Never "GPT thinks" or "GPT's objective is".

The official sentence will be completed **once per agent**, or once per cluster of agents if H1 is rejected.

---

## 8. Innovation: what is worth doing and what is decoration

**Worth doing (changes what can be concluded):**

1. **Same-stimulus, different-agent contrast.** Nine agents on identical choice sets is a controlled design hidden in the data; it supports the H1 claim directly.
2. **Planted-objective recovery benchmark.** Turns "we got 30 %" into "30 % against an attainable ≈ X % for an agent this noisy".
3. **Stimulus forensics (raw vs. display features).** Infers a property of the hidden experimental setup from behaviour.
4. **Nuisance-bias audit** (index, layout, history) reported as a result in its own right — this is the AI-reliability angle: how much of the agent's "scientific" choice is content, how much is artefact.
5. **Dense preference maps** as the interpretability artefact.
6. **Explicit identifiability table** in the final report.

**Optional engineering (portfolio value, no scientific value):** Streamlit explorer of decisions; CLI with config files; CI.

**Not recommended during the hackathon:** deep end-to-end models; calling any LLM as part of the solution; heavy frameworks (MLflow, Hydra, Docker).

---

## 9. Implementation plan

### 9.1 Structure and stack

```
data/                    raw, read-only
src/dmf/
  io.py                  safe loading, image, manifest/hash check
  dataset.py             long candidate table (trace, step, cand, x, y, chosen, partition)
  features.py            feature library, one function per feature
  choice.py              conditional logit, regularisation, bootstrap
  evaluate.py            metrics, CV over steps, permutation null
  viz.py                 decision sheets, preference maps, fingerprints
scripts/                 audit_data.py, build_dataset.py, run_experiment.py, make_report.py
configs/                 one small file per experiment (features, model, seed)
tests/                   loader, patch↔image identity, split integrity, feature sanity, recovery
reports/                 results (json/csv) and figures
notebooks/submission.ipynb   thin: imports src/, tells the story
docs/
```

Python 3.11+; numpy, scipy, pandas, scikit-learn, matplotlib, igor2, pytest. Optional: scikit-image (ridge filters), lightgbm (probe E), torch + a small pretrained model (probe F). `git init` at the start of implementation; raw data stays out of version control and is verified by hash.

Compute: every core experiment is seconds on CPU. The bootstrap × CV × permutation loops are the only cost; budget minutes. Probe F ≈ a few minutes once, cached.

### 9.2 Three-day roadmap (day 1 is already half used)

| When | Milestone | Done when |
|---|---|---|
| **Day 1 pm** | M0 plan approved; questions sent to organiser · M1 data layer (`io`, `dataset`, tests) · M2 feature library v1 + tests | Candidate table reproduces the audit numbers; tests pass |
| **Day 1 eve** | M3 single-rule scan with permutation null on all DEV traces | sim0/sim1/sim2 explained or the residual mystery stated |
| **Day 2 am** | M4 conditional logit + CV + bootstrap · M5 recovery benchmark | Planted objectives recovered; attainable-accuracy curve exists |
| **Day 2 pm** | M6 per-agent models for sim3–6 and `gpt0`, `gpt1` · H1–H9 tests · `gpt2` zero-shot transfer then own model | Each hypothesis marked supported / not supported / undecided |
| **Day 2 eve** | M7 probe E (and F if ahead of schedule); ablations | Interpretable-vs-black-box gap per agent |
| **Day 3 am** | M8 freeze → single LOCKED evaluation · figures | Results table is final |
| **Day 3 pm** | M9 notebook, README, report, limitations; independent review round; submit | Clean clone reproduces all numbers with one command |

### 9.3 Scope tiers

| Tier | Content |
|---|---|
| **Minimum viable** | Data layer; scan; per-agent conditional logit; LOCKED top-1 vs 5 % with intervals; one actual-vs-predicted figure; limitations |
| **Strong submission** | + recovery benchmark, hypothesis table with outcomes, ablations, bootstrap intervals, preference maps, agreement/transfer fingerprint, `gpt2` transfer |
| **Advanced** | + black-box probes and gap analysis, stimulus forensics, bounded symbolic search for the hard simulated traces, mixture model if indicated |
| **After the hackathon** | Interactive explorer; packaging and CI; replay experiment with a vision model following the discovered rule; extension to further images if organisers release them; short write-up |

### 9.4 Risks and fallbacks

| Risk | Likelihood | Fallback |
|---|---|---|
| GPT traces stay near 20–30 % top-1 | High | Lead with likelihood/rank, attainable-accuracy bound, and the bias audit; honest framing is a strength under four of six criteria |
| sim3 / sim5 unexplained | Medium | Report as unexplained with the tests that failed; test hidden-channel and position rules explicitly |
| The organisers intended the GPT traces to share an objective | Medium | Report both per-trace and pooled models; the 0/70 agreement stands regardless |
| Stimulus format assumption wrong | Medium | Both feature variants are computed; ask organisers |
| Overfitting through feature search | Medium | DEV-only CV, permutation null, single LOCKED evaluation |
| Hidden test set uses a different image | Low–medium | Headline model uses content features only; no position terms in the submitted reward |
| Time | High | Tiers above; probes and Streamlit are the first things cut |

---

## 10. Limitations already known

- 100 decisions per agent; 30 locked. Intervals will be wide.
- One image; candidates overlap heavily; set B is not independent image content.
- No replicate GPT runs under a known common objective → no measured noise ceiling.
- Stimulus format unknown → every feature is a guess at what the agent perceived.
- Observational only → no causal claims about features; correlated features cannot be separated.
- DEV observations shaped the hypotheses; only LOCKED and `gpt2` results are confirmatory.
- The analysis and review are themselves done by LLMs (Claude; ChatGPT as reviewer). Agreement between them is not evidence. Only reproducible numbers are.

---

## 11. Questions for the organiser (ready to send)

1. Were the three GPT traces generated with the same prompt, model and temperature? On the 70 steps we examined, traces 0 and 1 share candidate sets yet never select the same patch.
2. How were candidates presented to GPT: one montage or 20 images, at what magnification and colormap, with per-patch contrast scaling or a common scale? Were indices, positions, the full image, or previous selections included in the prompt?
3. `score` equals 1.0 in all 700 simulated steps. What does it represent?
4. `simulated_decision_trace_7.pkl` is loaded by the notebook but is not in the shared folder. Is it intentionally withheld?
5. Are the simulated agents deterministic, and do they use information beyond the 20×20 Amplitude2 patch?
6. How will prediction accuracy be assessed — participants' own held-out split, or a hidden set? For GPT traces only?
7. Is `gpt_decision_trace_2` intentionally run on different candidate sets from the other nine traces?

---

## 12. Decisions requested from the project lead

1. Approve the DEV/LOCKED split (§6.1) and the `gpt2` protocol.
2. Approve per-trace modelling as the default (H1).
3. Approve the core method (§5.2) and the tiering (§9.3).
4. Send the questions in §11 to the organiser (or ask me to draft the email).
5. Share this plan and `DATA_AUDIT.md` with the independent reviewer; responses go into `REVIEW_LOG.md`.
