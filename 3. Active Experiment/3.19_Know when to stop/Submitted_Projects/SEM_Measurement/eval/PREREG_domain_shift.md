# Pre-registration · "Domain shift" extension with 512 tiles

Fixed on 2026-12-15 ~23:00 (Madrid), **before any test inference in this scenario**. The only predictions computed at that time are the cross-fit ones, on training specimens.

## 0. Hierarchy of results
1. **Declared main result**: the standard starter evaluation (12 regions, 1024 crops, Helios NanoLab at 10 kV, 3 folds by specimen, 5 pp tolerance). It has already been obtained with `subset_v1`: MAE of 2.37 pp with bse_low. `full_v1` will also be reported on that same evaluation.
2. **Extension (this document)**: the instrument domain shift, on 512 tiles. It is presented as an extension and never replaces point 1. It was decided **after** seeing that, in the standard scenario, bse_low is already sufficient. That post hoc motivation is declared as such.

## 1. Split (`eval/ds_manifest.py` → `results/domain_shift/manifest.json`)
- Folds by specimen, same as the starter: **all** images of the held-out specimen are excluded from training and from fitting, in all conditions.
- Episode = (region, instrument condition SEM × kV, tile). The tiles come from the central 1024 crop (the same as in the starter) split into 4 tiles of 512.
- The views available in an episode are the registered acquisitions of that condition, among {bse, se, inlens} × {low, high}; ABS is excluded. Every episode starts with `bse_low`, so only the conditions that have it are included: 136 of 143.
- The cost is the actual dwell of the image (µs) × 512². Cost unit C = one view of 10 µs at 512² = 2 621 440.
- Strata:
  - `in_domain`: Helios NanoLab at 10 kV (48 episodes), with all its views, InLens included.
  - `starter_tiles`: the same 48 episodes restricted to the 4 starter views. It is **option 4** applied to the standard evaluation.
  - `shifted`: the remaining conditions (496 episodes).
  - `llm_subset`: one shifted episode per (region, tile), with the condition chosen at random with seed 0 (48 episodes). It is the LLM agent's set, and all policies are also reported on it.
- **Dependence**: 4 tiles per region and up to 12 conditions per region, with only 3 specimens. The episodes are highly correlated, so no per-episode significance tests will be performed. The macro-average by specimen and the per-specimen breakdown are reported.

## 2. Segmenters
- `subset_v1` (already trained): only Helios NanoLab at 10 kV, starter subset. For it, `shifted` is a **real instrument shift**. It is the **main analysis of the extension**.
- `full_v1` (training): all acquisitions from the training specimens. For it, `shifted` only changes specimen, because it has seen the instruments on other specimens. It is the **mitigation**. Same hyperparameters (`seg/configs/full_v1.json`, frozen before training).
- Inference: ensemble of 5 × TTA 8 on the tile alone, normalized by its own 1/99 percentiles. The 8 transformations go in a single batch; the difference with the loop is ≤ 5e-4 in prob.

## 3. Objective (identical to the standard one)
Utility per episode: +1 if accepted with |err| ≤ 5 pp, −2 if it is a wrong stop and 0 if it abstains, minus λ·cost/C, with λ ∈ {0, 0.05, 0.1, 0.25, 0.5}. Metrics: MAE of the accepted ones (pp), coverage, wrong stops (over the total and over the accepted ones), mean cost and mean utility, with macro-average by specimen.

## 4. Non-LLM policies (`eval/ds_policies.py`)
All are calibrated per fold **only** with cross-fit predictions: the ensemble of one training specimen on the episodes of the other, in all conditions, not including `starter_tiles`.
- **calibrated_rule@λ (the strong rule)**:
  - A logistic regression (StandardScaler, C = 1) estimates P(|err| ≤ 5 | signals). The signals are: log of the ensemble std, uncertain pixels, fraction, |Δf| relative to bse_low, detector, dwell, kV and SEM.
  - It accepts the view with the highest P if P ≥ 2/3, which is the break-even point of +1/−2; otherwise, it abstains.
  - It requests the view v that maximizes max(V0, 3·p_v − 2) − λ·c_v/C, only if it exceeds V0 = max(0, 3·P* − 2). Here p_v is the cross-fit success rate of v in that (SEM, kV), with Laplace; if there are fewer than 8 cases, the global rate of v is used.
  - It has no tuned hyperparameters apart from the logistic regression.
- **rule_policy@λ**: the family of threshold rules from the standard scenario, generalized. The view order is learned in cross-fit (by success rate, or "low first"), with max_views 1-4, t_std, t_agree, fallback and combine. Grid of 960 combinations. The one with the highest cross-fit utility for each λ wins.
- **Controls**: always_low, always_high (bse_high), random_up@0.5 (seeds 0-19), random_matched@λ (same total extra cost per stratum and fold as calibrated_rule@λ, random views, the view with the lowest std is accepted; seeds 0-19), training_mean and oracle_view (the best view a posteriori: infeasible upper bound).
- **Declared limitation**: the calibration uses single-specimen models, weaker than the two-specimen ones used in test. The probabilities will be biased downward and the rule will tend to be conservative (more abstentions or more views). It is kept this way because it is the only way to calibrate without touching the held-out.

## 5. LLM agent (pending: there is no API key in the environment yet)
- Set: `llm_subset` (48 shifted episodes). If the budget allows, also the 48 from `in_domain`.
- Segmenter: `subset_v1` as main and `full_v1` as secondary.
- **Main λ = 0.1**; λ = 0 if the budget allows.
- Tools: `request_view`, `segment`, `compare_views`, `look` (thumbnail and uncertainty map), `literature` (Valency, cached answers) and `decide`.
- The agent receives the same utility, the same episode metadata (state, etch, type, SEM, kV, views with their dwell and cost) and the calibrated_rule's P(ok) as an available signal. **It never receives labels.**
- 3 repetitions. Ablations: without vision, without Valency, without metadata. Sonnet for iterating on **cross-fit** episodes, never test ones. Opus for the final run.
- **Success criterion**: the agent's mean utility@0.1 on `llm_subset`, averaged over the 3 repetitions and macro by specimen, has to exceed the best non-LLM rule (the maximum between calibrated_rule@0.1 and rule_policy@0.1). If it does not exceed it, it is reported as is.
- The agent's prompt and code are only tuned with cross-fit episodes from training specimens.

## 6. What will not be done
The tolerance, the objective, the grid, the seeds, the stratum and the LLM set will not be changed after seeing test results. Any later change will be reported as a separate post hoc analysis.

## 7. Addendum · Agent freeze (2026-12-16 ~16:30, before any agent call on test)
- The prompt was iterated **only on dev**: 24 shifted episodes from training specimens, with single-specimen models, Sonnet 5.5, ×1. There were 3 iterations, with a maximum of 3 fixed in advance. Utility@0.1 on dev: +0.11 → +0.30 → +0.43. Controls on dev: always_high −0.24, best view according to the cross-fit prior +0.02.
- Frozen files (sha256):
  - `agent/agent.py` 42fd8002a4137149e4fa71905335f2d936946134348bc24510a82c654e8f6852
  - `agent/context.py` 2335c65e004598e3f93ad6e5d437c9a69cbe3cd8bd47039b138d9888177488cb
  - `agent/literature_cache.json` 748b86d7f293be7001b6c9de09783a6d84aa43bde8c0d1e34aed2955d8f59499
  - `eval/run_agent.py` aeed25088ffdfad90253ddfc7a8c3023917bc0df48a3bcb01e60d5cd5de8cd8b
- Test run: `python eval/run_campaign.py --optional --max-usd 100`.
  - Main: subset_v1 with Opus 5.5 (effort medium, λ = 0.1, 3 repetitions), with full, no_vision, no_literature and no_metadata.
  - Secondary: full_v1 with Opus full ×3 and subset_v1 with Sonnet full ×3.
- Comparisons to be reported, all on llm_subset @0.1 and macro by specimen:
  - (a) **pre-registered criterion**: max(calibrated_rule, rule_policy) = +0.34 (subset_v1) / +0.28 (full_v1);
  - (b) always_high: +0.44 / +0.51;
  - (c) high_gate@2/3, **POST HOC, designed after seeing test**: +0.49 / +0.53.
- The result is reported as it comes out. The prompt is not retouched after seeing test.

## 8. Addendum · Round 2 (2026-12-16 ~17:00, before any evaluation on `round2_subset`)
**Hierarchy:** round 1 (§7, agent on `llm_subset`) remains the declared result of the extension, and the standard starter evaluation (§0) remains the primary one. Round 2 is a secondary confirmation on new episodes and does not replace anything.

### 8.1 Set
- `round2_subset` (`eval/ds_manifest.py`): for each (region, tile), ONE shifted condition different from the one in `llm_subset`, chosen at random with **seed 2**. There are 48 episodes, 16 per specimen, with no overlap with `llm_subset`. The rest of the manifest remains identical (checked field by field).
- Distribution by condition: PFIB 5/10/20 kV = 2/3/5; NanoLab 5/20 kV = 3/8; VEGA3 5/10/20 kV = 4/4/5; Zeiss 5/10/20 kV = 5/5/4.
- Segmenter: only `subset_v1` (real instrument change). `full_v1` is not included in round 2. λ = 0.1, macro by specimen, 5 pp tolerance, utility +1/−2/0.

### 8.2 What has already been seen (declared)
1. **Aggregates of the non-LLM policies over all of `shifted`** (496 episodes, including these 48), from §4/§7 and their figures; also the aggregates of `high_gate` on `shifted`. The results restricted to these 48 episodes have never been looked at.
2. **Test segmentations** (`seg_test.csv`, without labels) of all episodes, computed for the rules. The error analysis did not look at any of these 48 episodes (checked by ROI).
3. **Whoever writes the harness (Claude Code in the project session) has seen the round 1 results.** Mitigations:
   - the policy is designed by Claude **via the API in clean sessions**, with no access to this conversation or to test results;
   - the designer's prompt is neutral (it does not mention results, problematic microscopes, or round 1 rules) and is frozen by hash;
   - the designer only sees the fold's training data.
   The residual risk is that the neutral text of the prompt unconsciously reflects what was learned; this is declared.
4. `high_gate@2/3` was designed after seeing round 1. In round 2 it is **fixed in advance** (threshold 2/3, pre-registered fold logistic) and is evaluated as confirmatory.

### 8.3 Ideas evaluated
- **Idea 1 · Claude designs the rule** (`eval/round2/design_policy.py`):
  - For each fold, Claude Opus 5.5 (effort medium, adaptive thinking) receives only the cross-fit episodes of the two training specimens: model from one specimen → episodes of the other, with references.
  - It writes `fit(train)` and `act(state, episode, observe)` in deterministic Python.
  - Tools: `analyze` (≤ 8 calls), `evaluate_policy` (≤ 6; cross-validation between the two training specimens, with always_low and always_high as references) and `submit_policy`. Maximum of 20 turns.
  - If it does not submit, the last evaluated code is used; if there is none, it always abstains. This is reported.
  - The code runs in a separate process (`sandbox_runner.py`).
- **Idea 3 · Measurable Valency**: `lit` arm (with the Valency literature notes frozen before round 1, `agent/literature_cache.json` sha256 748b86d7…; no new searches are made) versus the `nolit` arm (same prompt without notes). In `lit` the designer declares which notes shaped which rule.
- **3 independent designs** per arm and fold (rep 0-2): 18 sessions. Design k of an arm = its 3 folds (rep k).
- **Idea 2 (hybrid agent): discarded**, because it arose from seeing test.
- **Reference:** the frozen round 1 agent (same hashes from §7 for `agent/agent.py`, `agent/context.py` and `literature_cache.json`) with Sonnet 5.5 ×3 on `round2_subset` (`python eval/run_agent.py --split round2 --model claude-sonnet-5-5 --reps 3`). `run_agent.py` only changes to accept `--split round2`.

### 8.4 Hypotheses and criteria (U@0.1 on `round2_subset`, macro by specimen)
- **H1 (idea 1, primary for round 2):** the mean of the 3 `lit` designs exceeds `always_high` **and** max(calibrated_rule@0.1, rule_policy@0.1). Whether the worst of the 3 designs exceeds `always_high` is also reported (robustness). The same criteria are reported for `nolit`.
- **H2 (idea 3, Valency):** difference of means `lit` − `nolit`, with the ranges of both arms. It will only be claimed that the literature helped to decide if: (a) the difference is > +0.05, (b) the minimum of `lit` ≥ the mean of `nolit`, and (c) the `lit` designs declare notes used in specific rules. Otherwise, it is reported as "no evidence of contribution".
- **H3 (confirmatory):** `high_gate@2/3` > `always_high`.
- **References:** always_low, oracle_view, training_mean, random_up@0.5 and random_matched@0.1 (seeds 0-19, full distribution), calibrated_rule@0.1, rule_policy@0.1 and the frozen agent (Sonnet ×3, mean [min, max]).
- Dependence: 48 correlated episodes and 3 specimens. No per-episode significance tests.

### 8.5 Order and budget
1. This commit freezes the set, the harness, the designer's prompt and the evaluator.
2. The 18 designs (training data only) and the frozen agent are run. The designs are versioned (commit with the `policy.py` files) **before** running `eval/round2/eval_round2.py`.
3. Evaluation is done only once and reported as is. There is no iteration on `round2_subset`.
- Budget: estimate of ~0.5-1.5 USD per design session (~10-25 USD) plus ~2.5 USD for the Sonnet agent. Cap of 30 USD for round 2.
- Evaluator validation (before freezing, on round 1, without touching `round2_subset`): an "always_high" code policy reproduces exactly +0.44, and the references reproduce round 1 (always_high +0.44, high_gate@2/3 +0.49, Sonnet agent +0.41).

### 8.6 Frozen files (sha256)
- `eval/round2/design_policy.py` 30fe831ad79f22eaf1470deaf40dd5553253f01368f059a7d6686f5c01343c2e
- `eval/round2/sandbox_runner.py` 9fc08a1a34bda6518c2940e49aac51722e78b215694ef83344ec7bd958224a19
- `eval/round2/eval_round2.py` 2b37e5534e27a1d7b8da3e0abe9ad4f3f309cd2776328088cce2969dfcef4530
- `eval/ds_manifest.py` ad1c19f96fbfea92f33b163ef6967b32861ec69f5dfc65e053b8797d6c63ce8b
- `eval/run_agent.py` 52e504e5afbb78e587d4a6f851580eecfbd3fd97cc756e2d6137bd2852d01502
- `results/domain_shift/manifest.json` aafa0895ea5031cb220b34168fbd57c83c620d1a6c1dd91f7a55b12cc18c5d05
- `agent/agent.py`, `agent/context.py` and `agent/literature_cache.json`: unchanged with respect to §7.

### 8.7 Technical correction (2026-12-16 ~17:20, with no API call made)
The first design session failed on the client, before sending anything: the SDK requires streaming with `max_tokens=32000`. It was changed to `max_tokens=16000`, as in the agent. This is the only change. New sha256 of `eval/round2/design_policy.py`: 338abaa8f941da17f37c8075d1d92bfc834fa8c1290db24472d3abe5a5bf4cce.

## 9. Note on the English translation (2026-12-16, after all evaluations)
- This document, the lab notebook, comments, docstrings, printed messages and figure labels were translated from Spanish to English before publishing the repository. The Spanish originals of this pre-registration and of the lab notebook are kept verbatim in `docs/original_es/`.
- Translating comments changes the sha256 of files frozen in §7 and §8. **The frozen versions are the ones in the commits named there:** a8ea68c for the agent, 674ec1b and 881f3f8 for round 2. Every reported run used those versions.
- **Code behaviour did not change.** For every translated Python file, the syntax tree with string literals masked is identical before and after.
  - In `agent/agent.py`, `agent/env.py`, `agent/context.py`, `eval/round2/design_policy.py` and `eval/round2/sandbox_runner.py`, only comments and docstrings were translated. Every other string is byte-identical, so the text a model sees is unchanged.
  - Two cost-scenario labels in `eval/estimate_cost.py` were renamed (bajo/típico/alto → low/typical/high), and one figure title was wrapped onto two lines.

## 10. Note on the history rewrite (2026-12-16, after publication)
On the same day the repository was published, its history was rewritten to remove one file, `CLAUDE.md` (local assistant instructions), from every commit (`git filter-branch --index-filter 'git rm --cached --ignore-unmatch CLAUDE.md'`). No other file and no commit content changed: commit messages, dates, order and every other file are identical. Only commit IDs changed. The references in this document and in the lab notebook were updated; the Spanish originals in `docs/original_es/` keep the old IDs verbatim. The file sha256 hashes in §7-§8 are content hashes and are unaffected.

| old commit | new commit |
|---|---|
| `57dcf7d` | `a8ea68c` |
| `8c7eacb` | `674ec1b` |
| `1d4f3cd` | `881f3f8` |
| `3996cb3` | `6c0ecd7` |
| `505cc2e` | `eaf533e` |

## 11. Note on times, hashes and claims (2026-12-17, after an external review; nothing above is changed)
An independent review of the repository (a teammate's Claude session) found three problems with how this record reads. They are corrected here; earlier sections are left as written.

**11.1 Times.** The times in the headers of §7 and §8 ("~16:30", "~17:00") and in the lab notebook were approximate and written after the fact; several are wrong. Read literally, §7 looks as if the agent was frozen *after* its test result. **The authoritative times are the git commit times and the modification times of the saved result files**, and they show the intended order:

| step | evidence | time (2026-12-16) |
|---|---|---|
| prompt iterations on dev (training specimens only) | `results/agent/subset_v1/dev/*/rep0.jsonl` | 11:42–11:46 |
| agent frozen, hashes and test plan committed (§7) | commit `a8ea68c` | 11:47:29 |
| agent runs on test (Opus ×3 × 4 configurations, Sonnet ×3) | `results/agent/subset_v1/test/*/rep*.jsonl` | 11:52–12:42 |
| test result committed | commit `9a579b0` | 12:44:36 |
| round 2 pre-registered and frozen (§8) | commit `674ec1b` | 16:57:13 |
| technical fix before designing (§8.7) | commit `881f3f8` | 16:57:54 |
| 18 design sessions and frozen agent on `round2_subset` | `results/round2/designs/`, `results/round2/*.log` | 16:59–17:05 |
| designs committed | commit `db64e4a` | 17:05:43 |
| round-2 evaluation written | `results/round2/design_episode_results__round2_subset.csv` | 17:06:31 |
| round-2 result committed | commit `2585dad` | 17:07:43 |

Note: `high_gate@t` (commit `eaf533e`, 11:04) was designed after seeing the domain-shift results of the pre-registered policies on all 496 shifted episodes, before the agent was frozen.

**11.2 Hashes.** The hashes in §7-§8 were computed on Windows (`core.autocrlf=true`) on the bytes on disk at that moment. Files checked out by git had CRLF line endings; files just written had LF. So some hashes match the CRLF form and others the LF form of the committed file, which is why a check with a single form fails for some files. `python eval/verify_hashes.py` reads each file from the named commit and accepts either form: **all 14 hashes match** (agent files, `ds_manifest.py`, `run_agent.py`, `manifest.json` and `literature_cache.json` as CRLF; the three round-2 scripts as LF).

**11.3 Claims that went beyond the data** (corrected in README and summary):
- Round 2 was described as "confirmation on new data". It uses the same 12 regions and the same 48 tiles as round 1, each under a different condition, and `high_gate@2/3` had already been seen to win on the 496 shifted episodes that contain them. Round 2 was new episodes, not new samples.
- The round-2 gap of `high_gate@2/3` over `always_high` (+0.08) has a 95 % bootstrap interval over regions of [−0.19, +0.38]; it comes almost entirely from the VEGA3 microscope and reverses with a −1 penalty. Post hoc analysis: `eval/posthoc/robustness.py`, `results/posthoc/robustness.md`.
- "Vision did not change decisions" was wrong: removing vision changes the action in 19 % of episodes (8 % between identical repetitions). It did not improve utility.
- "Learned policies do not transfer" was too broad: `high_gate` itself uses the calibrator learned on two specimens. What failed to transfer was mainly the choice of which view to buy.
- "The bottleneck is specimen diversity" was not tested. Instrument diversity is an equally open candidate (training on all instruments of the same specimens cut the `bse_low` shift error from 12.2 to 5.1 pp).
