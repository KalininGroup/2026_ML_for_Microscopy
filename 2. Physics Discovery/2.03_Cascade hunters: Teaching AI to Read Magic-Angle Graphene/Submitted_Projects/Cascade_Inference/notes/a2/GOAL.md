# Research assignment — a2

**Weighted Multi-Template Inference for Cascade Hunters · Task 2**

Can the second, third and subsequent spectral matches tell us something useful about the material that the best match alone misses? Test this by holding the official spectral comparison fixed and changing only how its 86 scores become a prediction. A reproducible negative result is a complete outcome.

## Mandate and preflight

- **Owner** A2 researcher on `agent/a2`, in the assigned A2 worktree only. Lead and reviewer is Nilesh Garg. Reviewed common base for `main` and `agent/a2` is `01f29085bd6303f2576d3a0df5baf0d7483baf83`. Record actual starting SHA and any intervening lead changes. Resolve unexpected divergence with the lead.
- **Approval** Prepared 2026-12-17. The lead's explicit assignment of this exact version constitutes approval to begin. Record the approval message or reference, actual approval date, goal digest and base in `notes/a2/`. If approval was supplied with the assignment, use it. No amendments at issue. Log changes with rationale, timing, evidence already seen and lead approval for material changes before execution.
- **Placement** The lead supplies this file at `./GOAL.md` and owns that root path. Preserve the identical approved text in `notes/a2/GOAL.md` and commit the owned copy before experiments. Check an existing copy for identity first. Never stage, edit, hide or remove the root file. If the root copy leaves Git dirty, have the lead commit it on this worktree before the canonical runner. Report conflicts rather than bypassing checks.
- **Authority** Read `AGENTS.md`, `README.md`, `GOAL_TEMPLATE.md`, `docs/protocol.md` and this goal. The working agreement and protocol v1 govern. Check `pwd`, `git branch --show-current`, `git status -sb` and `git rev-parse HEAD`. Stop on an unapproved goal, wrong branch, unexpected ownership conflict or missing safeguards.
- **Deadline** Hand off within this session at the first resource limit or earlier lead deadline. Maximum 45 cumulative compute minutes. No extension without lead allocation.
- **Prior exposure** The original proposal was to combine two, three or more matched images in proportion to match quality. The published grid, scoring rules, baseline aggregates and prior discussion of distortion failures informed this plan. No assumed gain, target leaderboard number, other method's result or prior case-level observation may drive fitting or selection.

Own only `approaches/a2/`, `configs/a2/`, `notes/a2/`, `results/curated/a2/` and `figures/curated/a2/`, plus this tree's ignored runs, scratch, artifacts and caches. Use small append-only local commits with explicit owned paths and reviewed staged diffs. Keep the worktree clean during runs. No shared edits, dependency changes, sibling inspection, writes through symlinks, history or worktree manipulation, remote operations, publication, submission or additional agents. Escalate shared needs to the lead.

## Scientific question and hypotheses

A pseudo-experiment has one generating IPT spectrum. Distortions can swap the ranking of neighbouring spectra while preserving a cluster near the true parameters. Treat templates as competing explanations of one map. Averaging spectral intensities would imply a different forward model. Combine the evidence for parameter triples instead.

1. **H1, primary.** A similarity-weighted decision over several templates improves the official weighted near-hit rate over top-1 on fresh synthetic realizations. The default contrast is `a2/window5` versus `baseline/official`. A nonpositive difference fails to support the predicted direction.
2. **H2, mechanism.** Similarity gaps add information beyond rank membership. Compare weighted and uniform votes at fixed K, then compare voting and joint decisions at fixed weights. If only the decision changes the score, attribute the improvement to the loss function. Claim better physical recovery only with supporting exact-hit and parameter-error evidence.
3. **H3, uncertainty.** When highly ranked templates disagree, errors should become more frequent. On reserved training diagnostics test whether predicted near-hit confidence beats a constant fit-set success probability in Brier score and whether lower-confidence groups have higher error. Confident shared failures count against this hypothesis.

**Isolation.** Preserve the starter's nominal axes, preprocessing, template rendering, inputs and correlation definition. No fitted offsets, stretching, warping, distortion search, alternative feature extractor, learned map predictor, new solver points, cross-method products or hybrids. Scalar probability calibration on synthetic training is allowed. It never changes the measured axes. Choose numerical methods, internal organization, diagnostic plots and equivalent implementations freely within these boundaries.

## Evidence model and decisions

Let $X$ be one map, $z_i=(\theta_i,\epsilon_i,w_i)$ an IPT grid point with $w_i=w_0/w_1$, and $r_i$ its official Pearson correlation. Use the pinned `Baseline.scores(didv, gate)` or demonstrate numerical and top-1 parity on training inputs. Preserve nominal $\nu=V_g/9.5$, the $\pm60$ mV window, nonnegative clipping, column normalization, 1.5 meV smoothing and starter indexing. Keep the starter's deterministic tie order.

Let $S_K$ index the K largest scores. For prior masses $\pi_i$ define

$$
q_i^{(K)}=\frac{\mathbf 1[i\in S_K]\,\pi_i\exp\{\beta(r_i-r_{\max})\}}
{\sum_{j\in S_K}\pi_j\exp\{\beta(r_j-r_{\max})\}}.
$$

Start with equal mass per template, matching synthetic v1 sampling. At $\beta=0$ this gives uniform votes. Increasing $\beta$ favours closer matches. Fit one nonnegative inverse temperature on the **full 86-way distribution** by minimizing generating-template log loss on the fit range only. Use stable normalization, a bounded search declared before fitting and report boundary solutions. Truncate and renormalize only for the specified decisions. Never fit log loss on a distribution assigning zero to excluded truths. With uniform priors a monotone transform followed by argmax simply reproduces top-1.

**Proportional voting.** Also test the original literal weighting $q_i\propto\max(r_i,0)$ on the top five, with uniform fallback if all vanish. For every voting variant choose the ratio with the greatest summed weight, then take conditional weighted means of angle and screening within that ratio. Resolve ratio ties by highest ranked member. Keep the means in physical units and report off-grid frequency on training diagnostics. Never average the categorical ratio into a new class.

**Joint decision.** For a proposed triple $a$ define

$$
H(a,z_i)=\mathbf 1\{ |a_\theta-\theta_i|\leq0.02^\circ,\quad
|a_\epsilon-\epsilon_i|\leq1,\ a_w=w_i \},
\qquad
a^*=\arg\max_{a\in A}\sum_i q_i^{(K)}H(a,z_i).
$$

Use the same 86 physical grid actions $A$ for all window variants, including K=1 as a training parity check. Break ties by greater individual mass, then higher original correlation, then starter order. Compute nominal windows in physical grid units. Use the unmodified scorer for evaluation. No numerical-slack optimization, artificial boundary shifts or contrived off-grid hedges. The 1/2/3 difficulty weights apply to evaluation only.

**Likelihood sensitivity.** Under an unknown positive amplitude and independent Gaussian residuals, a profiled log likelihood, up to an additive constant, is proportional to $-\tfrac12\log(1-\max(r_i,0)^2)$. Protect the logarithm numerically and fit its multiplier separately by the same training rule. Adjacent pixels share smoothing, normalization and instrumental errors. Raw pixel count is unjustified as an independent sample size. Treat both score families as approximate weights until tested. Do not multiply correlated template votes as independent observations.

## Data, diagnostics and contamination controls

Use the pinned offline Python 3.12 environment, NumPy, SciPy and available locked plotting tools. Starter `8939a6f1ddae4e637b2b1c8d1a9452294f72674d`, December 15 dataset `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, simulator `cascade-v1`. Read the 86 IPT templates via `cascade_hunters`. Use no QMC or experimental data in A2.

| Partition | Fixed use |
|---|---|
| `src.synthetic.training(i)`, indices 0–479 inclusive | Fit temperatures and constant confidence reference. Use the first 12 for timing and parity before completing the same range. |
| `training(i)`, indices 480–719 inclusive | One reserved diagnostic pass after fitting and locking the variants. No refitting, tuning, endpoint changes or ranking candidates here. |
| Synthetic tuning, 60 maps | Canonical runner only, aggregate comparison and selection under the look cap below. |
| Official dev, independent holdout, real and blind | Lead only. No agent access, enumeration, hashing, generation, scoring or inference. |

Record all ranges, embedded index-derived streams and any uncompleted blocks. Never move examples or related views across partitions. Use method seed **31** once per A2 configuration, unchanged baseline seed, paired bootstrap seed **20261217** with **10,000** repetitions. Use explicit generators and stable ordering. Repeated deterministic checks on training establish reproducibility only.

Predict independently from one read-only sample and frozen theory or training products. No pooling, online adaptation, stored prior predictions as inputs, answer reconstruction or use of IDs, order, metadata, difficulty, profile, seeds, labels, filenames, shapes, rounding, missingness or simulator artifacts as shortcuts. Measured axes may be used physically. Keep labels outside prediction. Only training diagnostics may join training truth to completed predictions. Quarantine suspected contamination, document affected evidence and notify the lead immediately.

### Diagnostics before opening tuning

- Compute exact top-K recall and the fraction with **any** nominal near hit in the top K for K = 1, 2, 3, 5, 10. Count recoverable top-1 misses by level and distortion profile. This oracle bounds selection from those K templates only. It does not bound weighted means or decisions over all 86 actions.
- Inspect joint ambiguity, especially $\theta$ versus $\epsilon$ at fixed ratio. Report ratio confusion, top-two gaps, competing modes, and false consensus under mixed or miscalibrated distortions. Compare boundary and interior cases. The three ratio groups contain 20, 42 and 24 templates respectively. Separate unequal prior mass from genuine evidence. A training-only equal-ratio sensitivity check may help. Report the number of distinct generating triples represented and the uncertainty from repeated triples. New draws probe new instrument realizations on a known grid, not transfer to unseen materials.
- Separate changes that preserve every grid truth covered by top-1 from decisions that trade one set of truths for another. Count wins, losses and exact hits sacrificed. Include a training-only control that removes score gaps by giving the same five candidates equal mass under the joint rule. Gains from wider grid coverage alone do not establish better identification.
- For the primary and other exponential or likelihood decisions estimate confidence as $c=\sum_i q_i^{(86)}H(a,z_i)$ using the corresponding full score model. Report retained top-K mass, near-hit Brier score, reliability in five fixed equal-width bins with counts, ratio probabilities, joint template log loss and spread or covariance. Use the primary decision’s success frequency on indices 0–479 as its constant reference. Compare both on the same reserved cases. State when diagnostics are too sparse. These are tests of this matcher under this simulator, never proof of fundamental non-identifiability.
- If reporting sigmas, document the estimator and evaluate errors around the actual returned action. One defensible choice is the full-weight RMS distance from that action per coordinate. Distinguish this from standard deviation around the mean. Report interval widths and empirical joint two-sigma coverage for angle and screening. Treat ratio confidence categorically as well. No automatic 95% interpretation or inflation to increase coverage. Omit all three optional fields if unjustified.

## Ordered comparison and stopping rule

Commit the plan, tests, fitted values or artifact provenance, and all variant definitions before the first tuning look. Run one evaluation per row in order. Use the same data, scorer and budget. **Nine maximum tuning looks including baseline**, below the repository cap of ten. Count any attempted tuning launch against this plan. No rerolls, extra probes or substitution after seeing results. Record every attempt, including failed or incomplete runs.

| Look | Spec | Decision and purpose |
|---|---|---|
| 1 | `baseline/official` | Unmodified highest correlation, once |
| 2 | `a2/window5` | Primary, top-five exponential weights and joint utility |
| 3 | `a2/uniform5` | Equal votes and conditional means |
| 4 | `a2/proportional5` | Literal proportional votes and conditional means |
| 5 | `a2/vote5` | Exponential votes and conditional means |
| 6 | `a2/window2` | Joint utility with two matches |
| 7 | `a2/window3` | Joint utility with three matches |
| 8 | `a2/window86` | Joint utility without truncation |
| 9 | `a2/profile5` | Joint utility with the profiled Gaussian score |

The researcher may replace **look 9 only** with a motivated A2 weighting or decision alternative declared in the committed plan before fitting or viewing any results. In that case retain the likelihood comparison on training diagnostics. Record the rationale. All other new variants require a prospective lead amendment within the existing cap.

**Primary metric.** For per-level near-hit fractions $h_l$, use $S=(h_{easy}+2h_{medium}+3h_{hard})/6$. Report $S$ and paired differences in percentage points against the same tuning baseline. Also report n, exact and near counts and rates, mean absolute angle and screening errors, hard near-hit, available coverage, runtime and resources. A single hard tuning case changes S by 2.5 percentage points. Do not treat tuning rankings as confirmation.

**Selection.** Keep the primary comparison visible regardless of the winner. Among complete, valid, reproducible A2 runs rank by highest S, then higher pooled exact count, higher hard near count, then earlier matrix order. Recommend at most one finalist if it strictly exceeds the baseline on S. Otherwise recommend retaining the baseline. Label any decline in exact recovery, increased error or subgroup loss explicitly. A gain of at least 2 percentage points is a practical target, never a requirement to keep searching. A selected alternative remains exploratory until independently confirmed.

**Uncertainty on improvement.** Verify complete status, matching data revision, protocol, lock, split, `inputs_sha256` and unchanged shared evaluator. Resample paired cases within each level using identical indices for both methods and recompute S differences. Report the 2.5th and 97.5th percentiles, seed, repetitions and comparison count. Use this on the reserved training diagnostics. The tuning runner exposes aggregates only. Never reconstruct tuning labels or infer paired intervals from marginal rates. If no authorized paired summary is available, mark the tuning interval unavailable and request the lead's paired analysis at confirmation.

**Lead handoff.** Recommend a predeclared primary contrast on the lead's single frozen 240-map synthetic cohort, including baseline and the locked finalist. If the finalist differs from `window5`, distinguish its claim from H1. Recommend calling improvement supported only if the paired interval lies above zero under the lead's frozen multiplicity policy. Report inconclusive, negative and failed outcomes. Only the lead decides the freeze, runs dev once per locked finalist without reranking, and performs confirmation. Any design informed by holdout requires a new freeze and fresh cohort.

## Execution contract and budget

1. From the assigned root, `source env.sh` in each shell. Use `.venv/bin/python -m evaluation.check theory`, `.venv/bin/python -m unittest discover -s tests -v` and owned tests. Do not run the full snapshot or smoke checks. Verify top-1 parity, ties, finite weights, truncation, ratio handling, nominal threshold edges, separated modes, uncertainty schema, determinism and order independence on toy or training inputs.
2. Export `build(config, seed, files)` in `approaches/a2/method.py` returning `predict(sample)`. Build once. Return a plain dict of finite JSON numbers `theta`, `eps`, `w0w1`, optionally all three nonnegative `theta_sigma`, `eps_sigma`, `w0w1_sigma` consistently. No extra fields. Reserve stdout for the protocol. No sample logs, worker writes, subprocesses or network. Only committed local Python sources are staged.
3. Commit `configs/a2/<variant>.json` with nonempty `plan`, integer `seed`, `params` and optional `files` mapping flat names in `artifacts/a2/` to full SHA-256. Use safe formats and document how to regenerate every training product. Run `.venv/bin/python -m evaluation.run tune baseline/official` once, then `.venv/bin/python -m evaluation.run tune a2/<variant>` per table. Never modify the shared runner or its guards.
4. Use **one job, CPU only, at most two assigned logical CPUs, single-thread BLAS, 6 GiB RAM, 8 GiB additional storage, 45 minutes total compute**, including failed attempts. The 30-minute prediction timeout is inside that budget. Monitor elapsed time, memory and disk. Suggested allocation is 5 minutes for checks, 15 for fitting and diagnostics, 17 for tuning and 8 for analysis and handoff. Estimate remaining cost from measured timings before each phase. No solver sweeps or downloads.
5. Stop at the earliest deadline, resource cap, exhausted matrix or integrity failure. Skip work that cannot finish within the remaining allowance. If baseline parity fails, resolve it on training before tuning. Stop comparisons on failed baseline, mismatched inputs or untrustworthy evidence. Document failed or incomplete variants and their impact. No dropping cases, selectively abandoning poor results or claiming success from a partial screen. No further search to force a positive outcome.

## Required handoff

- **Runnable method** with committed owned tests, configs, reproducible training and figure commands, hashes, dependencies, tested SHA and a timing estimate for 240 maps derived from permitted runs only.
- **Complete ledger** under `notes/a2/`. Preserve canonical ignored run folders unchanged. Add `notes/a2/<run-id>.md` interpretations and limitations. For each non-runner training, exploratory, diagnostic or failed job generate a UUID per protocol and write the plan before computing. Record UTC start, owner, hypothesis, SHA, data revision, lock digest, command, config, seeds, ranges, status, time, resources, metrics by level, outputs and digests, exclusions, uncertainty, limitations, links, deviations and follow-up. Preserve every failed and negative result.
- **Aggregate table** in `results/curated/a2/` covering every planned row, run IDs, look count, missing work with reasons, primary contrast, mechanism ablations, paired evidence where available and the deterministic selection decision.
- **Three figures** in `figures/curated/a2/` covering training oracle recall and recoverable misses versus K, tuning score differences by level and overall, and training diagnostic reliability with counts plus ratio confusion or parameter ambiguity. Clearly separate populations. Attach versioned regeneration source, captions, run IDs, n, units, uncertainty definitions and credits. Use readable vector or high-resolution output. Explain any missing panel.
- **Research note** in `notes/a2/` with conclusions for H1–H3, the role of proportional weighting, shared distortion failures, grid effects, generalization limits, prior exposures, and one freeze recommendation or none. State exactly what remains for the lead. Review exports and staged paths. Keep each tracked artifact under 1 MiB. Never commit raw inputs, row-level outputs, credentials, private keys, environments, binaries or embedded notebook outputs.

## Scientific and technical references

- [Pinned baseline](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/src/cascade_hunters/baseline.py), [official scorer](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/src/cascade_hunters/score.py) and [IPT grid](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/blob/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc/theory/ipt/index.csv). Follow upstream attribution and data terms.
- [Zucker (2003)](https://arxiv.org/abs/astro-ph/0303426) derives a correlation likelihood under explicit noise assumptions. [Czekala et al. (2015)](https://arxiv.org/abs/1412.5177) explain the effect of correlated spectral residuals on uncertainty.
- [Tanaka et al. (2018), §4.2](https://arxiv.org/abs/1704.05988) motivate decisions under expected loss. [Tempel et al. (2025)](https://arxiv.org/abs/2503.24039) illustrate template marginalization. These are methodological analogies from astronomy.
- [Hermans et al. (2022)](https://arxiv.org/abs/2110.06581) motivate empirical checks for overconfident simulation-based inference. None of these studies establishes an A2 advantage on graphene.
