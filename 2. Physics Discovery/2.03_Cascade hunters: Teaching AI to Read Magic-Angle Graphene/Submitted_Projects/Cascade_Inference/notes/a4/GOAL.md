# Research assignment — a4

## Can a model learn to separate material properties from instrument errors?

Train an independent, CPU-only predictor of twist angle $\theta$ (degrees), dielectric screening $\epsilon$ and tunnelling ratio $r=w_0/w_1$ from one distorted differential-conductance map. Test whether learning from repeated simulated measurements of 86 theoretical IPT cascades improves the official weighted near-hit rate over `baseline/official`. A reproducible loss, a demonstrated shortcut or evidence of non-identifiability is a useful result.

**The motivating idea is to give experimental distortions explicit correction terms.** If changing the gate zero translates a sequence of resets while changing the gate scale stretches their separation, can a learner recognize those changes while retaining sensitivity to the material? Compare direct learning, robustness to additional calibration changes and explicit supervision of those changes. The distinguishing question is what the model learned from synthetic measurements.

## Assignment and authority

| Item | Agreement |
| --- | --- |
| Owner | Independent A4 researcher, slug `a4`, assigned worktree on `agent/a4` only |
| Reviewed base | `01f29085bd6303f2576d3a0df5baf0d7483baf83` on both published `main` and `agent/a4`. Record the actual starting HEAD and any local lead changes. |
| Protocol | `AGENTS.md`, `README.md`, `docs/protocol.md` v1 and `GOAL_TEMPLATE.md` govern this work. This assignment grants no exceptions. |
| Inputs | Pinned starter `8939a6f1ddae4e637b2b1c8d1a9452294f72674d`, dataset `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, indexed `cascade-v1` training draws and public IPT theory |
| Deadline | One allocation of **45 cumulative compute minutes** or the lead's earlier cutoff. No automatic renewal on restart. |
| Lead review | Prepared 2026-12-17. The lead's explicit assignment of this version constitutes approval. Record the actual approver, UTC date, base, goal digest and any amendments in the A4 ledger before research. An existing approval of identical content suffices. |
| Prior exposure | The design draws on Nilesh's calibration intuition, public challenge material, the published baseline and literature. Other approaches exist. No candidate scores, fitted corrections, code or predictions are inputs to A4. Disclose any additional exposure. No A4 result is presumed. |

The lead may supply this file at `./GOAL.md` or as the approved assignment in the session or `notes/a4/GOAL.md`. Treat a root copy as read-only. Do not alter the lead’s Git configuration to accommodate it. Preserve an identical approved copy in `notes/a4/GOAL.md` for the local commit if absent. If versions conflict, stop for the lead. A missing root copy alone does not invalidate an approved assignment. A root file that makes Git dirty must be resolved by the lead before a clean run. Never stage, move, ignore or delete a lead-owned file.

1. Read the governance files and approved goal. Check `pwd`, `git branch --show-current`, `git status -sb` and `git rev-parse HEAD`. Confirm the A4 worktree, ownership and compatible base. Stop on conflict, missing approval or incompatible instructions. Do not switch branches.
2. Own only `approaches/a4/`, `configs/a4/`, `notes/a4/`, `results/curated/a4/` and `figures/curated/a4/`. Use this tree's ignored runs, scratch, artifacts and caches only. Never write through symlinks or inspect sibling checkouts. The lead owns root files, shared code, tests, docs, data, pins, evaluator, baseline, freezes and submission.
3. Use small append-only local commits. Inspect staged paths and diffs, stage explicit owned paths and commit plans, code and configs before runs. Keep Git clean throughout evaluation. No history edits, stash, reset, clean, forced staging, worktree management, shared Git changes, merges, remote writes, uploads, publishing, submission or delegation. Report blockers. Do not modify guards, fetch data or install packages.
4. A4 must stand alone. No candidate imports, result reuse, hybrids, template-correlation voting, per-map calibration search, hand-extracted cascade-feature matcher or fallback to another approach. The official baseline serves only as comparator. No new DMFT, QMC fitting, experimental analysis or competition submission here.

## Scientific claims and tests

Let $k$ index an IPT cascade with material label $y_k=(\theta_k,\epsilon_k,r_k)$ and spectral function $A_k$. Generate observations according to

$$
X=\mathcal F(A_k,\eta,\xi),\qquad
V_g=V_0+s\nu+c\nu^2,\qquad
E_{\rm sampled}=V_b-\delta E-\gamma\nu .
$$

Here $V_g$ is gate voltage in V, $V_b$ is bias in mV with the corresponding energy in meV, $\nu$ is filling, $s$ is the gate lever arm and $\xi$ denotes random measurement noise. The nuisance vector $\eta$ also includes resolution, temperature, filling inhomogeneity, tip coupling and background. A common shift or stretch can mimic a change in the energies or positions of cascade branches. Broadening can erase information altogether.

A classifier approximates the simulator-conditional probabilities

$$
p_{\rm sim}(k\mid X)\propto p_{\rm train}(k)
\int p(X\mid k,\eta)\,p_{\rm train}(\eta\mid k)\,d\eta .
$$

Record the effective training prior. The grid need not be Cartesian or uniform in each coordinate. Inspect the public index for duplicate material triples, missing combinations and other theory parameters. Merge observational targets with identical triples for supervised labels and grouped splits, and disclose remaining latent variation. Use 86 output classes only if the triples are unique. Never infer a hidden template ID from data layout.

| Claim | Matched test | Evidence against the claim |
| --- | --- | --- |
| H1, primary | A locked A4 model improves weighted near hits over the official matcher on new draws from the same simulator. | A nonpositive paired difference fails the improvement target. A wide interval leaves the magnitude unresolved. |
| H2, correction terms | With identical paired views, capacity and fitting budget, supervising an added calibration change improves material recovery over augmentation alone. | No gain, a loss, or accurate distortion prediction without better material recovery. |
| H3, robustness | Exposure to varying instrument settings preserves material predictions under independent perturbations and unfamiliar combinations. | Predictions change materially with nuisance variation, or gains disappear when measurement conventions change. |
| H4, interpolation | A material regressor transfers to unseen interior parameter combinations. | It fails to improve on a training-only constant predictor or cannot distinguish adjacent supported values. |

**Separate the claims.** Repeated draws create additional observations of 86 configurations. An improvement on known configurations establishes neither physical interpolation nor experimental validity. Reserve confirmation of H1 for the lead. Label H2–H4 exploratory.

## Data boundaries and fixed design

Use only `from src.synthetic import training` and `sample, label = training(i)` for indexed draws. Use `cascade_hunters` for permitted public theory. Never call private simulator streams, reconstruct seeds, recover tuning labels or create a substitute evaluator. The shared generator samples templates with replacement and balances the four profiles by three levels within shuffled blocks of 12. It uses the mirrored grid, Wong low-resolution measurement, 0.7–1.3 jitter and float32 round-trip. Preserve this reference distribution.

Use the following half-open **training index** ranges. These partitions are all internal to A4. They do not replace the shared tuning split.

| Purpose | Indices | Policy |
| --- | --- | --- |
| Fit and learning curve | `[0,N)` for N = 120, 516, 1,032, 2,064, 4,128 | Nested prefixes. First 24 draws are the timed smoke pilot. Include them in the 120. Never assume equal counts by template. |
| Internal training checks | `[12000,12240)` | First 60 for the smoke curve, then all 240 if affordable. Use the same subset for comparable curve points. Check numerical stability and the predeclared scaling rule. |
| Probability calibration | `[24000,24240)` | Optional, disjoint training-only calibration. Use only to fit the predeclared probability scale or residual model. |
| Internal diagnostics | `[36000,36240)` | Once after the A4 decision is locked. Run prespecified stress tests and grouped evaluations here. Never feed results into model selection. |

- Use training index as the parent key for splitting only. Keep every derived view, crop, mirror and pair with its parent. Record index intervals, group counts, class coverage, missing classes and augmentation lineage. Audit parent disjointness and duplicate generation on training products only. Do not fingerprint evaluation samples or search for overlap with blind files. Unknown overlap stays unknown.
- Seed **31** for the primary fit, **73** for a prespecified stochastic replication, **4101** for training augmentation, **4102** for diagnostic perturbations, **4103** for label permutation and **4104** for resampling. Derive child streams deterministically by role, parent and view. Shared ablations get the same data and randomness. Never use index, seed, class order or random state as a predictor. No best-seed selection.
- Fit normalization statistics, PCA, embeddings, feature choices, target scaling, class priors and regularization on the fitting partition only. Freeze all fitted transformations before prediction. Deterministic single-map normalization is allowed. Keep calibration separate. Never refit on tuning or diagnostics. Record inner fitting splits before any iterative early stopping.
- The fixed **60 synthetic tuning** cases belong to the canonical runner. Use aggregate results only. No manual examination of individual errors, pooling, test-time adaptation or cached prediction features. The lead alone handles official dev, holdout, real data, full checks and any separately authorized blind work. No reading, counting, hashing or inspecting blind files by A4. Never use published answers, metadata, measured angles or external fits.
- Quarantine suspected leakage, preserve evidence, identify affected runs and notify the lead before continuing. No silent split replacements, cherry-picking or dropped hard cases.

## Predictor and correction experiment

**Default representation.** Start with measured $dI/dV$ on a common physical grid. A reasonable first choice is $|V_b|\le60$ mV and $|V_g|\le30$ V, with antialiased pooling, per-column normalization with a fixed stability floor and preserved spatial positions. Verify support on permitted training data before locking. Use a fixed narrower common interior if perturbations require it. Record units, interpolation, smoothing, dimensions, clipping and edge policy. Avoid stretching each map to its own endpoints. Use only measured physical values to locate coordinates. No prediction from width, endpoints, padding, missingness, filenames, identifiers, order, precision, generator artifacts or difficulty. No arbitrary flips, rotations or transformations that erase energy or filling information.

**Low-cost starting point.** Pool to roughly 500–1,500 features. Consider a training-only SVD/PCA bottleneck of 32–128 dimensions or regularized linear features. Use stable primal ridge or a small multinomial model with NumPy/SciPy. For one-hot targets $Y$ and centered features $Z$, a useful baseline is

$$
\widehat W=\arg\min_W\lVert ZW-Y\rVert_F^2+\lambda\lVert W\rVert_F^2 .
$$

Decode by maximum score, with a fixed lexical tie order. Ridge scores alone are not probabilities. Retain the full target vocabulary, flag unseen classes and define their treatment in advance. Never drop evaluation rows from classes absent in the pilot.

**Regression alternative.** Predict $\theta$ and $\epsilon$ jointly, scaled by 0.02° and 1 respectively, with squared or Huber loss. Classify $r$ over the actual theory values. Declare support bounds, projection and tie rules before fitting. Report continuous errors before any grid projection. A mean between two modes can have little physical support.

**Learning the corrections.** The public `training(i)` label contains the material triple, profile and level. It omits realized nuisance coefficients. Profile and level are for training audits and stratified analysis only. Never reconstruct the hidden coefficients. Instead, generate a second view $X'=T_uX$ of a training observation using an independently known **additional** transformation. For example, evaluate the original map at

$$
V_g'=(V_g-b)/(1+a),\qquad V_b'=V_b-d .
$$

Start with independent symmetric continuous draws $|b|\le0.5$ V, $|a|\le0.03$ and $|d|\le0.5$ mV. These are medium-scale perturbations motivated by the public simulator. They are incremental stressors, not the true total instrument calibration. Use the same physical crop and interpolation path for controls, including identity views. Transform from the original supported map before cropping. Avoid extrapolation, empty borders and markers of transformation strength. Keep parent weights equal and count unique parents separately from views.

Compare three conditions in order, using the same base representation, matched sample exposure and optimization budget.

1. **Direct** learns material labels from the unmodified observations.
2. **Augmented** trains on both views with the same material label. A small consistency penalty between material predictions is an optional preregistered substitute.
3. **Joint** adds a training-only task to predict standardized $u=(b,a,d)$ from paired representations. A possible objective is

$$
L=L_y(g(h(X)),y)+L_y(g(h(X')),y)
+\alpha L_u(B[h(X')-h(X)],\widetilde u).
$$

Use a **shared trainable bottleneck** such as a low-rank linear projection with coupled supervised loss, or a small nonlinear encoder if affordable. A fixed PCA followed by independent ridge heads cannot transfer auxiliary supervision to the material predictor. Verify that the auxiliary loss can change the shared parameters. Compare against the same architecture with $\alpha=0$. Predict material properties from one map alone at inference. Never supply a clean reference view or true nuisance label. Report auxiliary error by coordinate against zero-change prediction on held-back pairs. If a credible coupled fit cannot fit the budget, skip it and mark H2 unresolved.

Methodological freedom covers feature compression, losses, numerical solver, regularization, model family and diagnostics within these boundaries. Before observing comparison results, commit the exact design, fixed hyperparameters, scaling gate and variant names. Justify substitutions and preserve the same hypothesis, comparator, resource limits and look count. No open-ended search, new libraries, architectural sweep or changes motivated by tuning errors.

## Execution order and budget

Use `source env.sh` at the root in each shell and `.venv/bin/python`. Stay inside the provisioned lock. Use standard Python, NumPy, SciPy, the pinned challenge package and available plotting tools. No scikit-learn, PyTorch or GPU assumption, dependency changes, downloads, solver sweeps or parallel jobs.

**Hard limits** are one job at a time, at most two assigned logical CPUs, single-thread numerical libraries, 6 GiB total RAM, 8 GiB additional disk and 45 minutes cumulative compute including checks, simulation, training, testing, runner overhead, diagnostics and exports. The worker's 30-minute prediction timeout is inside the same allocation. Monitor elapsed time, peak RSS and disk growth. Record projected build plus prediction time for 240 maps without opening any reserved split.

| Target minutes | Work, in order |
| --- | --- |
| 0–5 | Commit the plan. Check theory and tests. Time 24 training draws, preprocessing and one small fit. Run the official tuning comparator once. |
| 5–17 | Run the nested direct learning curve. Lock a feasible common parent count and feature budget. Secure a reproducible direct predictor first. |
| 17–30 | Fit matched augmented and joint variants, then regression if feasible. Test a representation ablation and uncertainty calibration only with remaining capacity. |
| 30–39 | Run locked candidates in order, make the aggregate selection, then perform training-only diagnostics on the locked design. |
| 39–45 | Preserve evidence, finish tests, aggregate figures and handoff. No new candidate search. |

Time boxes are planning targets. Preserve six minutes for closeout. Budget the baseline, one direct tuning run and shortcut checks before optional work. Stream compressed features and sufficient statistics, avoid dense sample-by-sample kernels and full-map caching. Forecast the next stage from measured throughput and matrix sizes with at least 25% time headroom. Stop scaling if the next stage threatens a cap, the deadline or reserved closing work. Stop before reaching hard limits and record partial outcomes.

**Learning curve.** Use the same direct model and fixed internal checks at each affordable prefix. Plot weighted near hits and material errors against unique parents, with effective class coverage, generation time, fit time, peak memory and prediction latency. Advance from 120 only if the pipeline passes integrity tests. Aim for at least two sizes. Record the class histogram at each size. Run one fixed fit per curve point, with no parameter sweep. Stop at 4,128 or after two successive weighted gains below 0.01 at comparable check sizes once all target triples have appeared. Lock the last feasible prefix under this rule, never the luckiest peak. A change from 60 to 240 internal checks requires recomputing comparable points on the same subset within budget. These are training diagnostics, not confirmation.

**Tuning register.** Cap this assignment at **seven runner invocations total including the baseline**, below the protocol ceiling. Count failures and interrupted attempts conservatively. No retries, replacement slots or look recycling. A failed baseline blocks a comparative claim. Commit the complete eligible roster before the first A4 tune run. Use these slots in order, skipping infeasible optional ones with reasons.

| Look | Spec | Role |
| --- | --- | --- |
| 1 | `baseline/official` | Mandatory unchanged reference, once |
| 2 | `a4/direct` | Primary simple candidate, seed 31 |
| 3 | `a4/augmented` | Same fit with added calibration variation, seed 31 |
| 4 | `a4/joint` | Matched shared representation with auxiliary supervision, seed 31 |
| 5 | `a4/regression` | Alternative material targets, seed 31 |
| 6 | `a4/representation` | Diagnostic only, remove or replace the direct model's compression, seed 31 |
| 7 | `a4/repeat` | Diagnostic only, repeat the first eligible stochastic variant in table order at seed 73. Skip if deterministic. |

If the simple direct model differs from the joint architecture, use the same trainable architecture for augmented and joint and disclose the extra difference in the direct comparison. Attribute only their difference to correction supervision. Each canonical config is a single frozen predictor. Predeclare all training jobs, control fits, seeds and resource caps, including those off-runner. No internal substitute leaderboard. A stochastic repeat measures sensitivity, never supplies a replacement candidate.

## Evaluation, confidence and decision

For each level $l$, report sample count, exact rate, near rate $H_l$, absolute errors averaged separately for $\theta$ and $\epsilon$, available joint coverage and runtime. A near hit requires $|\Delta\theta|\le0.02^\circ$, $|\Delta\epsilon|\le1$ and equal $r$. Use the shared scorer unchanged, never target numerical slack. The primary statistic and contrast are

$$
S=(H_{\rm easy}+2H_{\rm medium}+3H_{\rm hard})/6,\qquad
\Delta S=S_{\rm A4}-S_{\rm official}.
$$

For internal training checks also report $r$ accuracy, profile-by-level errors with counts, class coverage, systematic signed errors and confusion among nearby material triples. Where probabilities are credible, compare maximum class with a **training-only diagnostic** that sums probability inside each admissible near-hit window. Keep the registered tuning decoder fixed. No template-correlation inputs or post-hoc rule changes.

**Uncertainty.** On the calibration partition alone, a classifier may fit a scalar temperature by cross-entropy. On independent internal diagnostics report log loss, Brier score, reliability with bin counts and accuracy versus confidence under shift. Report any zero-support problems. For probabilities $q_k$, compute each marginal mean and spread from $\sum_k q_k y_k$ and the weighted centered second moment. Report multimodality and any gap between the submitted point and posterior mean. If reporting sigmas, evaluate coverage around the actual prediction, average interval width and coverage by level. The official joint two-sigma check covers only $\theta$ and $\epsilon$. Discrete probabilities and solver bias preclude a blanket Gaussian coverage claim. Omit all sigmas if unsupported. Never inflate them for coverage.

**Comparison and selection.** Require complete comparable runs, identical protocol, dataset, lock, split, `inputs_sha256`, unchanged shared evaluator and equal rules. No missing predictions. Use only aggregate tuning records to select among eligible looks 2–5. Choose the highest $S$. Break exact ties by higher hard near rate, then earlier table order. Report every comparison, failure, seed and look. Predeclare +0.02 absolute as a practical target. With 20 hard tuning cases one changed hard hit moves $S$ by 0.025, so tuning gains are provisional. Recommend at most one locked candidate for lead review if it beats the matched baseline, passes integrity checks and fits resources. Flag gains below target as small. Otherwise recommend no advancement and report the strongest valid negative result. Do not substitute another candidate if a post-selection audit invalidates the winner.

For available paired correctness indicators, resample pairs within level 5,000 times with seed 4104, recompute $\Delta S$ and report a 95% percentile interval. Apply to the internal matched comparisons where labels are permitted. If only tuning aggregates are available, report the point difference and explicitly defer paired intervals to the lead. Never recover tuning answers or infer paired uncertainty from marginal totals. Discuss dependence among repeated templates and selection across multiple looks. Optionally resample physical groups as a training-only sensitivity check.

**Lead-only confirmation proposal.** The lead owns the actual freeze, multiple-comparison policy and final decision. Suggest one prespecified A4 contrast against the matching baseline in the same fresh 240-case cohort. Call the improvement practically and statistically supported only if $\Delta S\ge0.02$ and the paired interval excludes zero on the positive side under the lead's policy. Otherwise distinguish small, inconclusive and negative outcomes. Tuning, published scores and dev cannot establish this claim. No model changes after lock. Future redesign requires a new assignment and fresh confirmation.

## Challenge memorization and shortcuts

Run reproducibility checks before tuning. Run the remaining diagnostics in priority order after selection, with training data only. Plan them before computing. Preserve identical parent sets across comparisons, log support and exclusions, and label missing evidence.

1. **Negative control and reproducibility.** Confirm deterministic replay of training draws, parent separation, fixed feature dimensions, finite outputs and prediction invariance to order, batch composition and repeated calls. After selection, refit the cheap direct pilot with labels permuted across parents, keeping related views together. Compare with a constant predictor from the training prior and the unshuffled pilot. Unexpected persistent signal warrants a contamination audit. Never train on prohibited cues, even as a control.
2. **Measurement dependence.** On paired diagnostic parents, test an identity resampling control and independently varied gate offsets, stretches and bias shifts, including a predeclared new combination. Test narrower common support or modest resolution changes. Keep dimensionality and physical coordinates meaningful. Measure prediction flips, changes in error and confidence, and distinguish loss of signal from interpolation artifacts. Use one-side masking only as an explicitly artificial sensitivity check because the theory grid mirrors negative filling. Never exploit boundaries, pixel fingerprints or exact mirror artifacts.
3. **Unseen material points.** If affordable, refit the regressor from scratch on the locked prefix after excluding every member of one interior angle slice. Choose the available interior angle nearest 1.06° with bracketing angles at matched $(\epsilon,r)$, ties to the lower angle, from the public grid alone. Remove all its related observations from every fit, transform, inner check and calibration operation. Fix this probe's feature dimensions and regularization before observing results. Evaluate solely on corresponding diagnostic parents. Report counts and errors for bracketed versus unsupported triples and compare with a training-only constant predictor. If too few examples exist, report insufficiency. A constant angle across the slice makes low angle error alone weak evidence. Report recovery of the other coordinates and any collapse to the grid center.
4. **Profile transfer, optional.** Refit once excluding all mixed-profile parents from every fitting step and evaluate on mixed diagnostic parents. Compare with the same model trained with mixed examples. Disclose training-size and support differences. A mixed profile in training cannot serve as an unseen-profile test.

The simulator fixes a particular solver, energy resolution model, tip model, filling discretization and particle-hole construction. IPT can narrow pinned windows and advance resets relative to QMC. Even perfect recognition could learn solver-specific signatures. Explain how a future lead could test matched QMC observables, residual structure, blind experimental fits and same-device consistency. Draw no experimental parameter conclusions from this assignment.

## Interface, provenance and handoff

Use only the shared runner for comparison. From the assigned clean root, run the applicable commands below. Execute the baseline exactly once. Replace `direct` with each other approved spec at its scheduled look.

```bash
source env.sh
.venv/bin/python -m evaluation.check theory
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m evaluation.run tune baseline/official
.venv/bin/python -m evaluation.run tune a4/direct
```

- **Code and tests.** Commit training, regeneration, figure scripts and local tests under `approaches/a4/`. Record exact commands for those tests. Export `build(config, seed, files)` in `approaches/a4/method.py`, returning `predict(sample)`. Only committed local Python sources are staged. Use local imports and explicit generators. The isolated worker receives one read-only map with `bias`, `gate`, `didv`, `current`. Return plain finite JSON numbers for `theta`, `eps`, `w0w1`, optionally all three nonnegative `theta_sigma`, `eps_sigma`, `w0w1_sigma` on every row. Reserve stdout for the protocol. No sample logging, filesystem writes, external commands, network or cross-case state during prediction.
- **Configurations and regeneration.** Commit `configs/a4/<variant>.json` with nonempty `plan`, integer `seed`, object `params` and optional top-level `files` mapping flat artifact names to full SHA-256 digests. Only safe training-derived products under ignored `artifacts/a4/`, with pickle disabled. Record exact training command, inputs, code SHA, lock digest, seed, revisions, shape, dtype, transforms and hashes. Give the lead a deterministic rebuild and verification recipe. Never commit binaries, raw maps, row-level outputs, private material or notebook outputs.
- **Evidence.** Preserve every runner plan, CSV and record unchanged in ignored `runs/`. Add `notes/a4/<run-id>.md` with interpretation and limitations. For every off-runner experiment, including pilots, diagnostics and failures, create its ID before computing with `.venv/bin/python -c 'import uuid; print(uuid.uuid4().hex)'`. Use the protocol ledger with UTC start, owner, hypothesis, comparator, full SHA, pins, command, config, seeds, split and ranges, status, resource use, metrics by level, outputs and hashes, exclusions, uncertainty, limitations, deviations, related runs and follow-up. Mark interrupted plans incomplete. Preserve negative results.
- **Reviewed outputs.** Provide a small aggregate comparison and learning-curve table in `results/curated/a4/`. Export a learning curve and a figure comparing baseline and variants by difficulty in `figures/curated/a4/` when supported. Include a calibration or robustness panel if measured. Add captions, run IDs, counts, units, uncertainty definition, regeneration instructions and source/license checks. Use vector or high-resolution exports. Keep each tracked file below 1 MiB. If only one size completes, report a single measured point and the limiting cost.
- **Decision note.** In `notes/a4/`, give the lead a complete run/commit index, look count, comparison with the matched baseline, correction-term findings, failure cases in aggregate, compute consumed, skipped tests and reasons, reproducibility status, limitations and one exact freeze recommendation or none. Include all prior exposures and approvals. Stop at handoff. No lead-only runs, freeze edits, blind processing, push or submission.

## Selected references

- [Challenge rules and physics](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/docs/index.md), [measurement operator](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/src/cascade_hunters/_pseudoexp.py) and [profiles](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/src/cascade_hunters/_pseudo_set.py). The local protocol determines access.
- [Rai et al., Physical Review X (2024)](https://doi.org/10.1103/PhysRevX.14.031045) on charge redistribution and correlations in twisted bilayer graphene.
- [Sobral et al., Nature Communications (2023)](https://doi.org/10.1038/s41467-023-40684-1) on inferring microscopic order from STM in a related moiré system. The study motivates testing whether correlations across energies carry material information.
- [Cranmer, Brehmer and Louppe (2020)](https://arxiv.org/abs/1911.01429) on simulation-based inference and [Tobin et al. (2017)](https://arxiv.org/abs/1703.06907) on domain randomization.
- [Kapoor and Narayanan (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/) on leakage and the relationship between split design and scientific claims.
- [Hermans et al.](https://arxiv.org/abs/2110.06581) on posterior overconfidence, [Guo et al. (2017)](https://proceedings.mlr.press/v70/guo17a.html) on temperature scaling and [Ovadia et al. (2019)](https://arxiv.org/abs/1906.02530) on uncertainty under distribution shift.
