# Research assignment — a1

## Calibration-aware template matching for Cascade Hunters

**Decision.** Determine whether allowing plausible instrument corrections helps a single theoretical spectrum recover the material that generated a tunneling map. Recommend **one reproducible A1 configuration or none** for independent confirmation against `baseline/official`. A well-supported negative result completes the assignment.

| Assignment | Terms |
|---|---|
| Owner and destination | A1 Codex research agent, `agent/a1`, provisioned `cascade-agents/a1` worktree, `notes/a1/GOAL.md` |
| Reviewed base | `nileshgarg-tech/cascade-inference` at `01f29085bd6303f2576d3a0df5baf0d7483baf83` on both main and A1 |
| Authority | `AGENTS.md`, `README.md`, `docs/protocol.md` v1 and this goal, structured against `GOAL_TEMPLATE.md`. Shared rules take precedence. |
| Review and approval | Issued 2026-12-17. The lead activates this assignment by supplying it as approved. Record the lead's approval reference and actual date in the opening note. Never self-approve. No amendments at issue. |
| Deadline | One assignment, at most 45 cumulative compute minutes, or an earlier lead cutoff. Stop on the first limit. No budget reset across restarts. |
| Dependencies | Provisioned offline Python 3.12.3, pinned NumPy, SciPy, plotting tools and starter `8939a6f1ddae4e637b2b1c8d1a9452294f72674d`. Data revision `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`. Synthetic protocol `cascade-v1`. |

**Start with the preflight in Section 6.** Log the budget and evidence plan before the first job. Run Section 4 in order, apply Section 5 once and deliver Section 8 even if the result is negative.

### 1. Question and prior evidence

A calibration error can displace a whole cascade along gate voltage or bias. A nominal matcher can mistake that displacement for a change in twist angle, screening or tunneling. Give each template a bounded opportunity to correct the displacement, then ask whether the **physical label** improves. Measure how much freedom is useful before a wrong template can imitate the right one.

**Primary hypothesis.** On fresh draws from the shared simulator, the locked A1 matcher increases the expected difficulty-weighted near-hit rate relative to the official baseline. The null is a difference at or below zero. A gain of **3 percentage points** is the proposed practical target. **Mechanism prediction.** Gains should concentrate on miscalibrated and mixed maps, persist on identical interior pixels against an uncorrected control, and incur few losses on noisy-tip and warm-broad maps, where calibration is nominal.

**Prior exposure.** Phase 0 reproduced 0.833333 on official dev. An earlier review reported six miscalibrated and three mixed cases among nine failures of the near-hit criterion. That observation motivated the hypothesis and makes dev exploratory. It establishes neither the cause of the misses nor a target for tuning. Never reopen dev to check this breakdown. Compare against the baseline measured on the same split.

**Scope.** Use all 86 mirrored IPT templates as physical references. Return one winning template's triple. Weighted voting, learned material classifiers, feature-only prediction, solver sweeps, hybrids and experimental fits are outside A1. The agent may improve numerical search, registration, regularization, diagnostics and internal design within the controls below. Stick to a single-map decision. No cross-approach dependencies.

### 2. Physical model and defensible bounds

Let $p=(\theta,\epsilon,w_0/w_1)$ denote twist angle in degrees, dielectric screening and tunneling ratio. Let $X(E,V_g)$ denote observed differential conductance and $T_p(E,\nu)$ the clean reference. Use the starter's numerical convention of mV for bias and meV for electron energy. For $\eta=(b,a,c,\delta,\gamma)$ use

$$
V_g=b+a\nu+c\nu^2,\qquad E'=E-\delta-\gamma\nu,\qquad
D_\eta T_p(E,V_g)=T_p(E',\nu(V_g)).
$$

Begin with $\nu=(V_g-b)/a$. With curvature, use the root continuous at $c=0$, e.g. $2(V_g-b)/(a+\sqrt{a^2+4c(V_g-b)})$. Require positive discriminant, monotonicity and valid support. Render the candidate on the measured axes so every candidate explains the same pixels. Distinguish an approximate warp of a prepared template from a full forward render. Check bias shifts before cropping and normalization against direct rendering on training controls.

| Quantity and starter field | Nominal | Medium magnitude before jitter | Synthetic search envelope |
|---|---:|---:|---:|
| Neutrality offset $b$, `V_cnp` | 0 | 0.5 V | −1.30 to +1.30 V |
| Gate scale $a$, `dV_per_nu` | 9.5 | 3% relative | 8.759 to 10.241 V per filling |
| Curvature $c$, `c_nl` | 0 | 0.05 | ±0.130 V per filling² |
| Bias offset $\delta$, `dE0` | 0 | 0.5 | ±1.30 meV |
| Tip gating $\gamma$, `gamma_tip` | 0 | 0.5 | ±1.30 meV per filling |

The pinned generator multiplies active signed magnitudes by a difficulty factor of 0.5, 1 or 2 and jitter from 0.7 to 1.3. Thus the largest factor is 2.6 and $a=9.5(1\pm0.03\times2.6)$ at the extremes. Include nominal values throughout. These bounds describe possible simulator draws. They supply neither calibrated confidence intervals nor universal device priors. Never condition them on hidden difficulty or profile.

**Fixed support.** The simulator clips gate columns beyond the theory range. Use only $|V_g|\le30$ V for the A1 comparisons, before any map-derived normalization. For $|\nu|\le4$, the conservative common half-width is $4(8.759)-1.3-16(0.13)=31.656$ V. The chosen window leaves margin. At $|E|\le60$ meV the maximum shift is 6.5 meV, within the original bias span. Retain padding for interpolation. Verify support on theory. Never reward discarding difficult pixels, infer calibration from endpoints or column counts, or change the official reference window. A matched interior control separates cropping from correction. On training, also check the official matcher restricted to the interior to isolate any renderer change.

### 3. Decision rule and search

Match the starter preprocessing as closely as the comparison permits. Within the bias window clip negative conductance to zero, divide each gate column by its mean with the starter safeguard, smooth along energy with Gaussian width 1.5 meV and use global Pearson correlation of flattened maps. The official implementation uses nearest lookup on a 0.05 filling grid. Keep the same preprocessing, rendering and pixel mask in every matched pair. Record differences from the official baseline, especially discretization.

For each template calculate a **profile score** by optimizing only its allowed corrections, then choose one winner.

$$
S_p=\max_{\eta\in\Omega}
\left[\rho(PX,P D_\eta T_p)-\lambda
\sum_{j\in J}\left(\frac{\eta_j-\eta_{0j}}{s_j}\right)^2\right],
\qquad \hat p=\arg\max_p S_p .
$$

$P$ is the common preprocessing, $J$ contains free coordinates, and $s_j$ is the medium scale in the table, including 0.285 V per filling for $a$. Set inactive coordinates to nominal. Compare $\lambda=0$ with shrinkage toward nominal. This score is a similarity diagnostic. It has no likelihood or posterior interpretation. Resolve identical scores first by smaller standardized correction, then by a fixed lexicographic physical triple. Resolve duplicate triples deterministically from a fixed theory ordering.

- **Default search.** Include nominal and both bounds. Start with a deterministic 9 × 9 affine grid over offset and scale for all templates. Refine around competitive optima by halving steps twice. Use the identical one-dimensional grids for single-parameter ablations. Precompute theory columns and reusable column dot products. Recompute global centering and norms for each mapping. Validate accelerated scores against direct Pearson values.
- **Search audit.** The forward model selects nearest theory fillings near abrupt jumps. Expect plateaus and competing maxima. Avoid unrestricted warps. If pruning, first score every template with correction enabled. Compare the shortcut against full refinement on the fixed pilot block. Report changed winners, missed best scores and runtime. If the shortcut changes labels, widen or disable it before locking, or disclose the approximation and withhold a recommendation if unresolved.
- **Freedom within A1.** On training only, consider bounded derivative-free refinement, a robust registration objective or estimating one shared calibration from a map before matching. For the latter, check landmark reliability against known injected shifts. Forcing every reset to an integer could erase real differences. Changes must preserve a matched zero-correction comparator. Record choices, rationale, exact numerical settings and all attempted alternatives before tuning. Never train during inference.

### 4. Evidence plan

**Lock the plan before computing.** Use explicit generators. The shared training indices define the measurement streams. Set A1 method seed **31** for every configuration, use **3101** for controlled injections and **3102** for paired resampling. One deterministic evaluation per configuration per scheduled split. Same-index repeats only test reproducibility. Keep all views of a draw together. Never reroll a failed trial.

| Order | Population | Work and decision |
|---|---|---|
| 1 | Public IPT and `training(i)`, indices 0–11 inclusive | Check shapes, signs, identity, direct versus optimized scoring, order independence and timing. Benchmark build and per-map cost. These 12 maps are for engineering only. |
| 2 | Controlled theory augmentations below | Compare nominal, known and estimated corrections on identical pixels. Check whether correct calibration can rescue a wrong label. |
| 3 | `training(i)`, 12–59 | Develop on four complete blocks of 12. Fix preprocessing, search, compute limits and regularization. Compare every proposed configuration on the same draws. |
| 4 | `training(i)`, 60–107 | After locking designs, run a single diagnostic pass on four disjoint blocks. Measure gains and losses by profile, parameter errors, runtime and degeneracy. This remains training evidence. No subsequent redesign using this pass. |
| 5 | Canonical tuning, 60 maps | Run the locked schedule below. Select once from complete comparable aggregate records. No additional sweeps. |

On both 48-draw training blocks include the pinned `cascade_hunters.baseline.Baseline` on the original map and A1 nominal on the interior. Score the same cases as each corrected arm. Use only `from src.synthetic import training` and `sample, label = training(i)` for indexed training draws. The label supplies the physical triple, level and profile. Separate labels from the prediction path. The public training interface does **not** expose calibration truth. Never call private split generators, reverse random streams or reconstruct missing calibration values.

**Known-correction control.** For a separate theory-only diagnostic, choose 12 entries without replacement from the name-sorted public theory index using NumPy `default_rng(3101)`. Preserve that order. Use the pinned public `cascade_hunters.forward` utilities with mirrored theory, `Grid.like("wong2020-low")`, `nuisance_off()`, `max_nu_gap=0.151`, no added noise and float32 round-trip. Generate the following paired views per template. Values are in the units of Section 2.

- Identity and two affine views with $(b,a)=(1.0,8.93)$ and $(-1.0,10.07)$.
- One five-parameter view with $(b,a,c,\delta,\gamma)=(1.0,8.93,0.10,-1.0,1.0)$.

Only the diagnostic scorer may give the injected calibration to **every** candidate in the known-correction arm. The ordinary predictor never sees it. Under known correction, test the exact forward render with all injected terms fixed, then check the A1 approximation separately. Do not use these views to choose a material label for any other map. Report results separately for the 12 clean, 24 affine and 12 combined views. Record MAE for each fitted calibration coordinate in its own units, filling-axis RMSE across the common gate grid and wrong-label rescues or losses. The known-correction comparison is a diagnostic reference, not a guaranteed accuracy ceiling. If nominal already saturates, label the test uninformative about gains. If direct alignment fails on clean data, resolve signs, units, support and ties first. Stop if a material discrepancy remains unexplained.

**Training ablations.** Compare zero correction, offset only, scale only, affine, and regularized affine. For shrinkage choose one value from $\{10^{-4},10^{-3},10^{-2}\}$ using indices 12–59 only, maximizing weighted near hits, then total exact hits, then smaller penalty. Evaluate the zero-penalty affine arm separately. If time permits, compare adding curvature, constant energy offset and filling-dependent energy shift individually to affine before combining terms. Keep the remaining settings fixed. A correction-first comparison may replace the optional extension. Document any unrun contrasts.

**Tuning schedule.** At most **seven invocations including baseline**, inside the repository cap of ten. Count failures and interruptions conservatively. Commit all chosen specs and the selection rule before the first tuning run. One look per listed spec, in order, with no response-dependent changes. An omitted slot stays unused.

| Look | Spec | Purpose |
|---|---|---|
| 1 | `baseline/official` | Official unmodified comparator, existing seed 0. Run once. |
| 2 | `a1/nominal` | Same A1 renderer, interior mask and preprocessing, calibration fixed at nominal. |
| 3 | `a1/affine` | Primary two-parameter model, no penalty. |
| 4 | `a1/shrink` | Affine with the training-selected penalty. |
| 5 | `a1/offset` | Offset alone, scale nominal. |
| 6 | `a1/scale` | Scale alone, offset zero. |
| 7 | `a1/extension` | Optional single alternative selected and described on training before look 1. |

For look 7 require a strictly higher weighted near-hit rate than affine on training indices 12–59, a matched nominal comparator, and an affordable runtime. Among eligible alternatives use the largest weighted near rate, then fewer fitted coordinates, then lower measured runtime, then lexical config name. Freeze its exact params. If the objective or support requires another control, keep that alternative training-only. When measuring runtime for ties, use the same pilot maps and job settings for all extensions. No new variants after viewing tuning. If compute is tight, predeclare a shorter prefix of at least the first three looks. No official or tuning labels enter design.

### 5. Degeneracy and evaluation

**Distinguish alignment from recovery.** On training diagnostics keep the best raw and penalized scores per distinct physical triple. Report the gap between the top two, the best competitor outside the winner's near-hit neighborhood, boundary-hit fractions, and counts of initially correct labels lost and incorrect labels rescued. Break out angle, screening and tunneling confusions. Inspect whether improving correlation erases material discrimination, especially where gate scale mimics shifts in spectral features or tip gating mimics branch slopes. A small gap indicates ambiguity. Do not convert it directly into a probability or a physical error bar.

For a concrete degeneracy test, take the same 12 clean controlled references and all 86 competitors. Tabulate correlations before and after affine optimization on the common support. Compare the strongest wrong-triple match with the correct one, and separate physically distant confusions from allowed near hits. Inspect at least one strongest competing pair through its score versus scale after optimizing offset. Count ties and label switches. This is a directed similarity analysis on selected references, not evidence of fundamental non-identifiability. Distinct templates sharing a triple count as one physical answer.

**Metrics.** Use the pinned scorer unchanged. A near hit requires angle error at most 0.02°, screening error at most 1 and the same tunneling ratio. Never exploit numeric tolerance. For per-level near rates $r_l$ the primary score and paired contrast are

$$
W=(r_{\rm easy}+2r_{\rm medium}+3r_{\rm hard})/6,
\qquad \Delta=W_{\rm A1}-W_{\rm official}.
$$

Report $100\Delta$ in percentage points. Give counts and denominators, near and exact rates, mean absolute angle and screening errors, coverage if available, runtime and resource use for each complete comparison. Compare unrounded rates from the canonical records for tuning. Also report the change from `a1/nominal`. Keep per-profile and paired transition counts confined to authorized labeled diagnostics. Compare only complete records with identical dataset, protocol, lock digest, split, input digest, unchanged evaluator and equal resource limits. Verify all 60 tuning cases, 20 per difficulty. Printed rounded scores are insufficient for ties.

**Uncertainty.** On labeled training diagnostics, resample paired observations within each difficulty with replacement, keeping the two methods paired, and recompute $\Delta$ for 10,000 replicates with seed 3102. Report percentile 95% intervals as descriptive. For repeated controlled views summarize by source template. Use only aggregate tuning records. Missing tuning diagnostics must stay unavailable. Do not reconstruct cases for paired intervals or infer them from marginal rates. Request the same stratified paired analysis from the lead on the single frozen cohort. Discuss multiple looks and comparisons across the parallel approaches.

**Selection and interpretation.** These numerical targets are A1 design choices. Shared lead decisions govern the final freeze.

1. Require intact provenance, passing tests, deterministic outputs, feasible runtime and completed mandatory controls. On the 48 diagnostic draws, screen for harm on the pooled 24 nominal-calibration maps (noisy-tip and warm-broad). Allow at most one net additional near miss versus official and require positive net near-hit recovery on the 24 calibration-affected maps versus the matched nominal control. Report the small denominators. This screen is exploratory.
2. Among eligible corrected variants require positive tuning improvement over **both** comparators. Rank by largest $W$, then most exact hits across all levels, fewer free calibration coordinates, lower recorded prediction time, then lexical spec. Recommend at most one. Flag gains below 3 points as modest. Report any decline in exact recovery or increase in parameter errors even if $W$ improves. If none qualify, recommend no A1 freeze. If required evidence is missing, report incomplete.
3. **Lead only.** Run dev once per locked finalist as an external diagnostic without reranking. The lead preregisters the cohort, thresholds and multiple-comparison policy, then evaluates all locked methods and baseline together once on 240 fresh synthetic maps, 80 per level. Proposed support for a practical gain requires $\Delta\ge0.03$ with a paired 95% lower bound above zero, subject to the lead's decision rule. A smaller positive effect misses the practical target. An interval spanning zero is inconclusive. An upper bound below zero supports degradation. Report a gain confined to cropping or improved correlation without label recovery as failure of the calibration explanation.

The simulator reuses the same IPT library. Even a confirmed gain concerns new realizations of that simulator. Real devices may couple gate conversion to twist angle through moiré area and gate capacitance. Inhomogeneity, intrinsic asymmetry and solver bias can mimic instrument corrections. Make no claim about unseen materials, true experimental calibrations or independent validation of unknown experimental labels.

### 6. Execution contract

**Preflight.** Read the local agreement, README, protocol and approved goal. At the assigned worktree root check `pwd`, `git branch --show-current`, `git status -sb`, `git rev-parse HEAD` and base ancestry. Confirm the expected branch, approval, ownership and any changes since the reviewed base. Stop and notify the lead on conflict, unexpected edits, stale infrastructure, missing approval or failed isolation. Never repair shared infrastructure yourself.

- Write tracked material only in `approaches/a1/`, `configs/a1/`, `notes/a1/`, `results/curated/a1/` and `figures/curated/a1/`. Use only this worktree's ignored runs, scratch, artifacts and caches. No writes through symlinks. Use the shared theory mirror read-only.
- Stage explicit owned paths, inspect staged paths and diffs, and make small append-only local commits. Commit goal, plans, tests, method and configs before the corresponding work. Keep the tree clean throughout evaluations. No resets, clean commands, force-staging or shared Git configuration edits. Never undo other work. Preserve historical specs. Do not switch branches, rewrite history, stash, merge, manage worktrees, inspect siblings, spawn agents, change shared code, dependencies, data or pins, or perform remote writes or submission.
- Work offline. Source `env.sh` in each shell. Use `.venv/bin/python`. Run only the theory check and relevant unit tests. Full snapshot checks, `tests/smoke.py`, official dev, real data, independent holdout, freeze and blind work belong to the lead. Never read, hash or explore blind files.
- Fit any shared transform or calibration prior using public theory and labeled training data only. Under evaluation, apply the frozen rule independently to each map. Optimizing a map's nuisance coordinates is inference. Never adapt the predictor across cases, exploit ordering, identifiers, file paths, metadata, difficulty, missingness, generator fingerprints, seed inversion, published answers or cached predictions. Never inspect tuning examples to redesign the method. Quarantine suspect evidence, log scope and alert the lead immediately.

**Interface.** Commit `approaches/a1/method.py` with `build(config, seed, files)` returning `predict(sample)`. The builder receives the params dictionary, integer seed and audited filename-to-Path mapping. The worker stages only committed Python sources in the method directory. Use local imports and public `cascade_hunters` theory loaders. Build immutable caches once. No network, subprocesses, filesystem writes, sample logging or extra stdout in the worker. Keep training-only utilities outside the inference import path.

Each sample has read-only vectors `bias` (mV), `gate` (V) and arrays `didv` (nS), `current` (nA) with shape (bias, gate). Use `didv` and the axes for the primary method. Return exactly one plain dict of finite Python numbers with keys `theta`, `eps`, `w0w1`. Keep nuisance estimates and similarity diagnostics outside runner outputs. Default to no sigmas. Only if separately validated on training, return all three nonnegative `theta_sigma`, `eps_sigma`, `w0w1_sigma` consistently. The official joint two-sigma metric covers only angle and screening.

Commit `configs/a1/<variant>.json` with nonempty `plan` referencing the committed plan and stopping rule, integer `seed` 31, `params` containing all numerical choices, and `files` empty unless needed. Use only audited training products with flat filenames under `artifacts/a1/` and full SHA-256 digests in `files`. Supply regeneration commands, source revision, data ranges, seeds and hashes. Never rely on a notebook state or mutable cache.

**Command sequence.** Run the theory and shared checks at preflight. Run the A1 test command after committing its tests. Once ready, execute only the preregistered tuning prefix, one command per run. For subsequent looks replace `affine` with the exact suffix from Section 4. Never bypass the runner for tuning.

```bash
source env.sh
.venv/bin/python -m evaluation.check theory
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s approaches/a1/tests -v
```

```bash
.venv/bin/python -m evaluation.run tune baseline/official
.venv/bin/python -m evaluation.run tune a1/nominal
.venv/bin/python -m evaluation.run tune a1/affine
```

Test identity, sign and unit conventions, inversion at zero and both extremes, finite support, score parity, tie handling, output schema, read-only inputs, repeated calls and order invariance. Include a test showing that altering discarded gate columns leaves A1 unchanged. Never weaken a guard to make a test pass.

### 7. Budget and stopping rules

Retain the assigned CPU affinity. Use one CPU-only job at a time, at most two logical CPUs, single-thread numerical libraries, **6 GiB RAM**, **8 GiB additional storage**, **45 minutes total compute**. The worker's 1,800-second prediction timeout sits inside this allowance. Monitor elapsed time, peak memory, disk growth and look count. Suggested compute allocation follows.

| Work | Minutes |
|---|---:|
| Checks, tests and timed pilot | 5 |
| Injections, search design and training ablations | 12 |
| Locked diagnostics and degeneracy checks | 8 |
| Canonical tuning including baseline | 15 |
| Uncertainty, figures and verification | 5 |

Use the pilot to estimate build time plus 60 and 240 predictions. Require a credible 240-map projection below 1,800 seconds with headroom. Never launch a job likely to exceed the remaining allowance. Drop optional extensions first, then truncate the planned tuning prefix **before** look 1. Preserve the primary comparison and record every omission. Stop on resource limits, contamination, unresolved correctness failures, loss of isolation or completion of the locked schedule. Do not pursue a score by extending the search. Preserve partial work and distinguish computational failure from evidence against the hypothesis.

### 8. Required handoff

1. **Runnable method and tests.** Supply committed entry point, variants, training and figure scripts, tests, exact reproduction commands, software and artifact provenance. Name the source SHA of each evaluated variant.
2. **Ledger.** Preserve every `runs/<id>/` plan, record, prediction file and failure unchanged. Mark interrupted plans without a record incomplete. Complete interpretation and limitations in `notes/a1/<run-id>.md`. For each training, exploratory or other off-runner experiment generate an ID with `.venv/bin/python -c 'import uuid; print(uuid.uuid4().hex)'` and record the plan before computing. Include UTC start, owner, hypothesis, full revision, data and lock digests, command, config, seeds, split, indices, status, resource use, metrics, output locations and hashes, omissions, limitations, follow-up and prior trial links. Record amendments, reasons and timing relative to observed results. Obtain lead review for changes to scope, shared rules, budget or selection.
3. **Quantitative report.** In `notes/a1/REPORT.md`, open with the freeze recommendation, supporting effect size and biggest caveat. List every attempted run ID in order, including failed and negative trials. Provide the paired control results, complete metric tables by level, diagnostic profile counts, rescues and losses, calibration error and ambiguity analysis, cost projection, uncertainty, deviations and a reproducibility checklist. Explain what remains untested. Curate reviewed aggregate tables under `results/curated/a1/`.
4. **Three figures.** Under `figures/curated/a1/` show (i) weighted and per-level near-hit rates for both controls and all completed tuning variants, (ii) nominal, known and estimated recovery on paired injections with offset and scale errors, and (iii) how affine correction changes the strongest competing match, including a representative score profile. Separate tuning and labeled diagnostic panels. Use aggregate summaries, no raw maps or case identifiers. Give each figure a caption, source and license check, run IDs, counts, units, uncertainty definition and a versioned regeneration command. Use readable vector or high-resolution output.
5. **Review.** Keep every tracked artifact under 1 MiB. Exclude raw inputs, row-level data, predictions, private keys, environments, model binaries and notebook outputs. Inspect staged diffs and report the final local revision and working-tree status. If interrupted, list missing deliverables and the precise stopping condition. Leave integration and confirmation to the lead.

### 9. Scientific and technical references

- [Wong et al., Nature 582, 198–202 (2020)](https://doi.org/10.1038/s41586-020-2339-0). Filling-dependent electronic transitions motivate alignment. Their locations are a physical hypothesis to test.
- [Rai et al., Physical Review X 14, 031045 (2024)](https://doi.org/10.1103/PhysRevX.14.031045). Correlation physics and the heavy-fermion model behind the theoretical spectra.
- [Tilak et al., Nature Communications (2021)](https://doi.org/10.1038/s41467-021-24480-3). Device geometry, density conversion and local inhomogeneity limit transfer to real measurements.
- [Chakraborty and Panaretos, Bernoulli 27, 1103–1130 (2021)](https://doi.org/10.3150/20-BEJ1267). Registration can confound coordinate deformation with intrinsic signal variation.
- [Raue et al., Bioinformatics 25, 1923–1929 (2009)](https://doi.org/10.1093/bioinformatics/btp358). Motivation for examining profile shapes and compensating parameters. Likelihood confidence thresholds do not transfer to Pearson scores.
- Pinned challenge sources for [matching](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/src/cascade_hunters/baseline.py), [distortion magnitudes](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/src/cascade_hunters/_pseudo_set.py), [measurement physics](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/src/cascade_hunters/_pseudoexp.py) and [scoring](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/src/cascade_hunters/score.py). Execute against the pinned local environment.
