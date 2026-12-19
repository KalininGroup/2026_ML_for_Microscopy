# Research assignment · A3 · Physics-based feature matching

**Cascade Hunters · Challenge 2.3 · Task 2**  
**Can a small set of measurable cascade features recover twist angle, dielectric screening and tunnelling ratio more reliably than the official pixel matcher when the instrument distorts the axes?**

A physicist can sometimes recognize the same cascade on two differently calibrated maps by following how spectral peaks approach the Fermi level, stay near it, and move away again. Test which parts of that intuition survive measurement. A successful investigation can show where this information is lost, even if the official baseline wins.

## 1. Assignment and authority

| Item | Agreement |
|---|---|
| Owner | A3 Codex researcher, slug `a3`, branch `agent/a3`, worktree `../cascade-agents/a3`. Nilesh Garg is the research lead. |
| Source reviewed | [cascade-inference](https://github.com/nileshgarg-tech/cascade-inference/tree/01f29085bd6303f2576d3a0df5baf0d7483baf83). Both `main` and `agent/a3` were at `01f29085bd6303f2576d3a0df5baf0d7483baf83` on 17 December 2026. Record the actual starting SHA and any intervening lead changes. |
| Assignment record | Issued 17 December 2026 for lead dispatch. Record the lead's actual approval, date, goal digest, any earlier exposures and subsequent amendments in `notes/a3/`. This document grants no release or submission authority. |
| Deadline | One bounded session. Stop at 45 cumulative compute minutes or any earlier lead deadline or resource limit. |
| Dependencies | Provisioned offline `.venv`, pinned `uv.lock`, existing NumPy/SciPy stack, public theory mirror, `cascade-v1`, [starter 8939a6f](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d), [dataset 1f0c22f](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc). Use the locked packages only. |

Read `AGENTS.md`, `README.md`, `GOAL_TEMPLATE.md`, `docs/protocol.md` and this approved `./GOAL.md` first. The working agreement and protocol govern. Verify `pwd`, `git branch --show-current`, `git status -sb` and `git rev-parse HEAD`. Use the assigned worktree only. Stop before research without an approved assignment or on a material conflict.

**Two locations, one assignment.** The lead owns the root file. Leave it untouched. Commit an identical copy at `notes/a3/GOAL.md` as required by the template, or verify the existing copy. Resolve conflicting copies with the lead. The runner requires a clean checkout. If the root file itself is untracked or modified, report that exact condition for the lead to resolve before evaluation. Never stage a root file or work around the cleanliness check.

Own only `approaches/a3/`, `configs/a3/`, `notes/a3/`, `results/curated/a3/` and `figures/curated/a3/`. Use this worktree's ignored `runs/`, `scratch/`, `artifacts/a3/` and caches. Inspect explicit staged paths and diffs. Make small, append-only, local commits before running experiments. Preserve prior variants and use new names for changes. No shared edits, writes through symlinks, inspection of siblings, branch or history operations, forced staging, remote writes, uploads, publication, submission or further agents. Escalate shared changes and ownership conflicts to the lead.

## 2. What A3 must establish

Let $p=(\theta,\epsilon,r)$ with $r=w_0/w_1$. The 86 IPT references span $\theta=1.00^\circ$–$1.10^\circ$, $\epsilon=4$–$10$ and $r\in\{0.7,0.8,0.9\}$ on an incomplete grid. For a single observed conductance map $Y$, extract physical observables $f=\Phi(Y)$ **once, before comparing candidates**. Give every component a physical interpretation, units, support and reliability rule. Use the same extraction procedure on comparable reference maps.

**Scope boundary.** All candidate rankings and fallbacks must use extracted physical quantities. Fixed filtering, local peak fitting, within-map ratios and deterministic landmark coordinates are allowed. Exclude per-template calibration searches, global image registration, full-map residuals or correlation, pixel shortlists, baseline fallbacks, dense encodings that reproduce the image, learned image representations and other agents' outputs. The official baseline is a comparator only. Keep hybrids for a separate lead decision.

| Claim to test | Evidence that would weaken or reject it |
|---|---|
| H1. Different observables respond to different material parameters after holding the other two fixed. | Changes within a parameter slice are smaller than extraction noise, disappear on the balanced grid, or give nearly parallel sensitivity vectors. |
| H2. Same-column energy gaps and relative gate features retain more information under miscalibration than their absolute counterparts. | Distortion falls only because the physical signal collapses, extraction fails more often, or matched discrimination deteriorates under miscalibrated and mixed training draws. |
| H3. A combined feature matcher improves the official weighted near-hit rate over `baseline/official`. | A nonpositive paired score difference fails the improvement objective on that split. An uncertain positive estimate remains inconclusive. Only a fresh lead-run comparison can confirm generalization. |

Published baseline aggregates and prior discussion of calibration failures informed the motivation. No A3 gain or parameter sensitivity is assumed. Do not use prior dev observations, other approaches' findings or the published blind aggregate to choose settings.

## 3. Physical model and measurements

In the topological heavy-fermion model, localized $f$ and dispersive $c$ states exchange spectral weight as filling changes. Screening rescales interaction terms as $1/\epsilon$ at fixed geometry in the starter. Both $\theta$ and $r$ affect hybridization and dispersion. The bare scales $2|M|$ and $2|\gamma|$ motivate measuring bandwidth and splittings. Interacting local peaks cannot be assigned either scale or the Hubbard interaction directly. Test all three parameters for every feature family.

The pinned simulator mixes $A_f+\alpha A_c$, averages over filling, broadens energy, shifts the axes, applies transmission and setpoint effects, and adds noise. For a landmark at true filling $\nu$ and branch energy $E_b$,

$$
g(\nu)=g_0+s\nu+c\nu^2,\qquad
e_b(\nu)=E_b(\nu)+\delta+\gamma_{\rm tip}\nu .
$$

Here $g$ is gate voltage in V, $e$ is bias expressed in meV under the usual tunnelling conversion, and $\gamma_{\rm tip}$ is an instrumental slope. These equations justify cancellations. They do not authorize fitting the full map. Broadening, changing tip weights, sampling and detection errors can spoil even exact coordinate identities.

### Extract the following observables

1. **Reset geometry.** Detect transitions using a sustained change in tracked peak position and/or local redistribution of normalized weight. Retain confidence and reject isolated glitches. Order reliable reset coordinates $R_k$ on each side. Measure $D_k=R_{k+1}-R_k$ in V, $d_k=D_k/\mathrm{median}(D)$ and changes in adjacent spacings. Keep event order. A uniform sequence gives little discrimination. Translation cancels in $D_k$ and a positive affine stretch cancels in $d_k$. Quadratic warping remains. Never force integer resets or silently join cycles across a missed event.
2. **Pinning.** Within complete reset intervals, measure the contiguous gate width $W_k$ where a supported low-energy ridge lies within $\delta_E$ of the prescribed Fermi reference. A slope or prominence condition can suppress accidental crossings. Compare $W_k$ with $P_k=W_k/D_k$. The ratio cancels affine gate scale conditional on correct endpoints. Start with nominal zero bias and test sensitivity to offset and tip slope. A fixed, candidate-independent local reference is permissible if specified in advance. Require evidence of a resolved ridge before claiming pinning.
3. **Branches.** Measure signed energies, excursions and same-column gaps $S=e_{\rm upper}-e_{\rm lower}$ in meV for resolved, consistently tracked branches. The common $\delta+\gamma_{\rm tip}\nu$ cancels exactly at a shared filling. Compare trajectories at a few fixed fractions $x=(g-R_k)/D_k$ of a cycle. A chord-subtracted trajectory cancels trends linear in $x$ and can discard physical slopes too. Exclude jumps from the endpoint estimates. Separate genuine two-peak gaps from single-peak widths.
4. **Spectral weight and asymmetry.** With $I_\pm$ the integrals in equal positive and negative bias windows at the same gate, measure $A_E=(I_+-I_-)/(I_++I_-)$ above a fixed signal floor. Also test the fraction $L$ of spectral weight in a narrow central window relative to a wider window. These ratios remove common multiplicative gain. They remain sensitive to background, bias shifts and broadening. Track changes across resets. Distinguish fixed-filling asymmetry from comparing opposite fillings.
5. **Mirror diagnostic.** Negative filling is generated using $A(E,-\nu)=A(-E,\nu)$. Thus opposite-side mismatch is primarily a distortion or model diagnostic. For correctly paired resets, $(R_i^+-R_i^-)/(R_j^+-R_j^-)=\nu_i/\nu_j$ cancels $g_0,s,c$ exactly. Test pairing errors and a one-sided control on training data if feasible. Keep this symmetry-dependent result separate from the primary inference and from real-device claims.

### Extraction strategy

Use physical bias and gate axes, fixed column normalization and modest smoothing in physical units. Start with a common interior such as $|e|\le60$ meV and $|g|\le28$ V. Verify on theory and training that the chosen support is shared and retains enough complete cycles. Never exploit endpoints. The nominal gate scale is 9.5 V per filling, gate spacing is about 1 V, and the theory step is about 0.1 filling. One gate bin can materially change a width. Quantify discretization and report unresolved intervals.

Start with prominence-based peaks and continuity-constrained tracking that permits genuine jumps. Dynamic programming, local peak fits or soft windows are alternatives. Use physically ordered landmarks, fixed local summaries and a small number of within-cycle samples. Test branch swaps, peak mergers, isolated spikes, weak ridges, boundary truncation and zero denominators. Record resolution, units, smoothing, thresholds, rejection criteria and any deviations. Choose these on theory and training only.

## 4. Match features and measure what survives

Form reference vectors $\mu_p$ from all 86 IPT maps rendered on a common nominal measurement grid with identical preprocessing. Start with clean renders. Training-derived bias adjustments in feature space or robust feature scales are permissible. Keep the physical meaning of each coordinate explicit. Never use hidden theory-only quantities such as self-energy as query features.

A starting point is the nearest reference under a robust distance,

$$
\hat p=\arg\min_{p\in\mathcal G}D_p,\qquad
D_p=\frac{\sum_{j\in J}w_j\,\rho((f_j-\mu_{pj})/s_j)}
{\sum_{j\in J}w_j}.
$$

Use a fixed robust loss such as Huber, positive scale floors tied to resolution and equal total weight per family initially. Estimate $s_j$ from training deviations around the correct reference. Shrinkage covariance, alternative robust distances or noise-based family weights are allowed. Avoid double-counting correlated summaries. Set a deterministic tie rule, for example ascending $(\theta,\epsilon,r)$.

Use a common set of reliable coordinates $J$ across candidates for each query. Never reward a template for offering fewer comparable measurements. If a family fails, back off to a frozen physical summary defined for every template, such as broad-window spectral weight fractions and energy quantile spans. Define the final degenerate-input rule before tuning, return one finite prediction per map and report fallback frequency on training. Availability masks may protect numerical comparisons. Never use the pattern of missing measurements as a predictor. Apply the same fallback policy across ablations and disclose how often it obscures the intended contrast. For an isolated-family ablation use a within-family fallback or a predeclared constant if the family is wholly unresolved.

### Sensitivity and degeneracy audit

Complete this audit even if the predictive score is poor. Use clean theory plus labeled training draws only.

- **Matched changes.** For each feature and each of $\theta,\epsilon,r$, compare adjacent available grid points holding the other two parameters fixed. Divide by the actual step. Report pair counts, direction, spread, magnitude and unsupported regions. Repeat on common support, ideally $\theta=1.00$–$1.08^\circ$ in $0.02^\circ$ steps, $\epsilon\in\{4,6,8,10\}$ and all three $r$ values after verifying the index. The $r=0.8$ grid is denser and the $1.10^\circ,\ r=0.7$ slice is absent. Keep all 86 candidates in scored runs.
- **Retained signal.** On diagnostic draws compare $f_j(Y_i)$ with $\mu_{p_i j}$ for the generating point. For matched pairs $(p,q)$ along axis $a$, report a robust ratio such as

$$
B_{ja}=
\frac{\mathrm{median}_{(p,q)_a}\left(|\mu_{pj}-\mu_{qj}|/h_{pq,a}\right)}
{\max(\mathrm{median}_i|f_j(Y_i)-\mu_{p_i j}|,\,s_{j,\min})}.
$$

Express $h$ in units of $0.02^\circ$, $1$ and $0.1$ respectively. Give raw shifts, distortion errors, availability and denominators too. Break down by level and profile where supported. Compare true-versus-neighbor ordering under distortion on the same draws, counting unresolved decisions separately and showing unconditional performance. Interpret the ratio as a descriptive signal-to-distortion measure. Report ambiguity separately.

- **Joint ambiguity.** Form a local finite-difference Jacobian $J_p$ in those step units where matched contrasts exist. Inspect singular values and weak directions of $\Sigma^{-1/2}J_p$ using pooled, regularized training residual covariance or diagonal scales. Flag unavailable directions and boundary estimates. Check nearest confusable pairs, especially those outside official near tolerance and those with different $r$. Show whether adding families separates them. Discrete $r$ contrasts and sparse differences do not establish continuous uniqueness. Distinguish extraction failure, feature compression and model degeneracy.

**How to judge H1 and H2.** For each axis, pair the true reference with its available immediate neighbors sharing the other two coordinates. Give each draw equal total weight within an axis. Compare distances on the same draw, credit ties or unresolved comparisons with half a win and report their frequency. Use the fraction ordering the truth closer than its neighbor as a discrimination measure, with 0.5 as the no-information reference. Report the paired robust-minus-absolute difference on miscalibrated and mixed draws alongside changes in availability and raw errors. Resample whole draws within levels, keeping their neighbors together. Insufficient support or frequent ties warrant an inconclusive label. Training diagnostics describe these draws only.

## 5. Evidence plan and experiment order

**Training only.** Access labeled draws through `from src.synthetic import training` and `training(i)`. Use half-open indices `[0,1032)` for fitting and extraction development and `[1032,1548)` for a separate training diagnostic. Keep derivatives of a draw together. Record both sets as training evidence. Use the diagnostic partition after fixing the extractor. If diagnostics influence a change, disclose that exposure. Use the first 24 fitting draws for timing. If necessary, decide on timing alone before outcome review to use fixed prefixes `[0,516)` and `[1032,1296)` instead. Each range contains complete 12-draw blocks. Report actual sample counts and sparse strata. No seed hunting.

The simulator balances noisy-tip, warm-broad, miscalibrated and mixed profiles across three levels. Ground truth, profile and difficulty are available only for training analyses. New draws test fresh distortions of known templates. They cannot establish performance on unseen materials, solvers or devices. Optional after model lock, use public CT-QMC `cascade_plot_2` as a separate qualitative theory check if time permits. Verify observable, parameters, temperature, phase and resolution before attributing differences to the solver. IPT can yield earlier resets and narrower pinned windows. Keep QMC outside fitting and selection and report unmatched conditions or a skipped check.

**Plan before computing.** Use method seed `31` for one deterministic run per A3 variant, the unchanged baseline seed `0`, and seed `3103` for resampling. Keep a training-only ledger for exploratory work. Commit exact definitions, thresholds, dependencies, ordering, artifact hashes, eligibility and stopping rules before the first tuning look. The researcher may refine algorithms, weights and ablations within the stated hypotheses before that lock. The proposed estimators are starting points. Prefer a simpler observable when it is easier to measure reliably. Document the rationale and retain the controls. A change to scope, look cap or selection after exposure requires lead review and explicit disclosure.

| Order | Runner target | Question | Role |
|---|---|---|---|
| 1 | `baseline/official` | Unchanged nominal-calibration Pearson matcher | Comparator, once |
| 2 | `a3/core` | Relative reset geometry, pinned fractions, branch gaps and central weight transfer | Primary candidate |
| 3 | `a3/absolute` | Replace normalized gate quantities and gaps with raw widths, spacings and signed energies | Calibration robustness control |
| 4 | `a3/energy` | Branch features alone | Family control |
| 5 | `a3/geometry` | Reset and pinning features alone | Family control |
| 6 | `a3/no_pin` | Remove pinning from core | Incremental information |
| 7 | `a3/asym` | Add signed fixed-filling spectral asymmetry to core | Incremental information |
| 8 | `a3/alternative` | One optional, predeclared feature-only improvement, for example a regularized distance using the same features | Secondary candidate |

**Cap of eight tuning looks, including baseline and ablations.** Count every launch against this stricter assignment budget. Do not reroll failures or spend unused slots on new settings. No extra repetitions on tuning. Test deterministic replay and order independence on training samples. Hold preprocessing, support, distance and fallback fixed except for the named intervention. Skip redundant or unaffordable variants with a recorded reason. Preserve every failure and partial run.

### Evaluation and decision

Select only from complete, auditable `core` and any preregistered `alternative`. Report core versus baseline regardless of selection. Controls cannot become finalists retrospectively. Require valid predictions for every case, passing tests, deterministic replay on training and a conservative 240-map time projection within the worker limit. Recommend the higher eligible tuning score for lead review, breaking ties in favor of core. If neither beats the same-runner baseline, recommend retaining the baseline and preserve A3 as a negative or diagnostic result. If evidence is incomplete, say so. The lead owns final selection and any freeze.

For level $\ell$, $H_\ell$ is the fraction with $|\Delta\theta|\le0.02^\circ$, $|\Delta\epsilon|\le1$ and equal $r$. Use the unmodified scorer and never optimize floating-point slack.

$$
S=(H_{\rm easy}+2H_{\rm medium}+3H_{\rm hard})/6,\qquad
\Delta S=S_{\rm A3}-S_{\rm official}.
$$

Report $S$, $\Delta S$, per-level counts, exact and near hits, mean absolute errors in $\theta$ and $\epsilon$, missing counts, prediction and total runtime, and coverage when available. Official joint $2\sigma$ coverage concerns $\theta$ and $\epsilon$ only. On labeled training diagnostics also report $r$ confusion, family reliability, fallback rates, and errors by distortion. Do not fabricate metrics absent from the runner.

Tuning is adaptive, with 60 cases, 20 per level. Use only the runner's aggregates and compare completed records with identical dataset revision, split, protocol, lock and `inputs_sha256` plus unchanged evaluator code. Different method commits are expected. Compare a frozen cohort only within its single joint run. No reconstruction of tuning labels or per-case error analysis. Disclose every look. Aggregate scores alone cannot support a paired interval. On authorized paired labeled data, resample cases within each level using the same indices for both methods, recompute $\Delta S$ for 10,000 replicates and report the percentile 95% interval and seed. For tuning, defer unavailable paired inference to the lead.

**Proposed confirmation criterion for the lead.** Predeclare the chosen contrast, practical threshold, ties, failures and multiple-comparison handling in the lead freeze. A useful target is $\Delta S\ge0.02$ with a paired 95% lower bound above zero on the same fresh cohort. Separate the estimated effect from the uncertainty and distinguish core from a selected alternative. A smaller or imprecise gain is inconclusive against that target. This recommendation cannot substitute for the lead's frozen rule. Generalization to experiments is a separate claim.

## 6. Execution contract and safeguards

During the authorized agent run, use the following checks and commands in their respective phases. From the assigned root, source `env.sh` in each shell. Use the local interpreter and the existing isolated runner. In the last command substitute each planned A3 variant in order.

```bash
source env.sh
.venv/bin/python -m evaluation.check theory
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s approaches/a3 -p 'test*.py' -v
.venv/bin/python -m evaluation.run tune baseline/official
.venv/bin/python -m evaluation.run tune a3/core
```

- **Worker.** Commit `approaches/a3/method.py` exporting `build(config, seed, files)`, returning `predict(sample)`. Beyond the environment, the worker can read committed A3 Python sources, public theory through `cascade_hunters` and declared artifacts. Use local imports such as `from helpers import ...`. Build once. Predict independently on read-only arrays `bias`, `gate`, `didv` and `current`, with maps shaped (bias, gate). Keep stdout for the protocol. No per-sample logs, writes, network or subprocesses in the worker.
- **Output.** Return one plain dictionary of finite JSON numbers `theta` (degrees), `eps` and `w0w1`. Grid predictions are a natural default. Off-grid predictions are allowed by protocol. If justified, supply all three finite nonnegative `theta_sigma`, `eps_sigma` and `w0w1_sigma` on every row. A distance margin alone is insufficient to claim calibrated uncertainty.
- **Configuration.** Commit `configs/a3/<variant>.json` with `plan`, integer `seed`, `params` and optional `files` mapping flat filenames under `artifacts/a3/` to full SHA-256 digests. Record commands, ranges, seeds, training code SHA, hashes and safe artifact formats. No uncommitted prediction dependencies. Run from a clean tree and leave it clean throughout evaluation.
- **Leakage.** One map at a time with frozen settings. Never fit transforms on evaluation cases, pool across maps, adapt prediction, reuse cached predictions, regenerate tuning labels or infer via identifiers, order, file layout, metadata, random state, published values, rounding, array fingerprints, dimensions, missingness, grid endpoints, convergence gaps or simulator artifacts. Physical axes are allowed. Test common interior support and matched parameter slices to expose shortcuts.
- **Lead only.** No full snapshot or smoke checks, dev, frozen holdout, real measurements or blind access, including listing, reading or hashing blind files. No submissions. The lead may run dev once per locked finalist as a diagnostic, then freeze and evaluate all locked methods and baseline jointly on 240 fresh synthetic cases, 80 per level. No dev reranking. Any holdout that influences further design is spent and requires a new freeze and independent cohort. Report suspected leakage immediately, quarantine affected results and pause.
- **Resources.** One CPU-only job at a time, at most two logical CPUs (assigned mask `4,14` on the provisioned host), single-thread numerical libraries, 6 GiB RAM and 8 GiB additional storage. The 30-minute per-prediction-job timeout falls inside the total 45-minute compute budget. Monitor cumulative wall time, peak memory and disk. Estimate the cost of 240 predictions including build and startup from training timing. No solver sweeps or network downloads.
- **Stopping.** Target 5 compute minutes for checks and timing, 15 for features and training diagnostics, 18 for tuning, 7 for verification and handoff. These are planning allocations. Prioritize the sensitivity audit, baseline, core and absolute control. Stop before the next job would exceed any cap. If extraction is systematically unresolved, report what failed and retain simpler within-scope results. Never switch to full-map matching to rescue the score. Stop at the planned endpoint even after a negative result.

## 7. Required handoff

1. **Runnable method and tests.** Supply the entry point, named configs, training and figure regeneration commands, lock and artifact provenance, and test results. Test affine gate changes, common energy shifts, a quadratic mirror-pair example, finite resolution, missing branches, deterministic ties, fallback safety, finite output, repeatability and order independence. Use analytic toy landmarks and permitted training data.
2. **Complete ledger.** Preserve every immutable `runs/<id>/` plan, record and prediction file locally. An interrupted plan without a record is incomplete. Finish interpretations in `notes/a3/<run-id>.md`. For training, exploration and failed jobs outside the runner, generate a UUID with `.venv/bin/python -c 'import uuid; print(uuid.uuid4().hex)'` and write the plan first. Record ID, UTC start, owner, hypothesis, comparator, full Git SHA, data revision, lock digest, command, config, seeds, split, ranges, status, resource use, metrics by level where available, outputs and digests, exclusions, interpretation, uncertainty, limitations, preceding trials, deviations with timing and follow-up. Include all negative results and failed replications.
3. **Quantitative report.** In `notes/a3/` provide a compact feature dictionary, a feature-by-parameter evidence table, a failure and degeneracy analysis, all trial IDs and tuning looks, exact reproduction steps, runtime projection, remaining limits and a recommendation. Name the locked spec and SHA or state why none qualifies. Identify which features survive distortion, which still confuse parameters, and whether any gain comes at a cost in exact recovery or extraction coverage. Keep reviewed aggregate results in `results/curated/a3/`.
4. **Figures.** Under `figures/curated/a3/` provide a sensitivity heatmap with availability, a matched comparison of raw and robust features across distortion profiles, and a by-level score comparison of all completed variants against the official baseline. An aggregate branch trajectory with pinning and reset markers is useful if affordable. Use training aggregates for feature diagnostics and runner aggregates for tuning. Include a versioned regeneration script, units, labels, captions, run IDs, counts, uncertainty definitions and rights checks. Use vector or high-resolution graphics. Mark missing evidence explicitly.
5. **Review and stop.** Review staged diffs and paths, report local commits and outstanding blockers, and return control to the lead. Each tracked artifact must be under 1 MiB. Never commit raw inputs, individual predictions, private keys, credentials, environments, model binaries, notebook outputs or other large files. Preserve partial work when limits prevent completion.

## 8. Scientific and technical references

- [Wong et al., Nature (2020)](https://doi.org/10.1038/s41586-020-2339-0) observed spectral rearrangements near integer fillings in STM. This motivates reset and branch measurements.
- [Datta et al., Nature Communications (2023)](https://doi.org/10.1038/s41467-023-40754-4) studied spectral weight redistribution and cascades without requiring symmetry breaking.
- [Rai, Crippa et al., Physical Review X (2024)](https://doi.org/10.1103/PhysRevX.14.031045) related cascades to redistribution between localized and itinerant states in the THF model.
- [Călugăru et al. (2023), Sec. II and Tables S38–S41](https://arxiv.org/abs/2303.03429) connect geometry and tunnelling to THF scales. [Călugăru et al. (2025)](https://arxiv.org/abs/2509.18256) describe the IPT treatment of interacting spectra.
- [Xiao et al., Nature (2026)](https://doi.org/10.1038/s41586-026-10378-x) provide precedent for tracing maxima and fitting peaks in momentum-resolved measurements. Transfer to local STM must be tested.
- [Official challenge](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d) and [pinned source modules](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/src/cascade_hunters) define the mirror construction, parameter scaling, instrument model, baseline and score. Follow the [dataset terms](https://huggingface.co/datasets/omniscale-ai/cascade-hunters) and local protocol. These citations require no network access during research.
