# Multivalent phage–LPS binding kinetics from single-particle tracks: model-based inference and validation

**Scope.** The dataset is synthetic or semi-synthetic. Every result below is a *model-recovery / validation result within this dataset*, not a biological discovery about 9NA or P22 phages.

Detailed reports for each stage are in `reports/stage1_eda.md` … `stage9_neural.md`. Figures are in `figures/final/` (F01–F10 main, S01–S10 supplementary). The submission is in `submission/` (previous submission backed up in `submission_old_v6/`).

## 1. Problem

From 2-D trajectories of tracked phage particles (156 movies; 75 data, 75 test, 6 examples), infer:
- the hidden number of bonds k(t) ∈ {1..N} at every position;
- the movie-level rates kon (per free site at c = 1), koff, kdig (per bond) and the one-bond mobility D_anchor.

N is known (6 or 18) for data movies and unknown for test movies. LPS is consumed by digestion, so the effective binding rate decays as c(t).

## 2. Model (one generative model, used for inference, simulation and checking)

**Bond kinetics.** A continuous-time Markov chain per particle:
- k → k+1 at rate kon·(N−k)·c(t);
- k → k−1 at rate (koff + kdig)·k;
- k = 0 means detachment (track ends).

**Mobility.** D_k = A·s_i/(k + δ):
- additive friction of the anchors (Stage 2);
- δ ≈ 0.24;
- s_i is a per-particle multiplier (±20%), integrated over a 5-point grid with NPMLE weights;
- D_anchor = A·E[s].

**Observation.** Pair-Gaussian displacement emissions with v_ij = s·(D_i + D_j)·Δt + 2σ².

**Inference.** CT-HMM with P = exp(QΔt) for the actual frame gap, organised as follows:
- **Survival and censoring:** a sub-stochastic 1 → 0 leak, so survival is informative; right-censoring within 3 frames of the movie end.
- **First-observation prior:** a strong, non-deterministic k = 1 prior, evolved over the sub-frame landing time.
- **Time-varying binding:** a free u_b = kon·c(t_b) in each of 12 time bins.
- **Fitting:** exact EM with Van Loan end-point statistics, SQUAREM acceleration, and forward–backward / Viterbi decoding.

**Depletion.** Mass balance c(t) = 1 − κ·I(t), with I = ∫B_total and κ = kdig/LPS0:
- fitted jointly to arrivals and rebinding;
- pooled per condition;
- quasi-Poisson model choice between kdig = 0 and kdig > 0.

## 3. Discoveries (within the dataset)

1. **The labels are snapshots of a continuous-time chain.** 974 multi-bond jumps between frames were observed against 953 expected, so discrete-time models with one-step transitions are misspecified (Stage 1).
2. **The mobility law is D_k = A/(k + δ), not A/k** (Stage 2, F02):
   - α = 1 is rejected (power-law α = 0.90, bootstrap CI excludes 1);
   - pooled A/(k + δ): χ² = 12.5 on 14 dof, vs 294 for A/k;
   - null simulations are unbiased.

   Consequence: D_anchor = A ≈ 1.2·D₁. Reporting D₁ as D_anchor (as the old pipeline did) is biased by about 20%.
3. **Per-particle mobility heterogeneity (±20–25%) is essential.** Ignoring it biases kinetic rates 12–29% low, creates a spurious c(t) decline, and makes posteriors over-confident (ECE 0.145 → 0.016 once modelled) (Stages 3–4).
4. **Hazard laws are linear in (N−k) and k** once heterogeneity-induced selection is accounted for: truth-label exponents β = 0.87–0.94 and γ = 0.94–0.98, matched by null simulations with ±20% heterogeneity (β 0.97, γ 0.96). Testing the laws *without labels* is unreliable: it produced a false "cooperativity" (β = 1.6) on one movie (Stage 5, F06).
5. **Depletion is global and mass-balanced.**
   - Arrivals and rebinding, two independent observables, agree on c(t) wherever depletion is measurable (Stage 6, F07).
   - Across 81 movies, observed depletion follows the bound-LPS exposure predicted by mass balance (r = 0.84; F08).
   - 10/15 conditions show significant digestion. The kdig = 0 condition containing FZKVZK is correctly identified (Stage 7).
6. **koff and kdig are separable only through depletion, and only at the condition level.** Within one movie kdig is identifiable only with ≥ about 300 labelled tracks and ≥ 5–10% depletion (Stage 8, F09).
7. **Neural emission models do not beat the physical model.** The physical CT-HMM attains the Bayes accuracy ceiling on simulations (0.543 vs oracle 0.544). On held-out real movies:
   - best neural model (BiLSTM, absolute units): 0.508; nested hyper-parameter tuning: 0.487;
   - physical CT-HMM: 0.556;
   - nested selection always gives the neural evidence zero weight in a product of experts.

   Simulation-only training transfers as well as fine-tuning on real labels, which validates the simulator (Stage 9, F10).

## 4. Validation results

**Bond states.** Leave-one-movie-out on the 3 labelled movies (Stage 4, F04–F05):

| method | exact accuracy | MAE | within ±1 | ECE |
|---|---|---|---|---|
| threshold | 0.170 | 1.71 | 0.48 | – |
| rolling MSD + median | 0.465 | 0.63 | 0.92 | – |
| standard HMM | 0.466 | 0.63 | 0.91 | 0.162 |
| old pipeline v6 | 0.418 | 0.72 | 0.87 | – |
| CT-HMM, homogeneous | 0.492 | 0.58 | 0.94 | 0.145 |
| **CT-HMM, heterogeneous (submitted)** | **0.558** | **0.48** | **0.97** | **0.016** |
| best neural (BiLSTM, absolute units) | 0.508 | – | – | – |

- Accuracy is flat over movie time and degrades with k (0.71 at k = 1, 0.30 at k = 6) and with track length.
- Bond-event detection (±3 frames) has a low ceiling for every method (F1 ≈ 0.27): brief flickers are unresolvable at dt = 1 s.

**Kinetic parameters.** Three truth movies, mean |log10 error| (official metric, `public/score.py`):

| kon | koff | kdig | D_anchor |
|---|---|---|---|
| 0.019 | 0.142 | 0.059 | 0.011 |

kdig and koff are partly in-sample because LPS0 is calibrated on two of these movies. With leave-one-out calibration the kdig errors are 0.05 and 0.24, and the koff errors 0.23 and 0.30.

**Simulated recovery.** 14 movies with independently drawn parameters (Stage 8):

| parameter | mean |log10 error| |
|---|---|
| D_anchor | 0.007 |
| kon | 0.019 |
| kloss | 0.013 |
| kdig (single movie, true LPS0) | 0.34 |
| koff (single movie, true LPS0) | 0.37 |

**N selection for test movies.** The rule (dt ≠ 1 → N = 6; motion fingerprint q10 ≥ 0.235 → N = 6; otherwise likelihood comparison of N = 6 vs N = 18) was correct on 72/75 data movies. All 3 errors were near ties, so near ties were re-fitted on 80k rows: 10/10 correct on the data near ties. One test movie (EXPC4L) changed from N = 18 to N = 6 and was refitted.

**Posterior predictive checks** (6 example movies, like-for-like decoding): step sizes, occupancy, dwell times, Δk per frame, terminal states, censoring and arrivals are reproduced within a few per cent. The one misfit is that simulated tracks are 10–30% longer in 4/6 movies.

**Self-score of the submitted bonds** on the labelled examples (official scorer): share exact 0.551, MAE 0.484. The fits are label-free, but δ was estimated on these movies.

## 5. Assumptions

- Particles are independent given c(t); c(t) is common to the field.
- Rates are constant per particle (±20% spread across particles).
- Bonds are independent and identical (linear hazards).
- Localisation noise is Gaussian and homoscedastic within a movie.
- Detection efficiency is constant over the movie.
- Kinetic parameters (in particular kdig) are shared by the movies of one condition.
- LPS0 = L_ref·rel_lps_conc, with a single calibration constant L_ref.
- Test movies belong to one of the 15 known conditions.

## 6. Limitations and failure modes

1. **Only three labelled movies,** all N = 6, dt = 1 s. Performance for N = 18 and dt ≠ 1 rests on simulation.
2. **The koff/kdig split is the weakest output.**
   - It depends on L_ref, calibrated on two movies that disagree by ×1.7.
   - kdig is assumed common within a condition.
   - The digestion fraction is capped at f ≤ 0.7. This is a loss-driven decision rule, not a measurement, and it binds for 71/156 movies.
   - Conditions with f > 1 (C04, C08) indicate residual bias in κ or kloss there.
   - The total loss rate kloss is accurate (about 2–12%).
3. **kloss is about 12% low at the highest rates** (SAUJ7P), which propagates into koff.
4. **Over-dispersion in strongly depleting conditions** (φ = 7–44) shows the linear-c mass-balance model misfits their shape. Their κ is significant but the point values are less reliable.
5. **Test parameters inherit condition-classifier errors** (5-fold CV: exact condition 0.84; rel_lps 1.00) and the risk of a wrong N, which remains possible for near ties below the re-fit threshold.
6. **Event-level (transition-time) inference is fundamentally limited** at dt = 1 s.
7. **Simulation and inference share the same model family.** Recovery studies are necessary, not sufficient, evidence. The posterior predictive checks are the main external-consistency test.

## 7. Recommendations for experimental design (within this model)

- Force or measure depletion (c(T) ≤ 0.8), or calibrate the absolute LPS surface density. This is the single most valuable change for koff/kdig.
- Prefer more labelled tracks (≥ 300 per movie) over lower localisation noise.
- Use shorter frame intervals (0.2 s raises state accuracy from 0.58 to 0.75 and event F1 from 0.29 to 0.48). This is needed to test hazard laws and resolve flickers without labels.
- Include reference movies with known N per particle type, so N selection is not a likelihood near-tie problem.

## 8. Reproducibility

Python package `phagekin/` with stage scripts in `scripts/`. Every script is run through `bash run_on_E.sh scripts/<script>.py`, which keeps temporary files, caches and logs on drive E. For neural runs, prefix with `PYBIN=.venv/Scripts/python`; that venv has torch 2.x CPU.

| step | command | output |
|---|---|---|
| QC / EDA | `run_stage1.py` | `results/stage1`, `figures/stage1` |
| mobility law | `run_stage2.py` | `results/stage2` |
| state inference + baselines | `run_stage3.py`, `run_stage3_het.py` | `results/stage3` |
| LOMO evaluation | `run_stage4.py` | `results/stage4` |
| fits of all 156 movies | `fit_all_movies.py --part 0 --nparts 1` (several workers share a lock-file queue) | `results/fits`, bond files |
| N re-check for near ties | `recheck_N.py validate|test`, then `fit_all_movies.py --only <id> --force_N <N>` | `results/fits/N_recheck_*.csv` |
| hazard laws | `run_stage5.py truth sens realexp` | `results/stage5` |
| depletion | `run_stage6.py --sim` | `results/stage6` |
| koff / kdig | `run_stage7.py` | `results/stage7` |
| simulation studies | `run_stage8.py recovery random ppc` | `results/stage8` |
| neural | `run_stage9.py`, `run_stage9_tune.py logreg bilstm`, `run_stage9_figure.py` | `results/stage9` |
| submission | `make_submission.py` | `submission_new/` → copied to `submission/` |
| figures | `make_final_figures.py` | `figures/final/` |

Random seeds are fixed in every script. All fits are deterministic given the seeds; torch training is deterministic on CPU with fixed seeds.
