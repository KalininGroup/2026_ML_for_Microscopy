# Inferring multivalent phage–LPS binding kinetics from single-particle tracks
### Full technical report: physical hidden-state modelling, validation and a neural benchmark

---

## Scope

The dataset is synthetic or semi-synthetic, so every result in this report is a model-recovery or validation result within that dataset. None of it is a biological finding about the P22 or 9NA phages. When this report says something was "discovered", it means the analysis recovered a property of the process that generated the data.

---

## Abstract

**Data.** 6 example movies with frame-level labels or known rates (3,399 tracks), plus 150 data and test movies (about 77,000 tracks, 56 M positions).

**Targets.**
- The hidden number of bonds k(t) between each phage and the surface, at every observed position.
- Five rates per movie:
  - kon, binding per free site;
  - koff, bond release;
  - kdig, enzymatic digestion of the bound LPS;
  - D_anchor, the mobility of a single bond;
  - and, for test movies, the unknown number of binding sites N.

**Approach.** We built one generative model and use it for inference, simulation and model checking. It is a continuous-time hidden Markov model (CT-HMM) with:
- exact transition matrices for the actual frame gaps;
- a mobility law D_k = A·s/(k + δ);
- a per-particle mobility multiplier s;
- survival and right-censoring;
- free, time-binned binding rates;
- an LPS mass balance that separates koff from kdig.

**Main results.**
- **Mobility law.** The data follow D_k = A/(k + δ) with δ ≈ 0.24, and the pure 1/k law is rejected. One consequence is that D_anchor equals A, not D₁; reporting D₁ would make it about 20% too low.
- **Per-particle heterogeneity.** Particle-to-particle mobility differences of about ±20% must be modelled. Ignoring them biases the rates 12–29% low, creates a spurious depletion signal, and makes the posteriors over-confident.
- **Bond states.** On held-out labelled movies, the heterogeneous CT-HMM reaches 0.558 exact accuracy, a mean absolute error (MAE) of 0.48, 0.97 within ±1, and an expected calibration error (ECE) of 0.016. The best baseline reaches 0.466 and the previous pipeline 0.418. On simulations the CT-HMM matches the Bayes-oracle accuracy (0.543 vs 0.544).
- **Kinetic rates.** The official mean |log10 error| on the three truth movies is 0.019 for kon, 0.011 for D_anchor, 0.059 for kdig and 0.142 for koff.
- **Depletion.** Landing of new particles and rebinding of bound particles are two independent observables. They agree on c(t), and across movies the observed depletion follows the mass-balance prediction (r = 0.84).
- **Neural benchmark (Stage 9).** BiLSTM, TCN, MLP and logistic-regression models were evaluated with nested, leak-free hyper-parameter selection. None beats the physical model: the best neural model scores 0.508 against 0.556 for the physical model on the same protocol, and in a combined model nested selection gives the network zero weight.

---

## Contents

1. Data and problem
2. Generative model
3. Stage 1: quality control and exploratory analysis
4. Stage 2: the multi-bond mobility law
5. Stage 3: hidden bond-state inference
6. Stage 4: leave-one-movie-out evaluation
7. Stage 5: bond-gain and bond-loss hazard laws
8. Stage 6: two independent reconstructions of c(t)
9. Stage 7: separating koff from kdig with mass balance
10. Stage 8: simulator, parameter recovery, observability, posterior predictive checks
11. Stage 9: neural emission models and hybrid decoding
12. Choosing N for test movies
13. Submission and self-scoring
14. Summary of findings
15. Assumptions
16. Limitations and failure modes
17. Recommendations for experimental design
18. Reproducibility
19. Appendix: figures, data products and file index

---

## 1. Data and problem

| split | movies | tracks | positions | median track length | right-censored tracks (median) |
|---|---|---|---|---|---|
| examples_bonds (frame-level labels) | 3 | 1,412 | 1.11 M | 390 | 25% |
| examples_kinetics (known rates) | 3 | 1,987 | 1.09 M | 281 | 21% |
| data | 75 | 37,532 | 28.0 M | 430 | 23% |
| test | 75 | 39,750 | 28.2 M | 398 | 23% |

**Conditions.**
- There are 15 conditions with 5 movies each in data/; C06, C09 and C12 have extra example movies.
- Every movie lasts 3,600 s.
- The frame interval is 0.2 s (C10), 5 s (C11) or 1 s (all other conditions).
- The test split has the same mix of frame intervals.

**What test movies do not give.** N, the particle type and the noise level are missing. N (6 or 18) therefore has to be inferred from the motion. The previous pipeline silently assumed N = 6.

**What the labels cover.** All three bond-labelled movies have N = 6, dt = 1 s and standard noise. Any validation outside that regime has to rely on the simulator.

**Scoring** (`public/score.py`):
- Rates: mean |log10(estimate + ε) − log10(true + ε)|, with ε = 10⁻⁴ for rates and 10⁻³ for D_anchor.
- Bond calls: share of exactly correct frames, and MAE.

**Figure:** F01 (data overview).

---

## 2. Generative model

One model is used throughout: for decoding, for the parameter fits, for simulation and for the predictive checks.

**Bond kinetics.** Each particle follows a continuous-time Markov chain on k ∈ {0, 1, …, N}:
- gain k → k+1 at rate kon·(N − k)·c(t);
- loss k → k−1 at rate kloss·k, with kloss = koff + kdig;
- k = 0 is absorbing: the particle leaves and its track ends.

**LPS mass balance.** A fraction kdig/kloss of all bond losses consumes LPS:
- −dc/dt = (kdig/LPS0)·B_total(t), where B_total is the total number of bonds on the surface;
- equivalently, c(t) = 1 − κ·I(t), with I(t) = ∫₀ᵗ B_total and κ = kdig/LPS0.

**Mobility.** D_k = A·s_i/(k + δ).
- δ is an additive friction term (Stage 2).
- s_i is a per-particle multiplier (about ±20%).
- The reported D_anchor equals A·E[s].

**Observation.** A displacement over the interval Δt between hidden states i and j is Gaussian on each axis, with variance v_ij = s·(D_i + D_j)·Δt + 2σ².

**Particle heterogeneity.** In line with the README, each particle draws its own rates and mobility with about ±20% spread around the condition values.

---

## 3. Stage 1: quality control and exploratory analysis

**Integrity checks.** All 12 checks pass:
- metadata dt equals condition dt, and n_frames·dt equals the movie length;
- track counts match the files;
- no duplicate (track, frame) pairs, no Δt ≤ 0 and no missing coordinates;
- t = frame·dt exactly;
- labelled k is always between 1 and N.

**Preprocessing** (`phagekin/io.py`):
- Rows are sorted stably by (track, frame), and differences are taken in float64.
- Displacements are computed only within a track.
- The actual Δt is kept. Gaps of up to 6 frames occur (median 2.5% of steps).
- Coordinates are never clipped: 14–26% of positions lie outside the nominal 100 µm field, so the field size is not a hard boundary.

**Findings that shaped the models.**
1. **The labels are snapshots of a continuous-time chain.** There are 974 jumps of two or more bonds within one frame, against about 953 predicted. A model allowing only "±1 per frame" is therefore misspecified, and transitions need P = exp(QΔt).
2. **Early track endings are real detachments.** Tracks that end before the movie ends always end at k = 1 or k = 2. None of the k = 2 endings is followed by a new track nearby (0 of 44), and their frequency (6%) matches two bond losses within one frame. There is no sign of tracking loss or fragmentation. Tracks within 3 frames of the movie end are treated as right-censored.
3. **Localisation noise is small** (σ ≈ 0.015–0.03 µm, about 0.05 µm in high-noise C05). The previous pipeline's fixed σ = 0.14 µm was 5–10× too large.
4. **The limit on state resolution is intrinsic.** In 2-D, dr² for a fixed state is exponentially distributed (coefficient of variation 1), while neighbouring states at high k differ in mean by only about 20%. Telling them apart takes about 20–40 frames, but the state changes with probability 0.05–0.1 per frame, so exact accuracy has a ceiling well below 1.
5. **The first observed state is k = 1 in 95–99.5% of tracks.** The prior on the first state should favour k = 1 strongly but not force it.
6. **Arrival rates fall over the movie in C01, C02, C08 and C13.** This is a first model-free sign of LPS depletion.
7. **Censoring is heavy in long-binding conditions** (82% of tracks in C12, 94% in C08). Track lifetimes alone cannot identify kloss there; the internal transitions must carry the information.

---

## 4. Stage 2: the multi-bond mobility law

**Method.**
- State-conditioned MSD_k(τ) over lags 1–20 frames, using only windows that stay inside one track and one run of constant true k.
- A weighted fit MSD = 4D_k·τ + C_k over lags 1–8.
- 1,000 bootstrap resamples of whole trajectories.
- Generalised-least-squares comparison of candidate laws.
- Paired within-track ratios D_k/D_{k+1}. Each particle is compared with itself, so particle heterogeneity cannot affect the ratio.
- Null simulations under exact 1/k, and alternative simulations under A/(k + δ).

| model | χ² / dof | AIC | shape parameter |
|---|---|---|---|
| A/k | 293.8 / 15 | 299.8 | – |
| D₀ + A/k | 98.2 / 12 | 110.2 | – |
| A·k^(−α) | 42.0 / 14 | 50.0 | α = 0.904 |
| D₀ + A·k^(−α) | 11.4 / 11 | 25.4 | α = 0.78, with an unphysical D₀ < 0 |
| **A/(k + δ)** | **12.5 / 14** | **20.5** | **δ = 0.239** |

**The 1/k law is rejected.**
- In all three movies the bootstrap interval for α excludes 1: 0.901, 0.917 and 0.898.
- Exact-1/k null simulations return α = 0.995 ± 0.008, so the estimator is unbiased.
- Noise, transitions within a frame, missing frames and heterogeneity do not produce the deviation.

**Additive friction describes the data.**
- Paired ratios: D₁/D₂ = 1.80, 1.78 and 1.82, against 1.80 predicted with δ = 0.24 and 2.00 under 1/k.
- Rescaling by (k + δ) collapses every state of all three movies onto one line to within about ±2% (F02).
- A planted δ = 0.237 is recovered as 0.248 ± 0.016.

**Other checks.**
- The MSD is linear from 1 to 20 s and the intercepts are essentially zero, so there is no confinement and no measurable noise floor.
- Increments within a state are Gaussian (kurtosis 3.03–3.10).
- δ does not differ between P22 (0.236) and 9NA (0.259 and 0.217).

**Interpretation.** The simulator appears to include a drag on the particle body of about one quarter of one anchor's drag: ζ = k·ζ_anchor + ζ_particle.

**Consequence for D_anchor.**
- The "mobility of one anchor" is A, and a one-bond particle moves at D₁ = A/(1 + δ) ≈ 0.81·A.
- An independent check on the movies with known kinetics gives true D_anchor ≈ 1.20·D₁.
- The previous pipeline reported D₁, which is about 20% too low.

**Figures:** F02, S01.

---

## 5. Stage 3: hidden bond-state inference

**Methods compared.**
- One-step threshold.
- Rolling MSD, with and without a median filter.
- Standard discrete-time HMM: free N×N transition matrix, free variance per state, Δt ignored.
- Physical CT-HMM: homogeneous and heterogeneous versions.

Everything learned from labels (δ, the D₁ calibration and the baseline windows) comes only from the other two labelled movies. The HMMs themselves are fitted to each movie without labels.

**Physical CT-HMM.**
- **Transitions:** generator Q with u_b·(N − k) up and kloss·k down. The 1 → 0 leak is kept, so a track that continues is evidence of survival. P = exp(QΔt) is computed for each actual frame gap.
- **Time-varying binding:** u_b = kon·c(t_b) is free in each of 12 time bins, so c_up(t) comes directly out of the fit.
- **Emissions:** pair-Gaussian, conditioned on the states at both ends of each interval.
- **Per-particle mobility:** a grid s ∈ [0.7, 1.3] with 5–7 points, and per-movie mixture weights estimated by non-parametric maximum likelihood (NPMLE).
- **First observation:** arrival at a uniform time within the preceding interval with k = 1, then evolved forward, with a floor of 10⁻³.
- **End of a track:** right-censoring contributes a factor of 1; an earlier ending contributes the probability of detaching, 1 − Σ_j P_ij.
- **Fitting:** exact EM with Van Loan end-point-conditioned statistics, accelerated with SQUAREM. The mobility grid is stacked into the batch dimension, so the heterogeneous model costs about 3× the homogeneous one instead of 7×.
- **Outputs:** posterior state probabilities, per-frame MAP states and Viterbi paths.

**Engine validation (simulations).**
- With the true labels as input, the continuous-time MLE returns kon 0.01522 and kloss 0.01216 (true 0.015 and 0.012).
- EM reaches the information limit: accuracy at the true parameters vs after EM is 0.544 vs 0.543 for N = 6, and 0.370 vs 0.367 for N = 18.
- With ±25% heterogeneity in D, the homogeneous model gives kon 0.0124 and the heterogeneous model 0.0167 (true 0.0168). Accuracy is 0.456 vs 0.518.

**Held-out accuracy on the labelled movies.**

| method | 8PXAOX | BWPU3Z | 9HV39E |
|---|---|---|---|
| threshold | 0.156 | 0.183 | 0.170 |
| rolling + median | 0.433 | 0.466 | 0.494 |
| standard HMM | 0.421 | 0.492 | 0.480 |
| previous pipeline v6 | 0.402 | 0.376 | 0.479 |
| CT-HMM, homogeneous | 0.455 | 0.476 | 0.545 |
| **CT-HMM, heterogeneous (MAP)** | **0.505** | **0.586** | **0.578** |
| CT-HMM, heterogeneous (Viterbi) | 0.442 | 0.485 | 0.511 |

**Key discovery: per-particle mobility heterogeneity.**
- The homogeneous model passed every simulation check but gave rates 12–29% too low on real data, plus an artificial decline in kon·c(t).
- The true labels showed why. Within runs of constant k, segment mobility scatters beyond sampling noise (CV ≈ 0.14), and two segments of the same track are correlated (r ≈ 0.45). The scatter is therefore a persistent property of each particle.
- A model with one shared D reads fast particles as low k and slow particles as high k. That suppresses the transitions it detects and fakes a time trend.
- Modelling s_i removes all three symptoms. The rates then agree with the label-based MLE within 0–7%, and the spurious decline in BWPU3Z (0.77) disappears (0.95, against 0.96 from the labels).

**Choice of decoder.** The per-frame MAP state scores 6–10 points higher than the Viterbi path for frame-level scoring, so MAP is submitted.

**Figures:** F03, S02.

---

## 6. Stage 4: leave-one-movie-out evaluation

### 6.1 Bond states

Each movie's δ, the first-step calibration and the baseline windows come from the other two movies. The CT-HMM sees no labels.

| method | exact | MAE | within ±1 | macro-F1 | gain-event F1 | loss-event F1 | NLL | ECE |
|---|---|---|---|---|---|---|---|---|
| threshold | 0.170 | 1.71 | 0.48 | 0.18 | 0.16 | 0.15 | – | – |
| rolling | 0.455 | 0.64 | 0.91 | 0.47 | 0.22 | 0.22 | – | – |
| rolling + median | 0.465 | 0.63 | 0.92 | 0.48 | 0.21 | 0.21 | – | – |
| standard HMM | 0.466 | 0.63 | 0.91 | 0.49 | 0.24 | 0.21 | 1.30 | 0.162 |
| CT-HMM, homogeneous | 0.492 | 0.58 | 0.94 | 0.50 | 0.25 | 0.24 | 1.26 | 0.145 |
| **CT-HMM, heterogeneous (MAP)** | **0.558** | **0.48** | **0.97** | **0.56** | **0.28** | **0.26** | **0.99** | **0.016** |
| CT-HMM, heterogeneous (Viterbi) | 0.480 | 0.59 | 0.93 | 0.45 | 0.15 | 0.13 | – | – |
| previous pipeline v6 | 0.418 | 0.72 | 0.87 | 0.44 | 0.14 | 0.11 | – | – |

Event F1 counts a detected transition as correct if it falls within ±3 frames of a true one.

- **Calibration.** ECE is 0.016 (F05), so the soft posterior counts can be trusted in Stages 5–7.
- **No time trend.** Accuracy is 0.56 in each 20-minute block of the movie, so no time-dependent bias remains that could fake depletion.
- **By true k.** Accuracy is at least 0.57 for k ≤ 4 and 0.30 at k = 6 (D₅/D₆ is only 1.19). Almost all errors are ±1.
- **By track length.** Accuracy is 0.81 for tracks under 50 positions and 0.55 for tracks over 1,000; short tracks mostly stay at k ≤ 2.
- **Event detection.** Every method has a low ceiling (recall about 0.2, F1 about 0.27), because brief flickers lasting 1–3 frames cannot be resolved at dt = 1 s. For this reason the rates come from expected counts, not from detected events.

**Figures:** F04, F05, S03.

### 6.2 Kinetics on the three truth movies (blind, N known)

| movie | D_anchor (true → fit) | kon (true → fit) | kloss (true → fit) |
|---|---|---|---|
| SAUJ7P | 0.668 → 0.685 | 0.0169 → 0.0162 | 0.0205 → 0.0186 |
| FZKVZK | 0.608 → 0.635 | 0.0065 → 0.0072 | 0.0038 → 0.0038 |
| X6BIQ3 | 0.401 → 0.416 | 0.0082 → 0.0082 | 0.0110 → 0.0103 |

The largest |log10 error| is 0.019 for D_anchor, 0.046 for kon and 0.041 for kloss.

### 6.3 Simulated regimes

| regime | threshold | rolling + median | standard HMM | CT-HMM, heterogeneous |
|---|---|---|---|---|
| reference (dt = 1, N = 6, σ = 0.03) | 0.148 | 0.459 | 0.455 | **0.545** |
| dt = 0.2 s | 0.157 | 0.508 | 0.539 | **0.684** |
| dt = 5 s | 0.145 | 0.291 | 0.334 | **0.429** |
| σ = 0.06 µm | 0.148 | 0.454 | 0.447 | **0.545** |
| N = 18 | 0.075 | 0.320 | 0.313 | **0.367** |

The ranking is the same in every regime. Accuracy is set by the frame interval and the level spacing (N), not by noise at these σ.

**Figure:** S04.

---

## 7. Stage 5: bond-gain and bond-loss hazard laws

**Hypothesis.** λ_gain = kon·(N − k)^β·c(t) and λ_loss = kloss·k^γ, with null β = γ = 1.

### 7.1 With truth labels

Hazards are counted from the labels and fitted by Poisson regression with exposure offsets. Multi-step jumps are split into unit steps, and each detachment adds k_last losses. Without those detachment losses, γ comes out at about 1.2 even in null simulations.

| movie | β [95% CI] | γ [95% CI] |
|---|---|---|
| 8PXAOX | 0.87 [0.74, 0.97] | 0.94 [0.89, 0.99] |
| BWPU3Z | 0.89 [0.77, 1.06] | 0.95 [0.84, 1.07] |
| 9HV39E | 0.94 [0.80, 1.09] | 0.98 [0.94, 1.03] |

Null simulations with ±20% particle heterogeneity give β = 0.97 ± 0.05 and γ = 0.96, against about 1.01 without heterogeneity. The cause is survivor selection: particles with high koff leave early, so the high-k states are enriched in particles with low koff. Once this selection effect is accounted for, the observed exponents are consistent with linear laws, and no cooperativity is needed.

### 7.2 Without labels

**One EM step from the null fit fails.** It returns β ≈ 0.93–1.02 whatever the planted value, because the posterior counts are dominated by the null model's transition prior.

**Full EM with free (β, γ)** has an exact M-step in `hmm.py`. In simulation:

| planted | β̂ | γ̂ | LRT (2 df; 5% cut-off 5.99) |
|---|---|---|---|
| null | 1.10 | 0.93 | 0.8 |
| β = 0.7 | 0.80 | 0.90 | 8.1 |
| β = 1.3 | 1.45 | 0.97 | 8.4 |
| γ = 0.7 | 1.08 | 1.06 | 5.2 |
| γ = 1.3 | 1.17 | 1.08 | 4.2 |

- Departures in β are detected with the correct sign.
- γ is only weakly identifiable, and part of its signal leaks into β.
- On real movies, BWPU3Z gives β̂ = 1.61 (LRT 15.0), a strong "cooperativity" that the truth labels (β = 0.89) refute. The label-free test therefore has an inflated false-positive rate, and it was not used to change the model.

**Verdict.** The linear laws pass on the labelled data. Testing the laws without labels is unreliable, and this is documented as a negative result.

**Figure:** F06.

---

## 8. Stage 6: two independent reconstructions of c(t)

The movie is divided into 12 bins of 5 minutes. Two observables respond to c(t) through different processes and share no data path:

- **c_arrival(t)**, from landing: new tracks per bin (excluding tracks present at frame 0), with E[a_b] = λ₀·c(t_b)·Δ_b and a track bootstrap for the band.
- **c_up(t)**, from rebinding: CT-HMM expected upward transitions U_b against expected free-site exposure F_b = Σ_k (N − k)·T_k,b, with E[U_b] = kon·c(t_b)·F_b. No shape is imposed on c(t).

| condition | c_arrival (last 15 min) | c_up (last 15 min) | correlation | band overlap |
|---|---|---|---|---|
| C01 (N = 18) | 0.65 | 0.65 | 0.59 | 1.00 |
| C02 | 0.72 | 0.75 | 0.61 | 1.00 |
| C08 (6× LPS) | 0.54 | 0.43 | 0.58 | 1.00 |
| C13 | 0.60 | 0.56 | 0.84 | 1.00 |
| weakly depleting conditions | 0.79–0.97 | 0.84–1.05 | about 0 | 0.91–1.00 |

- **Where depletion is strong,** the two observables agree on both the size and the time course of the drop. A global, LPS-limited process is seen identically by landing and by rebinding.
- **Where depletion is weak** (c(T) > 0.85), there is nothing to correlate, but the 95% bands still overlap in at least 91% of bins.
- **Positive control:** true c(T) = 0.79; c_up = 0.86 and c_arrival = 0.63.
- **Precision:** c_up is 3–5× more precise than c_arrival, because it uses tens of thousands of rebinding events instead of hundreds of arrivals.
- **Single movies are not enough** to resolve weak depletion. This motivates the condition-level pooling in Stage 7.

**Figures:** F07, S05, S06.

---

## 9. Stage 7: separating koff from kdig with mass balance

**The identifiability problem.** The trajectories show only kloss = koff + kdig, because both processes remove one bond at a rate proportional to k. The only observable difference is that digestion consumes LPS.

**Mass balance.**
- B_total = Σ_i E[k_i] / (label_fraction·(1 − p_missing)) counts all bonds on the surface, labelled or not.
- c(t) = 1 − κ·I(t).
- κ is fitted jointly to arrivals and rebinding by Poisson likelihood, with per-movie nuisance parameters λ₀ and kon.

| problem observed | decision |
|---|---|
| κ per movie was far too noisy: kdig ranged 0–0.05 within one condition. | Pool κ per condition, as the README sets kinetics per condition. |
| Under kdig = 0 the plain LRT gave p ≈ 0.003 in simulation, i.e. too many false positives. | Quasi-Poisson test: φ = Pearson X²/dof, LRT/φ; kdig = 0 unless the adjusted p < 0.05. |
| LPS0 is unknown in absolute units. | LPS0 = L_ref·rel_lps_conc. L_ref is calibrated on SAUJ7P (1.82×10⁵) and X6BIQ3 (3.04×10⁵); the geometric mean is 2.35×10⁵. |
| The condition kdig exceeded kloss in 26 movies, which would give koff < 0. | Split each movie's kloss by the digestion fraction f = kdig_cond / median kloss_cond. |
| f > 1 in C04 and C08, which is physically impossible. | Cap f at 0.7. This is a decision rule that minimises the worst-case log error for true f in 0.5–0.8; it is not a measurement. |

**Condition-level results.**
- 10 of 15 conditions show significant digestion.
- C03, C07, C12, C14 and C15 are compatible with kdig = 0. C12 contains FZKVZK, whose true kdig is 0, so it is correctly identified. The plain LRT would have assigned it kdig = 0.0013, a cost of 1.1 log10 units.
- Strongly depleting conditions are over-dispersed (φ: C08 44, C01 6.9, C13 7.3), which points to a misfit of the shape of the linear c(t). Their κ is still highly significant.

**Cross-movie test of mass balance (F08).** For 81 movies of known condition, the predicted depletion κ_cond·I(T) is plotted against the depletion observed independently in Stage 6. The correlation is r = 0.84: movies with more bonds on the surface deplete more, as mass balance requires.

**Validation on the truth movies.** The leave-one-out (LOO) rows use the other movie's L_ref only.

| | SAUJ7P | FZKVZK | X6BIQ3 |
|---|---|---|---|
| kon (true → est.) | 0.0169 → 0.0158 | 0.0065 → 0.0064 | 0.0082 → 0.0087 |
| D_anchor | 0.668 → 0.672 | 0.608 → 0.629 | 0.401 → 0.416 |
| kloss | 0.0205 → 0.0180 | 0.0038 → 0.0038 | 0.0106 → 0.0103 |
| kdig | 0.0112 → 0.0126 | 0 → 0 | 0.0078 → 0.0058 |
| koff | 0.0093 → 0.0054 | 0.0038 → 0.0038 | 0.0028 → 0.0045 |
| kdig |log10 error| (LOO) | 0.05 (0.05) | 0 | 0.13 (0.24) |
| koff |log10 error| (LOO) | 0.23 (0.23) | 0 | 0.20 (0.30) |

**Test movies.** A random forest on label-free features predicts each test movie's condition. In 5-fold cross-validation it gets the exact condition right in 84% of cases and rel_lps_conc, which is what LPS0 needs, in 100%. Each test movie then gets kdig = f(predicted condition)·kloss.

**Verdict.** The split is identifiable at the condition level wherever depletion is measurable, and the kdig = 0 vs kdig > 0 decision is right on all three truth movies. Precision is about a factor of 1.5, and the cap decides the split for 71 of 156 movies.

**Figure:** F08.

---

## 10. Stage 8: simulator, parameter recovery, observability, posterior predictive checks

**Simulator** (`phagekin/simulate.py`).
- Sub-steps of h ≤ 0.1 s, with per-particle draws of kon, koff, kdig and mobility.
- Global LPS consumption that couples all particles.
- Landing rate proportional to c(t).
- D_k law, localisation noise, label fraction, missing frames and right-censoring.
- A 1-hour movie takes about 2 s to simulate.
- Every recovery fit runs the full real-data pipeline.

### 10.1 One factor at a time (F09)

The reference movie has N = 6, kon 0.012, koff 0.006, kdig 0.006, D 0.55, σ 0.03, dt 1 s, about 360 labelled tracks and c(T) ≈ 0.79.

| factor varied | state accuracy | D, kon, kloss |log10 error| | kdig |log10 error| |
|---|---|---|---|
| σ 0.01–0.2 µm | 0.57 → 0.55 | < 0.04 | 0.04–0.27, no trend |
| dt 0.2 / 1 / 2 / 5 s | 0.75 / 0.58 / 0.52 / 0.46 | < 0.04 | 0.04–0.15 |
| labelled tracks 90 / 180 / 360 / 700 | about 0.58 | < 0.05 | 0.83 / 0.33 / 0.04 / 0.05 |
| 1 − c(T): 0 / 0.025 / 0.095 / 0.21 / 0.32 | 0.55 → 0.60 | < 0.04 | 0 / 0.70 / 0.06 / 0.04 / 0.15 |
| N = 18 | 0.37 | < 0.05 | 0.02 |

- State accuracy is set by the frame interval, not by noise.
- D, kon and kloss are robust everywhere.
- kdig needs about 300 or more labelled tracks and at least 5–10% depletion.

### 10.2 Random-parameter recovery (14 movies, F09 and S07)

| parameter | mean |log10 error| |
|---|---|
| D_anchor | 0.007 |
| kon | 0.019 |
| kloss | 0.013 |
| kdig (single movie, true LPS0) | 0.34 |
| koff (single movie, true LPS0) | 0.37 |

- All three movies simulated with kdig = 0 were correctly given kdig = 0.
- The failures are concentrated in weakly depleting movies (c(T) > 0.94).

### 10.3 Posterior predictive checks (6 example movies)

Each movie is re-simulated from its fitted parameters and decoded with the same CT-HMM, so the comparison is like-for-like.

| movie | median step (obs / sim) | mean k | median dwell (frames) | censored fraction |
|---|---|---|---|---|
| SAUJ7P | 0.164 / 0.162 | 2.72 / 2.74 | 15 / 16 | 0.11 / 0.10 |
| X6BIQ3 | 0.101 / 0.101 | 2.69 / 2.71 | 24 / 24 | 0.21 / 0.21 |
| FZKVZK | 0.116 / 0.114 | 3.60 / 3.63 | 42 / 43 | 0.74 / 0.75 |
| 8PXAOX | 0.119 / 0.117 | 3.14 / 3.17 | 18 / 18 | 0.25 / 0.32 |
| 9HV39E | 0.159 / 0.159 | 2.83 / 2.84 | 22 / 23 | 0.23 / 0.22 |
| BWPU3Z | 0.078 / 0.077 | 4.13 / 4.09 | 51 / 49 | 0.90 / 0.91 |

- Steps, occupancy, dwell times, Δk per frame, terminal states, censoring and arrivals all agree within a few per cent.
- The one systematic misfit: simulated tracks are 10–30% longer in 4 of 6 movies. This suggests the true particle heterogeneity is somewhat broader, or differently shaped, than the assumed uniform ±20%.
- A methodological lesson: comparing inferred observed states with true simulated states made dwell times look 2× too long, because MAP decoding smooths over short flickers. Both sides of a predictive check must be decoded the same way.

**Figures:** S08 and S09 (posterior predictive checks).

---

## 11. Stage 9: neural emission models and hybrid decoding

**Question.** Can a learned model, alone or combined with the CT-HMM, infer bond numbers better than the physical model?

**Features** (all label-free):
- step log-displacements and frame gaps;
- multiscale centred displacements over lags 2–32;
- rolling local-MSD level, slope and intercept;
- context: movie time, log dt, σ²/(A·dt), position within the track and track length.

**Models.**
- BiLSTM, 2 × 64 (main model).
- Dilated non-causal TCN.
- Per-row MLP on short-range features (a true local emission).
- Multinomial logistic regression.

**Training regimes.**
- Simulation only (14 randomised simulated movies).
- Simulation pre-training plus fine-tuning on the two training movies.
- Real movies only.

**Hybrid decoding.** The scaled likelihood (p_nn/π)^λ enters the CT-HMM forward–backward as a node potential, in two ways:
- with the physical emission switched off (neural model plus CT transitions);
- with it kept (product of experts).

In both cases it is integrated exactly over the mobility mixture.

**Nested selection.** λ, the regularisation strength C, hidden size, learning rate and number of epochs are all chosen inside the two training movies: train on one, validate on the other, both ways. The held-out movie is used once.

| model | accuracy | NLL | ECE |
|---|---|---|---|
| **physical CT-HMM, heterogeneous (same protocol)** | **0.556** | **0.99** | **0.017** |
| BiLSTM, simulation only | 0.490 | 1.12 | 0.030 |
| BiLSTM, sim + fine-tune | 0.490 | 1.13 | 0.035 |
| BiLSTM, real only | 0.484 | 1.15 | 0.038 |
| BiLSTM, nested tuning (H ∈ {32, 64, 128} × lr ∈ {2e-4, 1e-3} × epochs ∈ {2, 5}) | 0.487 | 1.14 | 0.031 |
| TCN | 0.496 | 1.12 | 0.032 |
| logistic regression (nested C) | 0.405 | 1.37 | – |
| per-row MLP | 0.299 | 1.62 | 0.053 |
| BiLSTM + CT transitions | 0.464 | 1.57 | 0.26 |
| BiLSTM × physical | 0.556 (λ = 0 on all movies) | 0.99 | 0.017 |
| logistic regression × physical | 0.556 (λ = 0) | – | – |

**Ablations** (BiLSTM trained on simulations):

| variant | accuracy |
|---|---|
| all features | 0.490 |
| no multiscale | 0.502 |
| no local MSD | 0.490 |
| no context | 0.485 |
| step features only | 0.484 |
| absolute units (no A scaling) | **0.508** |

**Interpretation.**
1. **The physical model is at the information limit.** It matches the Bayes oracle on simulations. The best neural model is about 5 points below it on real movies and less well calibrated.
2. **Neural evidence adds nothing.** Nested selection always chose λ = 0.
3. **The simulator is realistic enough to train on.** Simulation-only training (0.490) equals fine-tuning on real labels (0.490) and beats real-only training (0.484). This is an independent confirmation of the generative model.
4. **Sequence context is what matters.** Per-row models score 0.30–0.41 and sequence models about 0.49. Removing engineered features barely matters: the BiLSTM rediscovers the information from the raw steps.
5. **Tuning does not help.** With only two training movies the inner validation signal is too noisy: the selected settings differed between folds, and held-out accuracy was 0.487 against 0.490 for the default. The differences between neural variants (about ±0.03) are comparable to the spread between movies, so their ranking is not significant.

**Two design errors found and fixed during development.**
- *Double counting:* the BiLSTM output is a whole-track posterior, so feeding it untempered as a per-frame likelihood multiplies correlated evidence. That first attempt scored 0.43.
- *Leaky λ selection:* choosing λ on the fine-tuning movies overfits. Nested selection fixes this.

**Figure:** F10.

---

## 12. Choosing N for test movies

**Rule.**
1. If dt ≠ 1 s, set N = 6 (the C10 and C11 conditions both have N = 6).
2. Otherwise, if the motion fingerprint q10 ≥ 0.235, set N = 6.
3. Otherwise, fit both N = 6 and N = 18 on 40,000 rows and pick the higher likelihood.

**Validation on the 75 data movies.** The rule chose correctly in 72 of 75. All three errors were near ties.

**Near-tie re-check.** Cases with |Δℓ|/40,000 < 1.5×10⁻⁴ are refitted on 80,000 rows with 30 E-steps. This gets all 10 near ties in the data movies right, including the 3 earlier errors.

**On test movies.** Six movies were re-checked. One (EXPC4L) switched from N = 18 to N = 6 and was refitted.

**Figure:** S10.

---

## 13. Submission and self-scoring

**Contents of `submission/`.**
- `params_data.csv` and `params_test.csv`, rows in template order.
- `bonds/<movie>.csv`: 150 files, all checked complete and valid.

**Bond calls.** Per-frame MAP states from the heterogeneous CT-HMM.

**Parameters.**
- D_anchor = A·E[s].
- kon from the joint mass-balance fit.
- kloss from the CT-HMM.
- kdig = f·kloss and koff = (1 − f)·kloss.

**Backup.** The previous submission is kept in `submission_old_v6/` (verified identical to the old version).

**Self-scores with the official scorer (example movies only).**

| | share exact | MAE |
|---|---|---|
| bonds | 0.551 | 0.484 |

| | kon | koff | kdig | D_anchor |
|---|---|---|---|---|
| mean |log10 error| | 0.019 | 0.142 | 0.059 | 0.011 |

**Caveats on these self-scores.**
- The bond fits use no labels, but δ was estimated on these movies.
- The koff and kdig scores are partly in-sample because L_ref was calibrated on two of the three kinetics movies. Leave-one-out values are in Section 9.

---

## 14. Summary of findings

1. **The labels are snapshots of a continuous-time chain** (974 multi-bond jumps observed vs 953 expected), so discrete one-step models are misspecified.
2. **The mobility law is D_k = A/(k + δ) with δ ≈ 0.24, not A/k.** D_anchor is A, about 1.2·D₁.
3. **Per-particle mobility heterogeneity of about ±20% is essential.** Without it the rates are 12–29% low, a spurious depletion appears, and ECE is 0.145 instead of 0.016.
4. **The hazards are linear in (N − k) and k** once survivor selection is accounted for. A label-free test of the hazard laws is unreliable.
5. **Depletion is global and obeys mass balance.** Two independent observables agree, and the cross-movie test gives r = 0.84.
6. **koff and kdig can be separated only through depletion, and only at the condition level.** Within one movie this needs at least about 300 labelled tracks and at least 5–10% depletion.
7. **The physical model sits at the information limit.** Neural models, even tuned and hybridised, do not improve on it. Networks trained only on simulations transfer to real data without loss, which validates the simulator.

---

## 15. Assumptions

- Particles are independent given c(t), and c(t) is common to the whole field.
- Rates are constant within a particle, with about ±20% spread between particles.
- Bonds are independent and identical (linear hazards).
- Localisation noise is Gaussian and constant within a movie.
- Detection efficiency is constant over time.
- kdig is shared by the movies of one condition.
- LPS0 = L_ref·rel_lps_conc, with a single calibration constant.
- Test movies belong to one of the 15 known conditions.

---

## 16. Limitations and failure modes

1. **Only three labelled movies, all N = 6 and dt = 1 s.** Performance for N = 18 and dt ≠ 1 s rests on the simulator.
2. **The koff/kdig split is the weakest output.**
   - L_ref rests on two movies that disagree by ×1.7.
   - kdig is assumed common within a condition.
   - The cap f ≤ 0.7 is a decision rule and binds for 71 of 156 movies.
   - f > 1 in C04 and C08 points to residual bias in κ or kloss there.
3. **kloss is about 12% low at the highest rates** (SAUJ7P), and this propagates into koff.
4. **The strongly depleting conditions are over-dispersed** (φ = 7–44), so the linear shape of c(t) misfits them.
5. **Test parameters inherit the condition classifier's errors** (exact condition right in 84% of CV cases) and a residual risk of a wrong N for near ties below the re-check threshold.
6. **Transition times cannot be resolved well at dt = 1 s** (event F1 about 0.27).
7. **Simulation and inference share one model family,** so recovery studies are necessary but not sufficient evidence. The posterior predictive checks and the training transfer of Stage 9 are the external consistency tests. Even so, simulated tracks are 10–30% longer than real ones.
8. **The neural models were trained only for N = 6 and on CPU,** which limited model size.

---

## 17. Recommendations for experimental design (within this model)

1. **Measure or force depletion** (c(T) ≤ 0.8), or calibrate the absolute LPS surface density. This is the single most valuable change for koff and kdig.
2. **Prefer more labelled tracks (≥ 300 per movie) over lower noise.** kdig error falls from 0.83 to 0.04 log10 between 90 and 360 tracks, while σ between 0.01 and 0.2 µm barely matters.
3. **Use shorter frame intervals.** dt = 0.2 s raises state accuracy from 0.58 to 0.75 and event F1 from 0.29 to 0.48. This is the only way to resolve flickers and to test the hazard laws without labels.
4. **Include reference movies with known N for each particle type,** so that choosing N does not depend on likelihood near-ties.

---

## 18. Reproducibility

- **Code:** the Python package `phagekin/` (`io`, `msd`, `hmm`, `hazards`, `depletion`, `simulate`, `neural`, `metrics`, `baselines`), with stage scripts in `scripts/`.
- **Running scripts:** each runs as `bash run_on_E.sh scripts/<script>.py`, which keeps temporary files, caches and logs on drive E.
- **Neural runs:** prefix with `PYBIN=.venv/Scripts/python` (torch, CPU).
- **Determinism:** all random seeds are fixed, so the fits and the CPU training are deterministic.

| step | command | output |
|---|---|---|
| quality control and exploration | `run_stage1.py` | `results/stage1` |
| mobility law | `run_stage2.py --boot 1000 --nsim 3` | `results/stage2` |
| state inference | `run_stage3.py`, `run_stage3_het.py` | `results/stage3` |
| leave-one-movie-out evaluation | `run_stage4.py` | `results/stage4` |
| fits of all 156 movies | `fit_all_movies.py` (several workers share a lock-file queue) | `results/fits` |
| N re-check for near ties | `recheck_N.py validate\|test`; `fit_all_movies.py --only <id> --force_N <N>` | `results/fits/N_recheck_*.csv` |
| hazard laws | `run_stage5.py truth sens realexp` | `results/stage5` |
| depletion | `run_stage6.py --sim` | `results/stage6` |
| koff / kdig | `run_stage7.py` | `results/stage7` |
| simulation studies | `run_stage8.py recovery random ppc` | `results/stage8` |
| neural models | `run_stage9.py`; `run_stage9_tune.py logreg bilstm`; `run_stage9_figure.py` | `results/stage9` |
| submission | `make_submission.py` | `submission/` |
| figures | `make_final_figures.py` | `figures/final/` |

---

## 19. Appendix

### A. Figures (`figures/final/`)

| ID | content |
|---|---|
| F01 | data overview: tracks, conditions, frame intervals, censoring |
| F02 | mobility-law collapse: 1/k vs 1/(k + δ), paired ratios |
| F03 | example CT-HMM posteriors and decoded paths against the truth |
| F04 | leave-one-movie-out confusion matrices and method comparison |
| F05 | event detection and calibration (reliability diagram) |
| F06 | hazard laws: truth-label exponents, null simulations, label-free test |
| F07 | depletion seen by two independent observables (c_arrival vs c_up) |
| F08 | mass balance: kdig CI per condition, predicted vs observed depletion (r = 0.84), kdig vs kloss |
| F09 | observability map and random-parameter recovery |
| F10 | neural models vs the physical CT-HMM |
| S01 | bootstrap distributions of α and δ |
| S02 | Stage 3 method comparison |
| S03 | accuracy by true k, track length and movie time |
| S04 | simulated regimes |
| S05 | c(t) on the kinetics example movies |
| S06 | agreement statistics for the two c(t) reconstructions |
| S07 | parameter recovery (scatter plots) |
| S08, S09 | posterior predictive checks (SAUJ7P, FZKVZK) |
| S10 | motion fingerprint used to choose N |

### B. Main data products

| file | content |
|---|---|
| `results/stage4/` | leave-one-movie-out metrics for every method |
| `results/fits/` | per-movie CT-HMM fits, N choice and re-check tables |
| `results/stage7/movie_kinetics.csv` | final kon, koff, kdig and D_anchor per movie |
| `results/stage7/condition_depletion.csv` | κ, φ, p-values, kdig_cond and f per condition |
| `results/stage8/recovery*.csv` | parameter-recovery tables |
| `results/stage9/accuracy_summary.csv` | neural-benchmark summary |

### C. Per-stage reports

`reports/stage1_eda.md`, `stage2_diffusion_scaling.md`, `stage3_state_inference.md`, `stage4_lomo_evaluation.md`, `stage5_hazard_laws.md`, `stage6_depletion.md`, `stage7_koff_kdig.md`, `stage8_simulation_recovery.md`, `stage9_neural.md`; short summary: `final_report.md`.
