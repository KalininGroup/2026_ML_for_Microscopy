# Stage 3 — Hidden bond-state inference

Reproduce:
* `bash run_on_E.sh scripts/run_stage3.py` — baselines, standard HMM and homogeneous CT-HMM, about 25 min;
* `bash run_on_E.sh scripts/run_stage3_het.py` — heterogeneous CT-HMM, about 25 min.

Code:
* [phagekin/hmm.py](../phagekin/hmm.py) — inference engine;
* [phagekin/baselines.py](../phagekin/baselines.py) — baselines;
* [phagekin/metrics.py](../phagekin/metrics.py) — evaluation metrics.

## Models

| method | what it uses |
|---|---|
| threshold | the one-step maximum-likelihood state for each displacement, using the mobility ladder D_k = A/(k+δ) |
| rolling | a centred rolling mean of dr²/(4Δt), assigned to the nearest state on a log scale; window chosen on the training movies |
| rolling+median | the rolling result followed by a running median filter |
| standard HMM | stationary discrete-time chain with a free N×N transition matrix and a free variance per state; Δt ignored; Baum–Welch training |
| **physical CT-HMM** | see below |

Everything learned from labels (δ, the D₁ calibration factor and the baseline windows) comes **only from the other two labelled movies**. The kinetic and emission parameters of both HMMs are fitted to each movie by unsupervised EM.

### Physical CT-HMM
* **Transitions.** States k = 1…N. Bonds form at rate q(k→k+1) = u_b·(N−k) and break at rate q(k→k−1) = kloss·k. The value u_b = kon·c(t_b) is free in each of 12 movie-time bins, so c_up(t) comes directly out of the fit. Transition probabilities are P = exp(QΔt), computed for the actual frame gap. P includes the 1→0 leak, so a track that keeps going is evidence of survival.
* **Emissions.** The likelihood of each displacement depends on the states at both ends of the frame interval. It is Gaussian with per-axis variance v_ij = s·(D_i + D_j)Δt + 2σ², where D_k = A/(k+δ) is the Stage 2 law.
* **Per-particle mobility.** Each track has its own mobility multiplier s on a 5–7-point grid from 0.7 to 1.3, and the grid weights are learned for each movie. The movie-level value is **D_anchor = A·E[s]**.
* **First observation.** A strong but not deterministic prior: the particle arrives at a uniform time within the preceding frame interval with k = 1, and the prior on its state is that state evolved forward for the remaining time, with a 10⁻³ floor. Tracks already present at frame 0 get a flat prior.
* **End of a track.** A track that ends at the movie end is right-censored and contributes a factor of 1. A track that ends earlier contributes the probability of detaching before the next frame, 1 − Σ_j P_ij.
* **Fitting.** EM with exact expected jump counts and occupancy times, conditioned on the states at both ends of each interval and computed with Van Loan block exponentials. EM is accelerated with SQUAREM, and the mobility components are stacked into the batch dimension, which gives 3× the cost of the homogeneous model instead of about 7×.
* **Outputs.** Forward–backward posterior state probabilities, the per-frame most probable state (MAP), and Viterbi paths.

## Engine validation (simulated movies)

| check | result |
|---|---|
| Feeding the true labels into the CT-MLE machinery (Van Loan statistics) | kon 0.01522 and kloss 0.01216, against true values of 0.015 and 0.012 |
| EM run to convergence, homogeneous simulation | kon 0.01499 and kloss 0.01200 recovered; A 2 % low |
| Stacked heterogeneous E-step with one component, compared with the homogeneous E-step | identical log-likelihood; W and Sn agree to 10⁻¹² |
| Accuracy at the true parameters compared with EM | N = 6: 0.544 vs 0.543. N = 18: 0.370 vs 0.367. **EM reaches the information limit.** |
| Simulation with ±25 % variation in D: homogeneous model compared with the heterogeneous model | kon 0.0124 vs **0.0167** (true 0.0168); kloss 0.0102 vs **0.0129** (true 0.0135); accuracy 0.456 vs **0.518** |

## Results on held-out labelled movies

| method | 8PXAOX (C09) | BWPU3Z (C12) | 9HV39E (C06) |
|---|---|---|---|
| threshold | 0.156 | 0.183 | 0.170 |
| rolling | 0.419 | 0.462 | 0.483 |
| rolling+median | 0.433 | 0.466 | 0.494 |
| standard HMM (MAP) | 0.421 | 0.492 | 0.480 |
| old pipeline v6 | 0.402 | 0.376 | 0.479 |
| CT-HMM homogeneous (MAP) | 0.455 | 0.476 | 0.545 |
| **CT-HMM heterogeneous (MAP)** | **0.505** | **0.586** | **0.578** |
| CT-HMM heterogeneous (Viterbi) | 0.442 | 0.485 | 0.511 |

The table reports frame-level exact accuracy. The mean absolute error of the heterogeneous CT-HMM is 0.43–0.55, against 0.61–0.80 for the old pipeline.

* **Use the per-frame MAP state, not the Viterbi path, for frame-level scoring.** The Viterbi path is the single most probable *path*, which smooths over short excursions, and it scores 6–10 points lower.
* **The heterogeneous model also fixes the rates.** On real data its kon and kloss agree with the exact continuous-time MLE from the true labels within 0–7 %. The homogeneous model was 12–29 % low.
* **It also removes the spurious c(t) decline.** In BWPU3Z the homogeneous model produced a fall to 0.77, while the het model gives 0.95 and the labels 0.96.
* **With δ left free, the heterogeneous model returns 0.27, 0.20 and 0.21**, against 0.26, 0.22 and 0.24 from the Stage 2 truth labels. The homogeneous model gave 0.12–0.16.

## Key discovery in this stage: per-particle mobility heterogeneity

The homogeneous CT-HMM passed every check on simulated data but gave rates 12–29 % too low on real data, plus an artificial decline in kon·c(t). A direct test with the true labels found the cause:
* in long runs of constant k, the per-segment mobility scatters beyond pure sampling noise with **CV ≈ 0.14** in all three movies;
* two segments from the same track are correlated (**r ≈ 0.45**), so the scatter is a persistent property of each particle.

The simulator reproduces this signature when each particle's D varies by about ±20–25 %. The README's statement that "each particle draws its own rates (±20 %)" evidently applies to mobility as well. A model with one shared D reads a fast particle as a lower k and a slow one as a higher k. That suppresses the transitions it detects and makes kon·c(t) appear to fall as particles accumulate in high-k states. Modelling a per-track mobility multiplier removes all three symptoms.

## Failure modes and caveats

* **Exact accuracy is limited by the information in the data, not by the method.** Neighbouring states at high k differ by only about 20 % in D, so about 50–58 % exact accuracy is close to the ceiling at Δt = 1 s.
* **σ_loc is weakly identifiable at Δt = 1 s.** Estimates range from 0.02 to 0.06 µm, and the bond-state results are insensitive to it.
* **c(t) for 8PXAOX still ends at 0.79 against 0.88 from the labels.** Some residual coupling between estimated states and time remains in this high-turnover movie. Stage 6 compares c_up with the independent arrival-based curve.
* **N = 18 can only be checked by simulation.** The information ceiling there is lower (about 37 %).
* **Kinetic rates show a small residual bias:** kloss about 4 % low in simulation, kon unbiased.

## Verdict

**Stage 3 passes.** The baselines, standard HMM and physical CT-HMM are implemented. The CT-HMM:
* handles real Δt, missing frames, right-censoring and detachment;
* produces both Viterbi paths and posterior state probabilities;
* reaches the simulation accuracy ceiling;
* improves exact accuracy over the best baseline by 7–10 points on held-out movies, and over the old pipeline by 10–21 points;
* gives rate estimates on real data that agree with the label-derived truth.
