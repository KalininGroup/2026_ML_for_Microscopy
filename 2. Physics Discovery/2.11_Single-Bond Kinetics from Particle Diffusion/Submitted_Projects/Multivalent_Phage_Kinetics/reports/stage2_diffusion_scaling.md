# Stage 2 — Physical Discovery 1: multibond diffusion scaling

Reproduce: `python scripts/run_stage2.py --boot 1000 --nsim 3` (≈2.5 min).
Code: [phagekin/msd.py](../phagekin/msd.py) (state-conditioned MSD, bootstrap, mobility laws) and
[phagekin/simulate.py](../phagekin/simulate.py) (forward simulator).
Outputs: `results/stage2/` and `figures/stage2/`.

## Method

* **State-conditioned MSD.** Squared displacements MSD_k(τ) are computed for lags τ = 1…20 frames, using only pairs of positions that lie in the same track **and** the same run of constant true k. No lag window crosses a labelled transition, which corrects a bias in the earlier `src/stage2_diffusion_scaling.py`. Lags are actual frame differences, so gaps in a track are handled exactly.
* **Per-state fits.** MSD_k(τ) = 4D_kτ + C_k is fitted by weighted least squares over lags 1–8. The weights use the variance of an exponentially distributed squared displacement, inflated because overlapping windows are correlated. Changing the fit window to 1–3 or 1–15 frames moves D_k by less than 1 %.
* **Uncertainty.** 1000 bootstrap resamples of **whole trajectories** per movie. The bootstrap covariance of the six D_k values is used in generalised least-squares fits of the mobility laws.
* **Mobility laws compared**, all as special cases of D_k = D₀ + A(k+δ)^(−α):
  * A/k (the official 1/k law);
  * D₀ + A/k (1/k plus a mobility floor);
  * A·k^(−α) (power law);
  * D₀ + A·k^(−α) (the generalised law in the brief);
  * A/(k+δ) (additive friction).
* **Paired within-track ratios D_k/D_{k+1}.** Each ratio uses only tracks that contribute at least 30 steps in both states. Because each particle is compared with itself, particle-to-particle variation in mobility cannot affect the ratio.
* **Null and alternative simulations.** The same estimator is applied to simulated movies built to match each labelled movie: the same label-derived rates, the same number of tracks, σ_loc = 0.03 µm, 3 % missing frames, ±20 % per-particle variation in both rates and D, and transitions resolved at 0.1 s. The null scenario uses exact 1/k; the alternative uses A/(k+δ̂).

## Results

### MSD curves are linear and the intercepts are essentially zero

MSD_k(τ)/(4τ) is flat from τ = 1 to 20 s for every k (`s2_msd_and_Dk.png`), so there is no sign of confinement or wobble at short lags. The fitted intercepts C_k are mostly within ±0.01 µm² and their 95 % bootstrap intervals include 0, as expected from σ²_eff ≈ 10⁻³ µm² (Stage 1). One exception is k = 1 in 9HV39E (C₁ = 0.06 [0.02, 0.10]); its long-lag points come only from rare long k = 1 runs. Excluding positions within 3 frames of a transition does not change D_k, so there is no jump or relaxation tied to bond changes.

### The 1/k law is rejected; additive friction describes the data

| model | pooled χ² / dof | AIC | shape parameter (pooled) |
|---|---|---|---|
| A/k | 293.8 / 15 | 299.8 | – |
| D₀ + A/k | 98.2 / 12 | 110.2 | – |
| A·k^(−α) | 42.0 / 14 | 50.0 | α = 0.904 |
| D₀ + A·k^(−α) | 11.4 / 11 | 25.4 | α = 0.78, with an unphysical D₀ < 0 |
| **A/(k+δ)** | **12.5 / 14** | **20.5** | **δ = 0.239** |

Per-movie estimates with 95 % bootstrap confidence intervals:

| movie | condition | particle | α (power law) | δ (additive friction) | A (µm²/s) | D₁ (µm²/s) |
|---|---|---|---|---|---|---|
| 8PXAOX | C09 | 9NA | 0.901 [0.879, 0.922] | 0.259 [0.204, 0.320] | 0.574 | 0.454 |
| BWPU3Z | C12 | 9NA | 0.917 [0.895, 0.940] | 0.217 [0.156, 0.286] | 0.484 | 0.397 |
| 9HV39E | C06 | P22 | 0.898 [0.881, 0.916] | 0.236 [0.191, 0.283] | 0.681 | 0.551 |

* **The test of α = 1 rejects it.** All three trajectory-bootstrap intervals for α exclude 1. Exact-1/k null simulations return α̂ = 0.995 ± 0.008 and δ̂ = 0.013 ± 0.021, so the estimator is essentially unbiased. Neither localisation noise, nor transitions inside a frame, nor 3 % missing frames, nor ±20 % particle variation produces the observed deviation.
* **The estimator recovers a planted δ.** Simulations with δ = 0.237 return δ̂ = 0.248 ± 0.016, and they also reproduce the "apparent" α ≈ 0.90 seen in the real data.
* **The paired ratios match 1/(k+δ) step by step** (`s2_paired_ratios.png`). Observed D₁/D₂ = 1.80, 1.78 and 1.82, against 1.80 predicted with δ = 0.24 and 2.00 under 1/k. The later ratios D₂/D₃ … D₅/D₆ also follow the additive-friction curve within error. The power law (dashed line) misses D₁/D₂, and the floor model D₀ + A/k cannot fit D₁/D₂ and D₂/D₃ at the same time. Since the paired ratios compare each particle with itself, **particle heterogeneity is ruled out** as the cause.
* **The data collapse** (`s2_data_collapse.png`). Rescaling by k leaves k ≥ 2 about 10–20 % above k = 1. Rescaling by (k + δ) collapses every state of all three movies onto the line slope = 4A to within about ±2 %.
* **The generalised law D₀ + A·k^(−α)** also fits by χ², but only with D₀ < 0 and α ≈ 0.78. The parameters trade off against each other and a negative floor has no physical meaning. AIC prefers the two-parameter A/(k+δ).
* **Increments within each state are Gaussian.** The kurtosis of dx is 3.03–3.10, consistent with roughly ±20 % per-particle variation in D (which would give 3 × (1 + CV²) ≈ 3.04). A Gaussian emission model is therefore appropriate.

### How this bears on D_anchor (the submitted parameter)

If D_k = A/(k+δ), the "mobility of one LPS anchor" is A, and a one-bond particle moves at D₁ = A/(1+δ) ≈ 0.81 A. An independent, label-free check uses the three movies with known parameters:
* the mean squared step over the first three steps of each track is 0.947 × the true D₁ in the labelled movies (0.944–0.949, very stable);
* in the kinetics movies the same statistic is 0.77–0.81 × the true D_anchor.

So the true D_anchor ≈ 1.20 × D₁, close to 1 + δ = 1.24 from the paired ratios. Both lines of evidence say **D_anchor corresponds to A, not D₁**. The old pipeline effectively reported D₁, which is about 20 % low. This will be re-checked with the full hidden-state model on the kinetics movies in Stage 4.

### Comparisons across conditions

| comparison | status | result |
|---|---|---|
| P22 vs 9NA | done, with truth labels | δ = 0.236 (P22) vs 0.259 and 0.217 (9NA); the intervals overlap. No particle-type dependence is detected. |
| standard vs high noise | label-free floor only | The short-lag intercept of the pooled (all-state) MSD is 0.022 µm² for C05, against 0.003–0.011 for standard-noise conditions at dt = 1 s. This implies σ_high ≈ 0.06 µm versus ≈ 0.02–0.04 µm. |
| dt = 0.2 / 1 / 5 s | label-free floor only | The pooled intercept is inflated at dt = 5 s (0.06 µm²). Mixing states that switch within the lag window bends the pooled MSD downward, so **label-free intercepts are biased by state switching**, and σ_loc should be estimated inside the hidden-state model rather than from pooled MSDs. |
| N = 6 vs 18 | not testable yet | There are no labelled N = 18 movies. |

Testing α and δ for N = 18, high noise and dt = 0.2 / 5 s requires inferred states. This is deferred to Stage 4, where δ is estimated per movie inside the hidden-state model and the estimate is checked against simulations of each regime. Any such result will be labelled as model-based.

## Interpretation and alternative explanations

| candidate cause of the deviation from 1/k | evidence | verdict |
|---|---|---|
| localisation noise or a static noise floor | intercepts ≈ 0; a floor model fails the ratio pattern; null simulations with noise give α = 1 | ruled out |
| short-timescale wobble or confinement | MSD is linear from 1 to 20 s with no curvature | ruled out |
| too few frames to see brief state changes | null simulations with transitions inside frames give α = 1; excluding positions near transitions changes nothing | ruled out |
| state-classification error | ground-truth labels were used | not applicable here; it will matter once inferred states are used |
| particle heterogeneity | each-particle-with-itself ratios show the same deviation | ruled out |
| **extra friction from the particle body, ζ = kζ_anchor + ζ_particle with ζ_particle/ζ_anchor ≈ 0.24** | 2-parameter fit with χ²/dof = 0.9; collapse within ±2 %; matches the independent D_anchor calibration | **best supported** |

**Scope of the conclusion.** This dataset is synthetic or semi-synthetic, so the result is a *reconstruction of the generating mobility law*: the simulator appears to include a particle drag term equal to about a quarter of one anchor's drag. Physically this is plausible: a membrane-anchored capsid would feel both the drag of its lipid anchors and the drag of its own body in solution. However, this analysis alone does not show that real P22 or 9NA phages behave this way.

## Consequences for later stages

1. The emission model will use D_k = D_anchor/(k + δ). δ is shared, with a prior near 0.24, and can be refined per movie. The submitted D_anchor will be A.
2. Emissions can be Gaussian, with a small σ_loc estimated per movie (high-noise and dt = 0.2 s movies need it most).
3. Adjacent states at high k differ by only about 20 % in D. This is the fundamental limit on bond-state accuracy.

## Possible failure modes

* δ is estimated only from N = 6 movies. With N = 18 the high-k states are much closer together, so δ and D_anchor become more strongly correlated, and if the friction law differs there, the bias would be largest.
* The k = 1 and k = 6 states have the fewest pairs at long lags, and D₁ sets A/(1+δ). The bootstrap intervals include this uncertainty.

## Verdict

**Stage 2 passes.** Its validation criteria were:
* multi-lag fits with intercepts — done;
* trajectory-level bootstrap — done;
* a test of α = 1 — rejected, with the estimator shown to be unbiased by null simulations;
* a data collapse — the 1/k collapse fails; the 1/(k+δ) collapse succeeds;
* noise, undersampling and heterogeneity separated from a genuine deviation — done.

The comparisons across N, noise and frame interval remain open until inferred states are available.
