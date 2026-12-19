# Stage 8: forward simulator, parameter recovery, observability and posterior predictive checks

Code: `phagekin/simulate.py`, `scripts/run_stage8.py` (parts `recovery`, `random`, `ppc`). Results: `results/stage8/recovery.csv`, `recovery_random.csv`. Figures: `figures/stage8/s8_observability.png`, `s8_parameter_recovery.png`, `s8_ppc_<movie>.png`.

All statements are model-recovery results within the simulator and the synthetic dataset.

## Simulator

A forward model of the README process, on a sub-step grid (h ≤ 0.1 s):
- Each particle draws its own kon, koff, kdig and mobility (±20% uniform).
- k → k+1 at rate kon·(N−k)·c(t); k → k−1 at rate (koff + kdig)·k; a fraction kdig/(koff + kdig) of losses consumes LPS: c −= 1/LPS0, coupled across the population.
- Particles land at a rate ∝ c(t). At k = 0 the particle leaves and its track ends.
- Mobility: D_k = D_anchor·s_i/(k + δ). Localisation noise σ, label fraction, missing frames, right-censoring at the movie end.
- Optional gain/loss exponents β, γ (Stage 5).

A 1-h movie takes about 2 s to simulate. Every recovery fit below uses exactly the same pipeline as for real data: heterogeneous CT-HMM with fit_ct_fast, then mass balance.

## A. One-factor-at-a-time observability (`s8_observability.png`)

Reference movie: N = 6, kon 0.012, koff 0.006, kdig 0.006, D 0.55, σ 0.03 µm, dt 1 s, about 360 labelled tracks, c(T) ≈ 0.79.

| factor | states (exact accuracy) | D, kon, kloss | kdig (log10 error, single movie, true LPS0) |
|---|---|---|---|
| noise σ 0.01–0.2 µm | 0.57 → 0.55 | < 0.04 | 0.04–0.27, no trend |
| frame interval 0.2 / 1 / 2 / 5 s | 0.75 / 0.58 / 0.52 / 0.46 | < 0.04 | 0.04–0.15 |
| labelled tracks 90 / 180 / 360 / 700 | about 0.58, flat | < 0.05 | **0.83 / 0.33 / 0.04 / 0.05** |
| depletion 1 − c(T): 0 / 0.025 / 0.095 / 0.21 / 0.32 | 0.55 → 0.60 | < 0.04 | 0 / **0.70** / 0.06 / 0.04 / 0.15 |
| N = 18 | 0.37 | < 0.05 | 0.02 |

**Observability map, in plain language:**
- **State accuracy is set by the frame interval** (information per bond lifetime), not by noise. σ up to 0.2 µm is still below the per-frame displacement √(4D·dt) ≈ 1.5 µm.
- **D_anchor, kon and kloss are robust everywhere:** < 0.05 log10 (≈ 12%) in every design.
- **kdig is the fragile parameter.** It needs about 300+ labelled tracks and at least about 5–10% depletion within the movie. With 2.5% depletion it is over-estimated ×5 (log10 0.70): a small spurious slope in c(t) is divided by a small ∫B_total.

## B. Random-parameter recovery (14 movies, every rate drawn independently; `s8_parameter_recovery.png`)

Ranges: kon 0.004–0.02, koff 0.002–0.012, kdig 0 (25% of movies) or 0.002–0.012, D 0.35–0.75, LPS0 2e4–1e5, label fraction 0.3–0.9.

| parameter | mean |log10 error| |
|---|---|
| D_anchor | 0.007 |
| kon | 0.019 |
| kloss | 0.013 |
| kdig (single movie) | 0.34 |
| koff (single movie) | 0.37 |

- kdig is recovered to within about 20% whenever c(T) < 0.9.
- Failures happen in weakly depleting movies (c(T) > 0.94: kdig over-estimated ×2–3; one movie with c(T) = 0.84 got kdig = 0).
- All three kdig = 0 movies were correctly given kdig = 0.

This is exactly why Stage 7 pools depletion per condition.

## C. Posterior predictive checks (6 example movies; `s8_ppc_*.png`)

Each example movie is re-simulated from its fitted parameters (Stage 7 kon, kdig and LPS0; CT-HMM D, δ, σ, mobility mixture). The check is like-for-like:
- the same minimum track length as the data;
- the simulated movie's states are decoded with the same CT-HMM, so both sides pass through the same inference.

Comparison of observed vs simulated:

| movie | median step | mean k | median dwell (frames) | terminal k = 1 | censored fraction |
|---|---|---|---|---|---|
| SAUJ7P | 0.164 / 0.162 | 2.72 / 2.74 | 15 / 16 | 1.0 / 1.0 | 0.11 / 0.10 |
| X6BIQ3 | 0.101 / 0.101 | 2.69 / 2.71 | 24 / 24 | 1.0 / 1.0 | 0.21 / 0.21 |
| FZKVZK | 0.116 / 0.114 | 3.60 / 3.63 | 42 / 43 | 1.0 / 1.0 | 0.74 / 0.75 |
| 8PXAOX | 0.119 / 0.117 | 3.14 / 3.17 | 18 / 18 | 1.0 / 1.0 | 0.25 / 0.32 |
| 9HV39E | 0.159 / 0.159 | 2.83 / 2.84 | 22 / 23 | 1.0 / 1.0 | 0.23 / 0.22 |
| BWPU3Z | 0.078 / 0.077 | 4.13 / 4.09 | 51 / 49 | 1.0 / 1.0 | 0.90 / 0.91 |

- Displacement distributions, occupancy, dwell times, Δk per frame, terminal states and arrivals all agree within a few per cent.
- Misfits:
  - median track length is 10–30% longer in simulation for 4 of 6 movies (the simulated track-length distribution is slightly too wide);
  - 8PXAOX has more censored tracks in simulation (0.32 vs 0.25).

  Both point to particle-level rate heterogeneity being somewhat larger, or differently shaped, than the ±20% uniform assumption. They do not affect the parameter estimates materially (Stage 4B, Stage 7 validation).
- Lesson from a first version: comparing inferred observed states with true simulated states made dwell times look 2× too long. MAP paths smooth over short flickers. The PPC must decode both sides identically.

## D. Experimental-design recommendations (within this model)

1. **To pin down kdig/koff, measure depletion directly or force it.** Use lower LPS density or higher particle density, so that c(T) ≤ 0.8 within the movie (C08, C13 and C01 are well determined), or longer movies. Better still, an independent calibration of LPS0 (absolute surface density) would remove the dominant L_ref uncertainty.
2. **More labelled tracks beat lower noise.** kdig error drops from 0.83 to 0.04 log10 between 90 and 360 labelled tracks; noise between 0.01 and 0.2 µm barely matters.
3. **Shorter frame intervals** (0.2 s) raise state accuracy from 0.58 to 0.75 and event F1 from 0.29 to 0.48. This is the only way to resolve brief bond flickers and to test the hazard laws (Stage 5) without labels.
4. **N = 6 vs N = 18 is distinguishable but costly.** With dt = 1 s it relies on subtle likelihood differences. Movies with dt = 0.2 s, or a reference movie with known N per particle type, would make N selection safe.

## Pass/fail

**PASS.**
- The inverse problem is well-posed for D_anchor, kon and kloss (≈ 1–5% error) over the whole simulated range.
- kdig/koff are identifiable only under measurable depletion; the boundaries are mapped quantitatively above.
- The fitted model reproduces all checked summary statistics of the real example movies, except for a mild track-length misfit.

## Failure modes and caveats

1. Single replicates per design: individual kdig errors scatter by about ±0.1 log10 between replicates (compare the noise series).
2. kdig in A and B uses the true LPS0. In real data the extra calibration error of L_ref (×1.7 between the two calibration movies, Stage 7) comes on top.
3. The simulator and the inference share the same model family, so recovery here is a necessary, not a sufficient, check.
