# Stage 4 — Leave-one-movie-out evaluation

Code: `scripts/run_stage4.py` (parts A/B/C) · Results: `results/stage4/` · Figures: `figures/stage4/s4_*.png`

All numbers are **model-recovery results on a synthetic/semi-synthetic dataset**, not biological measurements.

## A. Held-out bond-state accuracy (3 labelled movies, LOMO)

Each movie's δ, the first-step calibration and the baseline windows come from the *other two* movies. The CT-HMM sees no labels at all; it fits itself per movie by EM.

| method | exact | MAE | within ±1 | macro-F1 | gain F1 (±3 fr) | loss F1 | NLL | ECE |
|---|---|---|---|---|---|---|---|---|
| threshold | 0.170 | 1.71 | 0.48 | 0.18 | 0.16 | 0.15 | – | – |
| rolling | 0.455 | 0.64 | 0.91 | 0.47 | 0.22 | 0.22 | – | – |
| rolling + median | 0.465 | 0.63 | 0.92 | 0.48 | 0.21 | 0.21 | – | – |
| standard HMM (MAP) | 0.466 | 0.63 | 0.91 | 0.49 | 0.24 | 0.21 | 1.30 | 0.162 |
| CT-HMM homogeneous (MAP) | 0.492 | 0.58 | 0.94 | 0.50 | 0.25 | 0.24 | 1.26 | 0.145 |
| **CT-HMM heterogeneous (MAP)** | **0.558** | **0.48** | **0.97** | **0.56** | **0.28** | **0.26** | **0.99** | **0.016** |
| CT-HMM heterogeneous (Viterbi) | 0.480 | 0.59 | 0.93 | 0.45 | 0.15 | 0.13 | – | – |
| old pipeline v6 | 0.418 | 0.72 | 0.87 | 0.44 | 0.14 | 0.11 | – | – |

- **The heterogeneous CT-HMM wins on every metric except event precision.** Viterbi paths are more precise for events (about 0.53) but miss most of them.
- **Its posteriors are calibrated** (ECE 0.016; see the reliability plot in `s4_events_calibration.png`). The homogeneous models are over-confident (ECE about 0.15). This is what licenses using soft posterior counts in Stages 5–7.
- **Accuracy is flat across movie time** (0.56 / 0.56 / 0.56 by 20-minute block), while the homogeneous CT-HMM drifts. So no time-dependent bias is left that could fake c(t) depletion.
- **Accuracy falls with track length** (0.81 for tracks under 50 positions, 0.55 for tracks over 1000). Short tracks sit mostly at k ≤ 2, where the levels are well separated.
- **By true k,** accuracy is ≥ 0.57 for k ≤ 4 and drops to 0.30 at k = 6. D_5/D_6 = 1.19 gives little contrast against localisation noise and mobility heterogeneity. Errors are almost entirely ±1 (within ±1 = 0.97).
- **Event detection is intrinsically limited.** Recall is about 0.2 for every method. Gaps between transitions are mostly 1–3 frames at k ≥ 3, and those flickers cannot be resolved from a few displacements. This is a property of the data and not something the model can fix. It is why the rates are estimated from expected counts, not from detected events.

## B. Kinetic parameters on the three truth-kinetics movies

These are blind fits: no labels are used and N = 6 is known.

| movie | D_anchor true → fit | kon true → fit | kloss = koff + kdig true → fit |
|---|---|---|---|
| SAUJ7P | 0.668 → 0.685 | 0.0169 → 0.0162 | 0.0205 → 0.0186 |
| FZKVZK | 0.608 → 0.635 | 0.0065 → 0.0072 | 0.0038 → 0.0038 |
| X6BIQ3 | 0.401 → 0.416 | 0.0082 → 0.0082 | 0.0110 → 0.0103 |

- |log10 error| ≤ 0.019 for D_anchor, ≤ 0.046 for kon and ≤ 0.041 for kloss. Those are 4.5%, 11% and 10% respectively.
- Splitting kloss into koff and kdig is deferred to Stage 7 (mass balance).

## C. Simulated regimes (simulator from `phagekin/simulate.py`, ±25% particle-D heterogeneity)

| regime | threshold | rolling + median | standard HMM | **CT-HMM heterogeneous** |
|---|---|---|---|---|
| reference (dt = 1, N = 6, σ = 0.03) | 0.148 | 0.459 | 0.455 | **0.545** |
| dt = 0.2 s | 0.157 | 0.508 | 0.539 | **0.684** |
| dt = 5 s | 0.145 | 0.291 | 0.334 | **0.429** |
| high noise σ = 0.06 | 0.148 | 0.454 | 0.447 | **0.545** |
| N = 18 | 0.075 | 0.320 | 0.313 | **0.367** |

The ranking is the same in every regime. Accuracy is set by the information per frame (dt) and the spacing of levels (N), not by noise at this σ.

## Pass/fail

**PASS.**
- The physical model beats all baselines on held-out movies.
- Its probabilities are calibrated.
- Kinetic rates on the truth movies are within about 10%.

## Failure modes and caveats

1. **Only three labelled movies,** all from the same condition family (N = 6, dt = 1). The N = 18 and dt ≠ 1 performance rests on simulation, so it is only as good as the simulator's fidelity.
2. **kon from the first time bins is biased in simulation** (reference: fit 0.0144 vs true 0.012; dt = 0.2: 0.017). The same estimate was accurate on the real truth movies. The likely cause is the arrival/prior coupling in the first frames. Stage 7 replaces it with the joint mass-balance kon, which is re-checked in the Stage 8 recovery study.
3. **σ is not identifiable at the extremes.** For N = 18, σ̂ collapses to 0.001 (true 0.03). For dt = 5, it inflates to 0.13. In both cases D_k·dt dominates 2σ², so σ trades off against A. D_anchor and the rates were still recovered, but per-frame posteriors in those regimes are less reliable.
4. **Events within ±3 frames are a low ceiling for every method.** Event-level metrics should not be used to rank models on these data.
