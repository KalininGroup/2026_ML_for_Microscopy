# Stage 5: bond-gain and bond-loss laws

Code: `scripts/run_stage5.py` (parts `truth`, `sens`, `realexp`); generalised CT-HMM in `phagekin/hmm.py` (`CTParams.beta`, `gamma`, `fit_exponents`); counting and Poisson fits in `phagekin/hazards.py`. Results: `results/stage5/`. Figure: `figures/stage5/s5_hazards_truth.png`.

All statements are model-recovery results on a synthetic or semi-synthetic dataset.

## Question

Are the per-particle hazards linear in the number of free sites and of bonds, as written in the dataset model?

- Gain: λ_gain(k) = kon·(N−k)^β·c(t)
- Loss: λ_loss(k) = kloss·k^γ

The null hypothesis is β = γ = 1. Alternatives would be cooperative (β, γ > 1) or anti-cooperative / saturating (β, γ < 1) binding.

## 1. Ground-truth labels (3 labelled movies)

Method:
- Hazards are counted from frame-sampled true states. Multi-step jumps are split into unit steps. Each detachment (a track ending before the movie end) adds k_last unit losses.
- Fits are Poisson regressions with log-exposure offsets. The gain law uses t < 20 min, where c ≈ 1. The loss law uses all data.
- Confidence intervals come from a trajectory bootstrap (300 resamples).

| movie | β [95% CI] | γ [95% CI] | LRT β = 1 | LRT γ = 1 |
|---|---|---|---|---|
| 8PXAOX | 0.87 [0.74, 0.97] | 0.94 [0.89, 0.99] | 8.6 | 6.8 |
| BWPU3Z | 0.89 [0.77, 1.06] | 0.95 [0.84, 1.07] | 2.4 | 0.8 |
| 9HV39E | 0.94 [0.80, 1.09] | 0.98 [0.94, 1.03] | 1.2 | 0.4 |

**Null simulations.** True β = γ = 1, but every particle draws its own rates ±20% (as stated in the README):

| simulation | mean β | mean γ |
|---|---|---|
| homogeneous, dt = 1 s | 1.01 ± 0.08 | 1.01 |
| ±20% heterogeneity, dt = 1 s | 0.97 ± 0.05 | 0.96 |
| ±20% heterogeneity, dt = 5 s | 0.94 ± 0.05 | 0.97 |

- Heterogeneity alone pulls both exponents a few per cent below 1. Particles with high koff leave early, so the high-k states are over-represented by particles with low koff (selection, or survivor bias).
- The truth-label exponents (0.87–0.98) lie in this range, or slightly below it for 8PXAOX.

**Conclusion:** the linear laws are consistent with the labelled data, once the particle heterogeneity that the dataset itself specifies is accounted for. No cooperativity is needed.

**Counting pitfall, fixed:** without the detachment losses, γ ≈ 1.2 even in null simulations.

## 2. Can the exponents be measured without labels?

### 2a. One EM step from the null fit: does not work

Poisson fits to the CT-HMM expected counts under the β = γ = 1 fit return β̂ ≈ 0.93–1.02 whatever the planted value (0.7 → 0.93, 1.3 → 1.02). The posterior counts are dominated by the transition prior of the null model.

These results are kept only as a documented negative result (`sensitivity_onestep.csv`).

### 2b. Full EM with free (β, γ): sensitive in simulation, unreliable on real movies

The CT-HMM generator was generalised to u·(N−k)^β and kloss·k^γ. EM updates (u_b, β) and (kloss, γ) exactly from per-state expected counts. The null and the free model are fitted on the same 120k-row subsample.

| planted (simulation) | β̂ | γ̂ | LRT (2 df; 5% cut-off 5.99) |
|---|---|---|---|
| β = γ = 1 | 1.10 | 0.93 | 0.8 |
| β = 0.7 | 0.80 | 0.90 | 8.1 |
| β = 1.3 | 1.45 | 0.97 | 8.4 |
| γ = 0.7 | 1.08 | 1.06 | 5.2 |
| γ = 1.3 | 1.17 | 1.08 | 4.2 |

- **β:** departures are detected, with correct sign and roughly correct size.
- **γ:** departures produce a likelihood gain, but it is attributed partly to β. γ is weakly identifiable from hidden states.

On real movies, compared against the truth labels:

| movie | label-free β̂ | label-free γ̂ | LRT | truth-label β |
|---|---|---|---|---|
| 8PXAOX | 1.04 | 0.99 | 0.4 | 0.87 |
| BWPU3Z | **1.61** | 0.97 | **15.0** | 0.89 [0.77, 1.06] |
| 9HV39E | 0.89 | 0.94 | 5.3 | 0.94 |
| SAUJ7P | 0.79 | 1.01 | 3.2 | (no labels) |

**BWPU3Z is a false positive.** Without labels the test "detects" strong cooperativity (β = 1.6), which the labels clearly refute. The label-free exponent test therefore has an inflated type-I error on real movies. The likely causes are:
- the trade-off between β, the per-particle rate heterogeneity and the mobility mixture;
- the few gain events in a slow condition (C12: kon ≈ 0.006, kloss ≈ 0.003).

## Verdict

- **Gain/loss laws: PASS on labels.** β and γ are consistent with 1 after accounting for heterogeneity selection. All later stages keep the linear laws.
- **Label-free test of the laws: FAIL (documented).** Neither the one-step nor the full-EM exponent estimate is trustworthy enough to claim a departure from linearity on unlabelled movies. Departures in γ are particularly hard to see.
- **Experimental-design implication (see Stage 8):** testing the hazard laws needs either labelled states, or much shorter frame intervals and more events per state than these movies provide.

## Failure modes and caveats

1. Only three labelled movies, all N = 6 and dt = 1 s. The laws are untested for N = 18.
2. In simulation, heterogeneity-induced bias of about 3–6% in the exponents is comparable to the bootstrap CI width. Small real departures (|β − 1| < 0.1) cannot be distinguished from selection effects.
3. The full-EM test uses a 120k-row subsample per movie. The real-movie run covered the 4 movies above (the other example and per-condition movies were deprioritised in favour of the submission fits).
