# Independent audit · Heat-history release and matched AFM repeats

**The fixed-gap comparison passed. The stronger adaptive comparison failed.** Both supplied SHA-256 roots and their nested manifests matched. The audit independently reproduced the signed results from recorded episodes and setup summaries, with no new apparatus draws, retuning or trial execution.

| Policy | Mean additional wait | Early /768 | One-sided 95% upper risk | Valid pairs/h |
|---|---:|---:|---:|---:|
| Setup maximum (414 s) | 414.00 s | 4 | 1.188% | 3.372 |
| Command bound H | 325.60 s | 0 | 0.389% | 3.697 |
| NE with baseline | 304.08 s | 0 | 0.389% | 3.780 |
| HF, four sensors with carry, or four current readings | 303.12 s | 0 | 0.389% | 3.784 |
| Empirical NE or maximum corner | 292.54 s | 1 | 0.616% | 3.822 |
| Privileged known-state release | 281.66 s | 0 | 0.389% | 3.872 |

HF saved **110.88 s** [106.87, 115.03] versus the setup maximum. That fixed policy itself missed the 1% upper-risk screen. The two fastest risk-qualified empirical policies tied on every release and beat HF by **10.58 s** [10.52, 10.64]. Case 469 accounts for their sole miss. The empirical trigger at 368 s gave 1.003562285 nm. The oracle required 369 s. HF waited 380 s and gave 0.918871218 nm. A single missed case does not establish a population-risk difference.

The command bound improved **none** of the 768 four-sensor decisions. The carried and current-only four-channel rules also tied on all 768. NE alone with its baseline gave up 0.97 s [0.94, 1.00] on average. In a command-only comparison, the setup-scaled nominal model averaged 307.35 s with zero observed violations, faster than H. The unscaled nominal prediction released 362 cases early. These findings distinguish an assumed-model guarantee from the fastest observed ordering.

## What was verified

- **Geometry, history and clock.** Rebuilt the 40-node network from its edges and six thermal load vectors, solved the generalized symmetric eigenproblem, integrated the actual recorded piecewise-linear histories and reconstructed the lagged readings by explicit geometric summation. The carried 1 Hz readings share a fixed additive offset with the initial equilibrium sample, so subtracting it cancels that offset. The current-only NE control instead adds the 3 mK allowance once after removing the known output bias. All first-crossing times were reproduced without using future observations to choose a crossing.
- **Certificate and scores.** Recomputed the nominal and robust NE gains as 49.3926568967 and 54.8646962567 nm/K. For every rate bin, nonnegative input makes the lower endpoint an upper bound on the decay kernel. The upper endpoint bounds the forcing prefactor. Absolute modal source and load bounds and the triangle inequality then give H. All 768 actual and nominal trajectories satisfied the decreasing-norm sign test from the first exposure. All 12,288 scored waits and peaks agreed, with maximum absolute peak discrepancy below 4.88 × 10⁻¹² nm. No attempt overflowed.
- **Independent pixel check.** In physical node coordinates, a 42-dimensional matrix exponential propagated each affine forcing segment. Separate row and column propagators then evaluated the 16,384 XYZ vectors at the original pixel times. Across 50 episode/wait pairs, including the two oracle boundary ticks for each of the first 16 episodes and the observed fixed/empirical failures, every maximum was at the first exposure. Worst disagreement with the independent modal peak was 1.37 × 10⁻¹³ nm or less.
- **Paired cycles.** Both 3,601-wait trajectories and all 72 recorded decisions were checked. Direct node-space reconstruction of the retained XYZ difference fields agreed within 3.83 × 10⁻¹² nm per component. At 1 nm, the minimum extra waits were A 259 s and B 329 s for one repeat, A 262 s and B 331 s for indefinitely repeated identical cycles. Their existing ambient tails were already charged.
- **Calibration and risk.** All three learned cutoffs equal the representable value immediately below the minimum recorded unsafe signal over 512 setup summaries. The empirical NE and max-corner thresholds both equal 0.02003600016428899 K. Individual setup histories are absent from the sealed bundle, so the underlying setup minima cannot be independently reconstructed without regenerating data. The code separates setup indices 0–511 from recorded evaluation indices 512–1279. For each prespecified empirical-minimum rule, an early release requires a fresh strict record-low unsafe score. Under exchangeability this has marginal probability at most 1/513 over setup and the new episode. This does not bound arbitrary histories, missing releases or a selected winner.
- **Inference.** Recomputed all reported per-policy totals, exact binomial bounds, throughput including the preceding duration and 256 s follow-up, and the original 10,000 paired resamples from their signed seed. The eligible adaptive roster was determined once from test-screened risk and the fastest eligible policy was reselected within each resample. The resulting intervals do not account for new calibration sets or uncertainty about membership in the risk-qualified roster.

All numerical comparisons use floating-point arithmetic. No stochastic assessment beyond the original signed resampling bank, physical apparatus, height-map reanalysis or claim of hardware safety is included.

Audit source · Machine-readable checks and 50 raster peaks · Heater protocol · Heater comparisons · Cycle decisions
