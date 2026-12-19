# Phase 4 numerical supplement

Read with the [report and data credits](../../../notes/phase4/report.md), [locked methods](../../../notes/phase4/methods.md) and [run ledger](../../../notes/phase4/log.md). These are derived summaries of four STM maps and two simulation sources. No measurement is an independent replicate merely because it contributes multiple gates, signs or processing choices.

## Control draws from the synthetic training population

Each cell gives the minimum, median and maximum. P is the registered profiled matcher. The PCA residual is in standardized feature units. Loss and correlations are dimensionless. The root mean square (RMS) difference uses spectra with unit column mean. The [aggregate record](provenance.json) also gives 5th and 95th percentiles. The draws provide context for model shift. They cannot calibrate real errors.

| Level | P exact | P ρ | Gate variation ρ | RMS | A3 loss | A4 PCA residual |
| --- | --- | --- | --- | --- | --- | --- |
| easy | 20/20 | 0.910 / 0.980 / 0.997 | 0.896 / 0.977 / 0.997 | 0.103 / 0.365 / 0.788 | 0.038 / 0.389 / 1.332 | 0.079 / 0.115 / 0.219 |
| medium | 18/20 | 0.887 / 0.952 / 0.999 | 0.875 / 0.945 / 0.999 | 0.116 / 0.608 / 0.925 | 0.063 / 0.474 / 1.351 | 0.065 / 0.132 / 0.284 |
| hard | 12/20 | 0.793 / 0.870 / 0.997 | 0.788 / 0.854 / 0.997 | 0.132 / 0.903 / 1.491 | 0.264 / 1.148 / 2.012 | 0.076 / 0.147 / 0.437 |
| overall | 50/60 | 0.793 / 0.938 / 0.999 | 0.788 / 0.930 / 0.999 | 0.103 / 0.637 / 1.491 | 0.038 / 0.545 / 2.012 | 0.065 / 0.118 / 0.437 |

## What drives the correlations

The same 73 energies enter each gate column. Gate variation subtracts the gate average at each energy from each image. Static ρ uses the measured gate average itself, repeated over gate. It describes background shape in sample. It is unavailable as an independent prediction. Counts give the number of triples within 0.01 and 0.03 of P out of 86, without statistical coverage.

| Scan | Gates | P ρ | Gate variation ρ | Static ρ | RMS | Gap to second | Counts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wong low | 49 | 0.1436 | 0.2108 | 0.3750 | 1.4347 | 0.00274 | 10 / 23 |
| Wong high | 178 | 0.2187 | 0.2393 | 0.6638 | 1.2697 | 0.00715 | 3 / 14 |
| Oh | 241 | 0.0648 | 0.1012 | 0.3894 | 1.4918 | 0.00094 | 5 / 22 |
| Choi | 241 | 0.1551 | 0.1658 | 0.7521 | 1.4609 | 0.00065 | 4 / 9 |

Energy bands are in meV, using absolute bias. Each entry sums the globally normalized inner product within a band. The three columns add to ρ before rounding. The last three columns subtract the runner-up's contributions at its own calibration.

| Scan | ≤5 | (5, 20] | (20, 36] | Δ ≤5 | Δ (5, 20] | Δ (20, 36] |
| --- | --- | --- | --- | --- | --- | --- |
| Wong low | −0.0337 | 0.0978 | 0.0795 | 0.0050 | 0.0250 | −0.0273 |
| Wong high | −0.0104 | 0.1223 | 0.1067 | −0.0001 | 0.0061 | 0.0012 |
| Oh | −0.0884 | 0.0173 | 0.1359 | −0.0126 | 0.0094 | 0.0042 |
| Choi | −0.0401 | 0.0916 | 0.1036 | −0.0027 | 0.0021 | 0.0012 |

## Registered changes to the fit

All values are Pearson correlations. Only the nominal and affine versions nest in P at unchanged support and smoothing. Scaling the gate also changes which columns enter. For transfer, carry both the material and the gate law to the opposite side, excluding zero. The high-resolution scan has too little positive range. A dash indicates unavailable evidence.

| Scenario | Wong low | Wong high | Oh | Choi |
| --- | --- | --- | --- | --- |
| Nominal gate | 0.1189 | 0.2042 | 0.0130 | 0.0588 |
| Affine gate | 0.1409 | 0.2169 | 0.0575 | 0.1505 |
| Gate × 0.8 | 0.2281 | 0.2808 | 0.1202 | 0.1840 |
| Gate × 1.2 | 0.1432 | 0.1817 | 0.0272 | 0.1314 |
| Sample at E − 2 meV | 0.1783 | 0.2594 | 0.0754 | 0.1343 |
| Sample at E + 2 meV | 0.1299 | 0.1787 | 0.0735 | 0.1664 |
| Reversed bias | 0.0219 | 0.0361 | 0.0229 | 0.0225 |
| 3 meV smoothing | 0.2031 | 0.2811 | 0.0966 | 0.1895 |
| Total IPT intensity | 0.1191 | 0.1892 | 0.0372 | 0.1307 |
| Negative gates | 0.3813 | 0.2572 | 0.1194 | 0.3325 |
| Positive gates | 0.1518 | — | 0.1719 | −0.0206 |
| Negative → positive | −0.0182 | — | −0.0002 | −0.0713 |
| Positive → negative | 0.0328 | — | −0.0942 | 0.2054 |

For each parameter separately, these are all values represented among triples within 0.01 of P. The Cartesian product would include untested or inferior combinations. The gate slope a is in V per filling at neutrality, after undoing the short-sweep scaling.

| Scan | θ (degrees) | ε | w₀/w₁ | a (V) |
| --- | --- | --- | --- | --- |
| Wong low | 1, 1.02, 1.04, 1.06, 1.08 | 6, 8, 10 | 0.7 | 8, 8.5, 9.25, 9.5, 10.75 |
| Wong high | 1, 1.02, 1.04 | 8 | 0.7 | 9.75 |
| Oh | 1.04, 1.06, 1.08, 1.1 | 6, 8, 9, 10 | 0.7, 0.8 | 7, 7.25, 12.5 |
| Choi | 1, 1.04, 1.06, 1.08 | 10 | 0.7 | 0.75 |

For each pair the loss is the drop in ρ for the named scan at the other scan's material, after independent profiling of the gate calibration. Only the first row is a repeat. Intersections count shared triples at each resolution.

| First / second | Loss on first | Loss on second | Within 0.01 | Within 0.03 |
| --- | --- | --- | --- | --- |
| Wong low / Wong high | 0.00304 | 0.01116 | 3 | 14 |
| Wong low / Oh | 0.01634 | 0.07753 | 2 | 16 |
| Wong high / Oh | 0.04020 | 0.01818 | 1 | 8 |

## Physical measurements on common support

Read each row outward on one filling side, with 30 points from 0.1 to 3.0. P and nominal use the same physical signal with different gate laws. IPT uses P's material at the same fillings under either law. The 3, 4 and 5 meV columns give the fraction of dominant peaks within that distance from zero. Run bounds use midpoints in absolute filling. An asterisk marks censoring. Central weight is the mean fraction in ±5 meV. Imbalance is the signed outer-weight difference divided by its sum, after reflecting hole energies. Multiple and edge are fractions with at least two resolved peaks or a dominant peak at 35–36 meV in magnitude. Mirror compares opposite sides after reflecting energy.

| Scan | Side | Law or model | 3 / 4 / 5 meV | 4 meV runs | Central | Imbalance | Multiple | Edge |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Wong low | holes | P | 0.233 / 0.300 / 0.333 | 0.55–0.95, 1.35–1.85 | 0.168 | −0.111 | 0.433 | 0.000 |
| Wong low | holes | Nominal | 0.200 / 0.267 / 0.300 | 0.55–0.95, 1.25–1.65 | 0.164 | −0.154 | 0.367 | 0.000 |
| Wong low | holes | IPT | 0.367 / 0.400 / 0.433 | 0.35–0.75, 1.35–1.85, 2.45–2.75 | 0.295 | −0.409 | 0.967 | 0.000 |
| Wong low | electrons | P | 0.000 / 0.000 / 0.000 | none | 0.064 | −0.238 | 0.400 | 0.333 |
| Wong low | electrons | Nominal | 0.000 / 0.000 / 0.000 | none | 0.065 | −0.295 | 0.267 | 0.267 |
| Wong low | electrons | IPT | 0.367 / 0.400 / 0.433 | 0.35–0.75, 1.35–1.85, 2.45–2.75 | 0.295 | −0.409 | 0.967 | 0.000 |
| Wong high | holes | P | 0.000 / 0.000 / 0.033 | none | 0.116 | −0.310 | 0.333 | 0.033 |
| Wong high | holes | Nominal | 0.000 / 0.000 / 0.033 | none | 0.117 | −0.345 | 0.333 | 0.033 |
| Wong high | holes | IPT | 0.400 / 0.433 / 0.433 | 0.35–0.75, 1.35–1.85, 2.45–2.85 | 0.297 | −0.405 | 0.733 | 0.000 |
| Oh | holes | P | 0.067 / 0.133 / 0.200 | 1.45–1.85 | 0.124 | −0.072 | 0.467 | 0.000 |
| Oh | holes | Nominal | 0.067 / 0.100 / 0.167 | 1.25–1.55 | 0.116 | −0.131 | 0.500 | 0.000 |
| Oh | holes | IPT | 0.433 / 0.467 / 0.500 | 0.25–0.85, 1.35–1.85, 2.45–2.75 | 0.298 | −0.382 | 0.933 | 0.000 |
| Oh | electrons | P | 0.000 / 0.100 / 0.167 | 2.05–2.35 | 0.097 | 0.008 | 0.167 | 0.000 |
| Oh | electrons | Nominal | 0.000 / 0.100 / 0.133 | 1.35–1.65 | 0.114 | −0.074 | 0.200 | 0.000 |
| Oh | electrons | IPT | 0.433 / 0.467 / 0.500 | 0.25–0.85, 1.35–1.85, 2.45–2.75 | 0.298 | −0.382 | 0.933 | 0.000 |
| Choi | holes | P | 0.000 / 0.000 / 0.000 | none | 0.118 | −0.531 | 0.867 | 0.000 |
| Choi | holes | Nominal | 0.000 / 0.000 / 0.000 | none | 0.114 | −0.611 | 0.600 | 0.000 |
| Choi | holes | IPT | 0.367 / 0.400 / 0.433 | 0.35–0.75, 1.35–1.85, 2.45–2.75 | 0.295 | −0.409 | 0.967 | 0.000 |
| Choi | electrons | P | 0.267 / 0.367 / 0.400 | 1.95–3.00* | 0.138 | 0.228 | 0.467 | 0.000 |
| Choi | electrons | Nominal | 0.267 / 0.333 / 0.367 | 1.85–2.85 | 0.134 | 0.214 | 0.567 | 0.000 |
| Choi | electrons | IPT | 0.367 / 0.400 / 0.433 | 0.35–0.75, 1.35–1.85, 2.45–2.75 | 0.295 | −0.409 | 0.967 | 0.000 |

| Scan | Mirror P | Mirror nominal | Mirror IPT |
| --- | --- | --- | --- |
| Wong low | 0.184 | 0.323 | 1.000 |
| Wong high | — | — | — |
| Oh | 0.436 | 0.761 | 1.000 |
| Choi | −0.226 | −0.278 | 1.000 |

### All measured jumps of at least 8 meV in magnitude

These are switches of the largest peak, including edge effects. No switch qualifies as a confirmed first return under the A3 rules. ΔE′ is the outward change in sign(ν) × E. The last two columns convert P's frozen midpoints through its own gate law, then through the figure ticks reported in the dataset. This post-disclosure unit conversion does not locate new peaks. Tick coordinates and the midpoint positions are approximate.

| Scan | Side | Law | Signed ν | ΔE′ (meV) | Gate (V) | Tick ν |
| --- | --- | --- | --- | --- | --- | --- |
| Wong low | holes | P | −0.95 | 10.2 | −8.28 | −0.95 |
| Wong low | holes | P | −1.85 | −16.0 | −15.98 | −1.76 |
| Wong low | holes | Nominal | −0.95 | 8.8 | — | — |
| Wong low | holes | Nominal | −1.65 | −16.0 | — | — |
| Wong low | electrons | P | 1.55 | 15.0 | 11.42 | 1.13 |
| Wong low | electrons | P | 2.65 | 14.0 | 19.30 | 1.96 |
| Wong low | electrons | Nominal | 1.15 | 14.4 | — | — |
| Wong low | electrons | Nominal | 2.05 | 13.7 | — | — |
| Wong high | holes | P | −0.65 | −19.9 | −5.30 | −0.63 |
| Wong high | holes | P | −0.75 | −10.1 | −6.26 | −0.73 |
| Wong high | holes | P | −1.15 | 18.5 | −10.08 | −1.14 |
| Wong high | holes | Nominal | −0.55 | −20.2 | — | — |
| Wong high | holes | Nominal | −0.65 | −10.0 | — | — |
| Wong high | holes | Nominal | −1.05 | 18.2 | — | — |
| Oh | holes | P | −1.85 | −27.1 | −14.27 | −1.47 |
| Oh | holes | Nominal | −1.55 | −27.8 | — | — |
| Oh | electrons | P | 0.65 | 45.5 | 2.63 | −0.07 |
| Oh | electrons | P | 2.35 | −28.3 | 15.55 | 0.99 |
| Oh | electrons | Nominal | 0.25 | 44.7 | — | — |
| Oh | electrons | Nominal | 1.65 | −30.5 | — | — |

## Unchanged feature and classifier diagnostics

A3 used fallback features in all three families on every eligible scan. Pinned fraction, median absolute peak energy (meV) and central fraction are on the separate ±60 meV support. Discrepancies use the fitted synthetic scales in that order. Family losses are the corresponding Huber contributions. Their mean is the total loss. None are experimental standard errors.

| Scan | Pinned | Median energy | Central | Discrepancies | Family losses | Loss |
| --- | --- | --- | --- | --- | --- | --- |
| Wong low | 0.000 | 59.400 | 0.058 | −23.28 / 38.08 / −6.85 | 33.79 / 55.99 / 9.15 | 32.977 |
| Wong high | 0.000 | 59.000 | 0.046 | −23.28 / 37.68 / −7.30 | 33.79 / 55.39 / 9.82 | 33.001 |
| Choi | 0.160 | 17.845 | 0.082 | −12.94 / 0.07 / −7.63 | 18.28 / 0.00 / 10.32 | 9.535 |

A4 uses its original features. Δ denotes original top-two logit margin minus margin after replacing the indicated block by its training mean with class identities fixed. Correlated features can give opposing or nonadditive effects. No logit is a probability.

| Scan | PCA residual | Margin | Δ map | Δ near zero | Δ gate mean |
| --- | --- | --- | --- | --- | --- |
| Wong low | 0.761 | 1.200 | 3.799 | −4.602 | 1.492 |
| Choi | 0.702 | 0.932 | −3.074 | 5.866 | −1.742 |

## CT-QMC and IPT

Group 2 is primary. The other groups vary the Hamiltonian, strain, phase or temperature. 1b changes only the ambiguous −2 spectrum in group 1. Group 5 contributes only its nonpositive side. The common grid has 61 points including zero, or 26 for group 5. The two projections compare the same QMC total to an IPT total or an IPT f projection. Each entry lists the nearest model triple (θ, ε, w₀/w₁) and correlation. These are descriptive matches between calculations. Energy limit and smoothing σ are in meV.

| Group | Window, σ | Total and ρ | f and ρ |
| --- | --- | --- | --- |
| 1 | ±36, 1.5 | (1.00°, 6, 0.9), 0.7249 | (1.00°, 6, 0.9), 0.7385 |
| 1 | ±36, 3 | (1.00°, 6, 0.9), 0.7703 | (1.00°, 6, 0.9), 0.7861 |
| 1 | ±60, 1.5 | (1.00°, 6, 0.9), 0.6675 | (1.00°, 6, 0.9), 0.6707 |
| 1b | ±36, 1.5 | (1.00°, 6, 0.9), 0.7352 | (1.00°, 6, 0.9), 0.7485 |
| 1b | ±36, 3 | (1.00°, 6, 0.9), 0.7756 | (1.00°, 6, 0.9), 0.7910 |
| 1b | ±60, 1.5 | (1.00°, 6, 0.9), 0.6780 | (1.00°, 6, 0.9), 0.6823 |
| 2 | ±36, 1.5 | (1.04°, 6, 0.9), 0.7890 | (1.04°, 6, 0.9), 0.8007 |
| 2 | ±36, 3 | (1.04°, 6, 0.9), 0.8091 | (1.04°, 6, 0.9), 0.8299 |
| 2 | ±60, 1.5 | (1.00°, 10, 0.8), 0.7594 | (1.04°, 6, 0.9), 0.7723 |
| 3 | ±36, 1.5 | (1.00°, 10, 0.7), 0.4640 | (1.00°, 10, 0.7), 0.4653 |
| 3 | ±36, 3 | (1.02°, 10, 0.7), 0.5991 | (1.04°, 8, 0.9), 0.6063 |
| 3 | ±60, 1.5 | (1.00°, 10, 0.7), 0.4873 | (1.00°, 10, 0.7), 0.4892 |
| 5 | ±36, 1.5 | (1.00°, 10, 0.8), 0.8003 | (1.00°, 10, 0.8), 0.8035 |
| 5 | ±36, 3 | (1.00°, 10, 0.8), 0.8462 | (1.00°, 10, 0.8), 0.8531 |
| 5 | ±60, 1.5 | (1.00°, 10, 0.8), 0.8008 | (1.00°, 10, 0.8), 0.8037 |
| 6 | ±36, 1.5 | (1.00°, 10, 0.7), 0.6138 | (1.00°, 10, 0.7), 0.6130 |
| 6 | ±36, 3 | (1.02°, 10, 0.7), 0.6856 | (1.06°, 8, 0.9), 0.7199 |
| 6 | ±60, 1.5 | (1.00°, 10, 0.7), 0.6268 | (1.00°, 10, 0.7), 0.6233 |

Values below are QMC / nearest total IPT at ±36 meV and 1.5 meV smoothing. Pin uses the 4 meV threshold. Exit is the first departure from it. R1 and R2 are confirmed returns. W1 measures the local plateau relative to its post-return energy. Positions and widths use outward filling. J1 and ΔE₇₀ are in meV. A dash indicates a missing landmark. The two signs share a fit and are dependent.

| Group | Side | Pin | Exit | R1 | R2 | W1 | J1 | ΔE₇₀ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | holes | 0.533 / 0.567 | 0.95 / 0.95 | 1.35 / 1.45 | 2.75 / 2.65 | 0.60 / 0.40 | 33.59 / 37.19 | −21.27 / −18.28 |
| 1 | electrons | 0.700 / 0.567 | 0.95 / 0.95 | 1.25 / 1.45 | 2.35 / 2.65 | 0.80 / 0.40 | 16.13 / 37.19 | −3.30 / −18.28 |
| 1b | holes | 0.533 / 0.567 | 0.95 / 0.95 | 1.35 / 1.45 | 2.75 / 2.65 | 0.60 / 0.40 | 33.59 / 37.19 | −21.27 / −18.28 |
| 1b | electrons | 0.700 / 0.567 | 0.95 / 0.95 | 1.25 / 1.45 | 2.35 / 2.65 | 0.80 / 0.40 | 16.13 / 37.19 | −3.30 / −18.28 |
| 2 | holes | 0.700 / 0.500 | 0.85 / 0.85 | 1.15 / 1.45 | 2.25 / 2.55 | 0.80 / 0.50 | 17.74 / 36.91 | −3.36 / −22.49 |
| 2 | electrons | 0.700 / 0.500 | 0.85 / 0.85 | 1.25 / 1.45 | 2.25 / 2.55 | 0.70 / 0.50 | 21.24 / 36.91 | −4.39 / −22.49 |
| 3 | holes | 0.433 / 0.433 | 0.85 / 0.75 | 1.35 / 1.35 | 2.55 / 2.45 | 0.60 / 0.40 | 22.12 / 22.08 | −16.12 / −20.17 |
| 3 | electrons | 0.400 / 0.433 | 0.65 / 0.75 | 1.15 / 1.35 | 2.35 / 2.45 | 0.40 / 0.40 | 27.86 / 22.08 | −15.23 / −20.17 |
| 5 | holes | 0.640 / 0.520 | 0.85 / 0.85 | 1.25 / 1.35 | 2.35 / — | 0.70 / — | 20.83 / 24.52 | −8.14 / — |
| 6 | holes | 0.367 / 0.433 | 0.75 / 0.75 | 1.15 / 1.35 | 2.35 / 2.45 | 0.20 / 0.40 | 22.65 / 22.08 | −15.09 / −20.17 |
| 6 | electrons | 0.400 / 0.433 | 0.75 / 0.75 | 1.15 / 1.35 | 2.35 / 2.45 | 0.30 / 0.40 | 22.91 / 22.08 | −13.50 / −20.17 |

### Group 2 and the full grid

The first two columns of measurements use hole / electron order. The remaining columns summarize all defined IPT total readouts on the hole side in the standard window. Ranges describe the finite grid. They exclude unresolved landmarks and have no sampling interpretation. Slopes compare adjacent ε values at fixed geometry, per unit increase in ε. Counts are positive / zero / negative, with a numerical threshold of 10⁻¹⁰.

| Measure | QMC | Nearest IPT | Defined | Min / median / max | Median slope | Signs |
| --- | --- | --- | --- | --- | --- | --- |
| 3 meV fraction | 0.667 / 0.667 | 0.500 / 0.500 | 86 | 0.300 / 0.400 / 0.533 | 0.000 | 34 / 21 / 14 |
| 4 meV fraction | 0.700 / 0.700 | 0.500 / 0.500 | 86 | 0.333 / 0.433 / 0.567 | 0.000 | 33 / 25 / 11 |
| 5 meV fraction | 0.733 / 0.700 | 0.500 / 0.500 | 86 | 0.333 / 0.467 / 0.633 | 0.017 | 36 / 18 / 15 |
| First exit | 0.850 / 0.850 | 0.850 / 0.850 | 86 | 0.650 / 0.750 / 0.950 | 0.000 | 9 / 59 / 1 |
| Longest complete 4 meV run | 0.800 / 0.700 | 0.600 / 0.600 | 86 | 0.400 / 0.500 / 0.700 | 0.000 | 20 / 42 / 7 |
| W1 | 0.800 / 0.700 | 0.500 / 0.500 | 74 | 0.200 / 0.475 / 0.600 | 0.000 | 15 / 36 / 6 |
| R1 | 1.150 / 1.250 | 1.450 / 1.450 | 74 | 1.350 / 1.350 / 1.450 | 0.000 | 1 / 47 / 9 |
| R2 | 2.250 / 2.250 | 2.550 / 2.550 | 74 | 2.150 / 2.450 / 2.650 | 0.000 | 10 / 39 / 8 |
| J1 (meV) | 17.736 / 21.241 | 36.912 / 36.912 | 74 | 21.719 / 31.356 / 42.971 | −2.456 | 2 / 0 / 55 |
| J2 (meV) | 17.127 / 17.238 | 31.242 / 31.242 | 74 | 19.688 / 30.798 / 39.184 | −2.129 | 5 / 0 / 52 |
| ΔE₇₀ (meV) | −3.364 / −4.394 | −22.488 / −22.488 | 74 | −35.910 / −24.048 / −12.025 | 2.190 | 51 / 0 / 6 |
| Central | 0.362 / 0.361 | 0.361 / 0.361 | 86 | 0.267 / 0.304 / 0.381 | −0.003 | 30 / 0 / 39 |
| Imbalance | −0.172 / −0.170 | −0.064 / −0.064 | 86 | −0.398 / −0.202 / 0.010 | −0.031 | 4 / 0 / 65 |
| Multiple | 0.333 / 0.333 | 0.100 / 0.100 | 86 | 0.033 / 0.367 / 1.000 | 0.133 | 58 / 1 / 10 |
| Edge | 0.000 / 0.000 | 0.033 / 0.033 | 86 | 0.000 / 0.033 / 0.267 | −0.033 | 3 / 25 / 41 |

### Exploratory paired change from ε = 6 to 10

Each cell gives the median paired change and the number of increases / decreases. Zero changes are implicit in the pair count. Full-map ρ uses both signs. Other changes use the positive side. Dense pairs have a node within 0.025 of each 0.1 step from 0.7 to 2.1 in both templates. J1 and ΔE₇₀ are in meV. Complete ranges, counts and the missing-node audit are in [provenance.json](provenance.json). These contrasts were proposed after the initial theory analysis.

| Window, σ | IPT | Pairs | n | ρ | Pin | Exit | R1 | W1 | R1 + W1 | J1 | ΔE₇₀ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ±36, 1.5 | total | all | 17 | 0.053 (14/3) | 0.033 (10/3) | 0.000 (2/1) | 0.000 (0/7) | 0.050 (9/0) | 0.000 (7/4) | −11.833 (0/17) | 9.244 (17/0) |
| ±36, 1.5 | total | dense | 14 | 0.053 (12/2) | 0.033 (10/2) | 0.000 (2/1) | 0.000 (0/6) | 0.075 (8/0) | 0.000 (6/3) | −12.325 (0/14) | 9.597 (14/0) |
| ±36, 1.5 | f | all | 17 | 0.058 (14/3) | 0.033 (10/4) | 0.000 (2/1) | 0.000 (0/7) | 0.050 (9/0) | 0.000 (7/4) | −12.038 (0/17) | 9.594 (17/0) |
| ±36, 1.5 | f | dense | 14 | 0.059 (12/2) | 0.033 (10/3) | 0.000 (2/1) | 0.000 (0/6) | 0.075 (8/0) | 0.000 (6/3) | −12.478 (0/14) | 9.875 (14/0) |
| ±36, 3 | total | all | 17 | 0.089 (16/1) | 0.033 (9/3) | 0.000 (2/1) | 0.000 (1/7) | 0.100 (10/1) | 0.000 (7/3) | −11.653 (0/17) | 9.429 (17/0) |
| ±36, 3 | total | dense | 14 | 0.092 (14/0) | 0.033 (9/2) | 0.000 (2/1) | 0.000 (0/6) | 0.100 (9/0) | 0.000 (6/2) | −12.440 (0/14) | 9.653 (14/0) |
| ±36, 3 | f | all | 17 | 0.084 (16/1) | 0.033 (10/4) | 0.000 (2/1) | 0.000 (0/7) | 0.100 (10/0) | 0.000 (7/3) | −12.070 (0/17) | 9.837 (17/0) |
| ±36, 3 | f | dense | 14 | 0.089 (14/0) | 0.033 (10/2) | 0.000 (2/1) | 0.000 (0/6) | 0.100 (9/0) | 0.000 (6/2) | −12.405 (0/14) | 10.018 (14/0) |
| ±60, 1.5 | total | all | 17 | 0.094 (16/1) | 0.033 (10/2) | 0.000 (2/1) | 0.000 (0/7) | 0.100 (9/0) | 0.000 (7/4) | −11.902 (0/17) | 9.244 (17/0) |
| ±60, 1.5 | total | dense | 14 | 0.091 (14/0) | 0.033 (10/1) | 0.000 (2/1) | 0.000 (0/6) | 0.100 (8/0) | 0.000 (6/3) | −12.069 (0/14) | 9.597 (14/0) |
| ±60, 1.5 | f | all | 17 | 0.095 (15/2) | 0.033 (10/2) | 0.000 (2/1) | 0.000 (0/7) | 0.100 (9/0) | 0.000 (7/4) | −12.250 (0/17) | 9.594 (17/0) |
| ±60, 1.5 | f | dense | 14 | 0.095 (13/1) | 0.033 (10/1) | 0.000 (2/1) | 0.000 (0/6) | 0.100 (8/0) | 0.000 (6/3) | −12.256 (0/14) | 9.994 (14/0) |
