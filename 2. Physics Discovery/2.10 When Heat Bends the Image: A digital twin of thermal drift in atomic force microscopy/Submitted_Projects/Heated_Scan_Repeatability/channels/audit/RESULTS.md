# Independent review · Can two thermometers send only eight snapshots?

**Both prespecified channel sets met the primary restart-delay criteria.** The two eastern channels also met the criteria on the separate irregular heating histories. Neither passed the larger 3 mK disturbance. The use case is reducing reported thermometer values in this simulated model while keeping the restart decision close to the full-information policy.

## Primary comparison · 512 regular heating histories at 1 mK

The full benchmark chooses the earliest valid result among all 15 fixed subsets, the existing four-channel controller, the command-only calculation and their simple controls. It can calculate every alternative from the four-channel record without seeing the actual mechanical state. Its mean restart wait was 300.941 s. Both heating and repeat time remain charged.

| Reported corner set | Mean temperature values including cold | Mean extra wait | 97.5% upper mean | Empirical p95 | Worst |
|---|---:|---:|---:|---:|---:|
| Four at every tick, pooled | 1,211.77 | 0 s | — | 0 s | 0 s |
| Four at scheduled times | 34.55 | 0.268 s | 0.314 s | 1 s | 4 s |
| SE and NE | 17.27 | 0.541 s | 0.613 s | 2 s | 5 s |
| NE | 8.64 | 1.490 s | 1.621 s | 4 s | 8 s |

The two-corner controller matched the pooled wait exactly in 324 of 512 histories. It used 98.57% fewer reported values, with at most 18, and produced 3.834 valid first repeats per simulated hour versus 3.836 for the pooled policy. Four corners on the same reporting schedule also retained most of the benefit. Switching from four scheduled channels to two halved the number of values with a further 0.273 s mean penalty.

A simple scheduled two-channel bound averaged 313.70 s of waiting. Using the signed physical constraints instead reduced this by 12.22 s [11.59, 12.85] and reached the decision sooner in 511 histories and at the same time in one. The command-only calculation averaged 319.75 s. The physical thermometer filters still updated every second. This result does not establish reduced acquisition, dose, hardware, energy or financial cost.

## Transfer and error limits

The observed gate requires the 97.5th percentile bootstrap mean deficit to be strictly under 2 s and nearest-rank p95 no greater than 5 s.

| Panel | Probes | Mean deficit | Upper mean | p95 | More than 5 s | Result |
|---|---|---:|---:|---:|---:|---|
| Irregular 1 mK, 256 fresh histories | SE and NE | 1.453 s | 1.535 s | 2 s | 0 | Pass |
| Irregular 1 mK | NE | 2.008 s | 2.172 s | 4 s | 6 | Fail |
| Regular 3 mK, same 512 histories | SE and NE | 2.268 s | 2.516 s | 8 s | 80 | Fail |
| Regular 3 mK | NE | 3.918 s | 4.240 s | 11 s | 166 | Fail |

All four scheduled channels also missed the 3 mK gate (upper mean 2.350 s, p95 8 s). Fewer channels alone cannot explain the degradation. The two eastern channels ranked first among pairs on the primary mean-delay comparison, while other pairs had smaller mean deficits on the irregular panel.

For the primary panel, zero two-channel deficits exceeded 5 s. The separate one-sided 95% and 97.5% binomial upper diagnostics for that exceedance probability were 0.583% and 0.718%. For NE's six exceedances the limits were 2.30% and 2.53%. On the irregular NE panel the limits were 4.57% and 5.03%. These are diagnostics outside the frozen gates. Deterministic index-dependent disturbances weaken a common-risk interpretation of nonzero binomial counts. See SCOPE.md.

## Verification scope

The independent checker reconciled all 33 policies across 1,280 panel presentations from 768 unique holders, with 10,000 paired whole-holder resamples per panel. No pre-floor release, deferral, contradiction or observed violation of a stored crossing bound was found. This checks the archived motion and floor records, without a new proof of the mechanical model. The 95% upper bound on mean failure risk after observing none is 0.583% on 512 independent histories and 1.163% on 256.

The source restricts each observer to its selected thermometer columns, their matching cold values and scheduled times at waits 0, 5, 15, 35, 65, 110, 180 and 280 s. Released prefixes and propagated bounds matched exactly in all 240 truncated-prefix checks on two archived examples across all 15 subsets. The reviewer reused the signed estimator for prefix replay, reconstructed the simple carried-probe bound independently and repeated no simulations.

The first verifier stopped before numerical scoring due to a missing JSON-lines reader. The corrected verifier added that parser and ran within the original CPU allowance. The original sources and failure log are retained under first_check. The study and thresholds are unchanged. See receipt.json and statistics.json.
