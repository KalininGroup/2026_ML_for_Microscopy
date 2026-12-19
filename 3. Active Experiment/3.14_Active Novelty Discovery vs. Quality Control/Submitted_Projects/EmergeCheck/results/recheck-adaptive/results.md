# Spectral refinement of superpixels

Profile recheck. 0 development episodes and 720 test episodes, with 100 calls per episode.

The algorithm starts from topography and updates the groups using requested curves that pass QC. Reference masks are reserved for the evaluator. The protocol records the selection before held-out testing. The test uses new seeds on the three maps studied previously.

| Test preset | Variant selected in development | Met the development criteria |
|---|---|---|
| PTO_BEPS_1d3um | Watershed with probing | Yes |
| PTO_BEPS_1d7um | Passive watershed, contrast 0.24 | No (exploratory variant) |
| PTO_BEPS_3um | SLICO + spectral GP, weight 0.75 | Yes |

## Mixed faults · locked test

| Policy | AUC | Final regions | Accepted artifacts | Probes | Updates |
|---|---:|---:|---:|---:|---:|
| GP + QC | 0.166 | 26.7% | 0.38 | 0.00 | 0.00 |
| Fixed blocks | 0.149 | 25.4% | 0.45 | 0.00 | 0.00 |
| Fixed SLICO | 0.162 | 25.6% | 0.38 | 0.00 | 0.00 |
| SLICO + texture | 0.170 | 29.6% | 0.47 | 0.00 | 0.00 |
| Watershed with probing | 0.169 | 29.0% | 0.45 | 6.15 | 2.55 |
| Selected adaptive policy | 0.164 | 27.0% | 0.45 | 2.15 | 2.13 |

## Decision

GP + QC stays the default. The selected variant fell short of the combined requirement to beat both GP + QC and fixed SLICO on mean AUC while meeting the GP artifact limit.

The call log distinguishes SLICO updates, watershed splits, probes, quality failures, and confirmations. The analysis measures discovery of replay reference regions. Validation on new specimens is still needed.
