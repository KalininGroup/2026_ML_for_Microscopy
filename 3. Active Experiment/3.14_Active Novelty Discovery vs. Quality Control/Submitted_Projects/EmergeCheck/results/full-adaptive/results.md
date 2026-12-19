# Spectral refinement of superpixels

Profile full. 648 development episodes and 1080 test episodes, with 200 calls per episode.

The algorithm starts from topography and updates the groups using requested curves that pass QC. Reference masks are reserved for the evaluator. The protocol records the selection before held-out testing. The test uses new seeds on the three maps studied previously.

| Test preset | Variant selected in development | Met the development criteria |
|---|---|---|
| PTO_BEPS_1d3um | Watershed with probing | Yes |
| PTO_BEPS_1d7um | Passive watershed, contrast 0.24 | No (exploratory variant) |
| PTO_BEPS_3um | SLICO + spectral GP, weight 0.75 | Yes |

## Mixed faults · locked test

| Policy | AUC | Final regions | Accepted artifacts | Probes | Updates |
|---|---:|---:|---:|---:|---:|
| GP + QC | 0.252 | 36.3% | 0.72 | 0.00 | 0.00 |
| Fixed blocks | 0.250 | 35.2% | 1.12 | 0.00 | 0.00 |
| Fixed SLICO | 0.271 | 36.3% | 0.95 | 0.00 | 0.00 |
| SLICO + texture | 0.283 | 39.7% | 0.85 | 0.00 | 0.00 |
| Watershed with probing | 0.231 | 35.3% | 1.00 | 7.65 | 4.45 |
| Selected adaptive policy | 0.245 | 36.6% | 0.92 | 2.67 | 3.97 |

## Decision

GP + QC stays the default. The selected variant fell short of the combined requirement to beat both GP + QC and fixed SLICO on mean AUC while meeting the GP artifact limit.

The call log distinguishes SLICO updates, watershed splits, probes, quality failures, and confirmations. The analysis measures discovery of replay reference regions. Validation on new specimens is still needed.
