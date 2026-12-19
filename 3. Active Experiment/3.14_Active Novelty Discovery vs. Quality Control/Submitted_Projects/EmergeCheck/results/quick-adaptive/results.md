# Spectral refinement of superpixels

Profile quick. 36 development episodes and 6 test episodes, with 48 calls per episode.

The algorithm starts from topography and updates the groups using requested curves that pass QC. Reference masks are reserved for the evaluator. The protocol records the selection before held-out testing. The test uses new seeds on the three maps studied previously.

| Test preset | Variant selected in development | Met the development criteria |
|---|---|---|
| PTO_BEPS_1d3um | SLICO + spectral GP, weight 0.30 | Yes |

## Mixed faults · locked test

| Policy | AUC | Final regions | Accepted artifacts | Probes | Updates |
|---|---:|---:|---:|---:|---:|
| GP + QC | 0.250 | 50.0% | 1.00 | 0.00 | 0.00 |
| Fixed blocks | 0.094 | 50.0% | 1.00 | 0.00 | 0.00 |
| Fixed SLICO | 0.000 | 0.0% | 0.00 | 0.00 | 0.00 |
| SLICO + texture | 0.000 | 0.0% | 1.00 | 0.00 | 0.00 |
| Watershed with probing | 0.000 | 0.0% | 0.00 | 6.00 | 0.00 |
| Selected adaptive policy | 0.000 | 0.0% | 0.00 | 0.00 | 1.00 |

## Decision

GP + QC stays the default. The selected variant fell short of the combined requirement to beat both GP + QC and fixed SLICO on mean AUC while meeting the GP artifact limit.

The call log distinguishes SLICO updates, watershed splits, probes, quality failures, and confirmations. The analysis measures discovery of replay reference regions. Validation on new specimens is still needed.
