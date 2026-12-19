# Topography-stratified active acquisition

This study uses existing PTO maps and new replay seeds. It uses topography alone before spectroscopy.
Regular blocks isolate the effect of segmentation geometry; random within-group selection isolates the GP choice.
Same-group neighbors test spatial corroboration. Same-pixel repeats test simulated reproducibility or help resolve an inconclusive reading.

## Mixed faults

| Policy | Discovery AUC | Final fraction | Accepted artifacts | Regions at 40 | Neighbor calls | Repeats |
|---|---:|---:|---:|---:|---:|---:|
| GP + QC | 0.225 | 50.0% | 0.00 | 1.00 | 0.00 | 0.00 |
| Maximin + QC | 0.013 | 50.0% | 0.00 | 1.00 | 0.00 | 0.00 |
| Blocks + GP | 0.000 | 0.0% | 0.00 | 0.00 | 0.00 | 0.00 |
| SLICO + GP | 0.000 | 0.0% | 0.00 | 0.00 | 0.00 | 0.00 |
| SLICO + random pixel | 0.175 | 50.0% | 0.00 | 1.00 | 0.00 | 0.00 |
| SLICO ×32 + GP | 0.037 | 50.0% | 0.00 | 1.00 | 0.00 | 0.00 |
| SLICO ×128 + GP | 0.250 | 50.0% | 0.00 | 1.00 | 0.00 | 0.00 |
| SLICO + neighbor | 0.000 | 0.0% | 0.00 | 0.00 | 3.00 | 0.00 |
| SLICO + repeat | 0.000 | 0.0% | 0.00 | 0.00 | 0.00 | 3.00 |
| SLICO + both checks | 0.000 | 0.0% | 0.00 | 0.00 | 3.00 | 3.00 |
| Blocks + both checks | 0.138 | 50.0% | 0.00 | 1.00 | 3.00 | 3.00 |

## Interpretation

Claims about physical reproducibility require real repeated measurements. Matching inside a superpixel does not establish that all its pixels are equivalent.
See paired_differences.csv for comparisons by preset and scenario, segment_diagnostics.csv for within/across-group variation, and followups.csv for the audited action outcomes.
