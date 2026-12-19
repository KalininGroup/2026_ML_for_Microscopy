# Topography-stratified active acquisition

**Exploratory coverage sensitivity.** This run was designed after examining the principal study. It uses new seeds on the same maps.

This study uses existing PTO maps and new replay seeds. It uses topography alone before spectroscopy.
Regular blocks isolate the effect of segmentation geometry; random within-group selection isolates the GP choice.
Same-group neighbors test spatial corroboration. Same-pixel repeats test simulated reproducibility or help resolve an inconclusive reading.

## Mixed faults

| Policy | Discovery AUC | Final fraction | Accepted artifacts | Regions at 50 | Regions at 100 | Regions at 150 | Regions at 200 | Neighbor calls | Repeats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GP + QC | 0.236 | 38.2% | 0.87 | 0.60 | 1.00 | 1.25 | 1.52 | 0.00 | 0.00 |
| Blocks + GP | 0.191 | 30.2% | 0.88 | 0.28 | 0.63 | 0.85 | 1.05 | 0.00 | 0.00 |
| SLICO + GP | 0.193 | 29.3% | 0.97 | 0.38 | 0.68 | 0.90 | 1.02 | 0.00 | 0.00 |
| SLICO + softer weighting | 0.221 | 33.4% | 0.90 | 0.53 | 0.82 | 1.03 | 1.22 | 0.00 | 0.00 |
| SLICO on coverage turns only | 0.254 | 38.7% | 0.82 | 0.60 | 1.07 | 1.37 | 1.62 | 0.00 | 0.00 |
| Blocks on coverage turns only | 0.269 | 39.8% | 0.80 | 0.72 | 1.15 | 1.38 | 1.65 | 0.00 | 0.00 |


## Interpretation

This run isolates how strongly the group governs allocation. All policies use the same quality gate and forego follow-up checks. See paired_differences.csv for effects by preset and scenario.
