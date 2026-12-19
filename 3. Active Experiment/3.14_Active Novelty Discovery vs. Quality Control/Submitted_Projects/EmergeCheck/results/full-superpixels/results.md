# Topography-stratified active acquisition

This study uses existing PTO maps and new replay seeds. It uses topography alone before spectroscopy.
Regular blocks isolate the effect of segmentation geometry; random within-group selection isolates the GP choice.
Same-group neighbors test spatial corroboration. Same-pixel repeats test simulated reproducibility or help resolve an inconclusive reading.

## Mixed faults

| Policy | Discovery AUC | Final fraction | Accepted artifacts | Regions at 50 | Regions at 100 | Regions at 150 | Regions at 200 | Neighbor calls | Repeats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GP + QC | 0.242 | 35.6% | 0.85 | 0.62 | 1.05 | 1.33 | 1.52 | 0.00 | 0.00 |
| Maximin + QC | 0.153 | 23.5% | 0.88 | 0.27 | 0.43 | 0.58 | 0.70 | 0.00 | 0.00 |
| Blocks + GP | 0.173 | 26.2% | 0.73 | 0.30 | 0.50 | 0.77 | 0.85 | 0.00 | 0.00 |
| SLICO + GP | 0.197 | 31.7% | 0.88 | 0.30 | 0.63 | 1.00 | 1.17 | 0.00 | 0.00 |
| SLICO + random pixel | 0.158 | 22.6% | 0.85 | 0.25 | 0.52 | 0.63 | 0.72 | 0.00 | 0.00 |
| SLICO ×32 + GP | 0.188 | 30.4% | 0.85 | 0.35 | 0.57 | 0.85 | 1.03 | 0.00 | 0.00 |
| SLICO ×128 + GP | 0.193 | 28.3% | 0.75 | 0.38 | 0.58 | 0.85 | 0.95 | 0.00 | 0.00 |
| SLICO + neighbor | 0.186 | 33.5% | 0.83 | 0.32 | 0.73 | 0.88 | 1.18 | 9.80 | 0.00 |
| SLICO + repeat | 0.184 | 29.8% | 0.88 | 0.30 | 0.60 | 0.85 | 1.05 | 0.00 | 9.95 |
| SLICO + both checks | 0.202 | 33.9% | 0.82 | 0.33 | 0.75 | 0.93 | 1.17 | 9.43 | 9.93 |
| Blocks + both checks | 0.187 | 29.2% | 0.73 | 0.38 | 0.55 | 0.78 | 1.00 | 8.98 | 9.85 |

## Interpretation

Claims about physical reproducibility require real repeated measurements. Matching inside a superpixel does not establish that all its pixels are equivalent.
See paired_differences.csv for comparisons by preset and scenario, segment_diagnostics.csv for within/across-group variation, and followups.csv for the audited action outcomes.
The sensitivity table changes only the displayed evidence label; those thresholds do not change the acquisition trajectory or its discovery metric.
