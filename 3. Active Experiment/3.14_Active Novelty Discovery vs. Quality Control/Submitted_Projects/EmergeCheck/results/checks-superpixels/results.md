# Topography-stratified active acquisition

**Exploratory confirmation check.** This paired run tests neighbor and repeated readings when groups only guide coverage turns; its seeds were unused in the previous runs.

This study uses existing PTO maps and new replay seeds. It uses topography alone before spectroscopy.
Regular blocks isolate the effect of segmentation geometry; random within-group selection isolates the GP choice.
Same-group neighbors test spatial corroboration. Same-pixel repeats test simulated reproducibility or help resolve an inconclusive reading.

## Mixed faults

| Policy | Discovery AUC | Final fraction | Accepted artifacts | Regions at 50 | Regions at 100 | Regions at 150 | Regions at 200 | Neighbor calls | Repeats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GP + QC | 0.252 | 36.4% | 1.00 | 0.63 | 1.12 | 1.32 | 1.47 | 0.00 | 0.00 |
| SLICO on coverage turns only | 0.242 | 36.7% | 0.62 | 0.60 | 1.10 | 1.40 | 1.57 | 0.00 | 0.00 |
| Blocks on coverage turns only | 0.249 | 38.1% | 0.85 | 0.70 | 1.13 | 1.42 | 1.62 | 0.00 | 0.00 |
| SLICO coverage + neighbor | 0.247 | 36.0% | 0.82 | 0.68 | 1.13 | 1.38 | 1.57 | 8.58 | 0.00 |
| SLICO coverage + repeat | 0.227 | 34.0% | 0.82 | 0.63 | 1.07 | 1.32 | 1.47 | 0.00 | 8.93 |
| SLICO coverage + both checks | 0.217 | 32.4% | 0.82 | 0.58 | 0.90 | 1.13 | 1.32 | 8.50 | 8.98 |
| Blocks coverage + both checks | 0.242 | 37.5% | 0.98 | 0.68 | 1.15 | 1.38 | 1.62 | 8.35 | 8.95 |

## Interpretation

Claims about physical reproducibility require real repeated measurements. Matching inside a superpixel does not establish that all its pixels are equivalent.
See paired_differences.csv for comparisons by preset and scenario, segment_diagnostics.csv for within/across-group variation, and followups.csv for the audited action outcomes.
The sensitivity table changes only the displayed evidence label; those thresholds do not change the acquisition trajectory or its discovery metric.
