# Simulator-only revision

Profile **quick** · 40 calls · 9 episodes

All three maps informed prior development. New seeds probe new trajectories and injected failures within those maps.

Selected acquisition **GP + previous QC**. Default policy **GP + previous QC**.

| Mixed faults | Discovery AUC | Final regions (%) | Accepted artifacts | Repeat calls |
|---|---:|---:|---:|---:|
| GP, no QC | 0.325 | 50.0 | 2.00 | 0.00 |
| GP + previous QC | 0.325 | 50.0 | 0.00 | 0.00 |
| GP + drift-aware QC | 0.325 | 50.0 | 0.00 | 0.00 |
| Maximin + drift-aware QC | 0.037 | 50.0 | 0.00 | 0.00 |
| Diverse GP + drift-aware QC | 0.325 | 50.0 | 0.00 | 0.00 |
| Diverse GP + repeat by threshold | 0.325 | 50.0 | 0.00 | 0.00 |
| Diverse GP + selective repeat | 0.325 | 50.0 | 0.00 | 0.00 |
| GP + repeat by threshold | 0.325 | 50.0 | 0.00 | 1.00 |
| GP + selective repeat | 0.325 | 50.0 | 0.00 | 1.00 |

## Held-out drift

| Preset · fault | Previous accepted | Revised accepted | Retention loss | Gate |
|---|---:|---:|---:|---|
| PTO_BEPS_1d3um · drift_step | 98.8% | 65.0% | +1.3% | Fail |
| PTO_BEPS_1d3um · drift_smooth | 98.8% | 48.8% | +1.3% | Pass |

The switching-center reference requires complete cycles and one midpoint crossing on each branch. Readings outside either oracle require independent physical review.

The paired intervals describe seed-to-seed variation within each map. The frozen configuration and switch-reference coverage are in the manifest.
