# Simulator-only revision

Profile **full** · 200 calls · 2700 episodes

All three maps informed prior development. New seeds probe new trajectories and injected failures within those maps.

Selected acquisition **GP + previous QC**. Default policy **GP + previous QC**.

| Mixed faults | Discovery AUC | Final regions (%) | Accepted artifacts | Repeat calls |
|---|---:|---:|---:|---:|
| GP, no QC | 0.274 | 41.2 | 17.10 | 0.00 |
| GP + previous QC | 0.246 | 39.3 | 0.73 | 0.00 |
| GP + drift-aware QC | 0.201 | 31.7 | 0.68 | 0.00 |
| Maximin + drift-aware QC | 0.170 | 27.7 | 1.07 | 0.00 |
| Diverse GP + drift-aware QC | 0.209 | 35.8 | 0.87 | 0.00 |
| Diverse GP + repeat by threshold | 0.220 | 37.3 | 0.85 | 9.35 |
| Diverse GP + selective repeat | 0.220 | 38.8 | 0.88 | 7.20 |
| GP + repeat by threshold | 0.196 | 31.1 | 0.70 | 9.33 |
| GP + selective repeat | 0.204 | 32.7 | 0.72 | 7.57 |

## Held-out drift

| Preset · fault | Previous accepted | Revised accepted | Retention loss | Gate |
|---|---:|---:|---:|---|
| PTO_BEPS_1d3um · drift_step | 99.6% | 55.9% | -0.4% | Pass |
| PTO_BEPS_1d3um · drift_smooth | 99.2% | 29.3% | -0.4% | Pass |
| PTO_BEPS_1d7um · drift_step | 71.5% | 38.7% | +24.6% | Fail |
| PTO_BEPS_1d7um · drift_smooth | 64.8% | 3.1% | +24.6% | Fail |
| PTO_BEPS_3um · drift_step | 99.2% | 54.7% | +3.9% | Pass |
| PTO_BEPS_3um · drift_smooth | 99.2% | 24.2% | +3.9% | Pass |

## Mixed scenario · discovery funnel for the selected policy

| Preset | Reached | Unmodified | Retained | Nominated |
|---|---:|---:|---:|---:|
| PTO_BEPS_1d3um | 1.35 | 1.35 | 1.35 | 1.35 |
| PTO_BEPS_1d7um | 2.90 | 2.90 | 2.70 | 2.65 |
| PTO_BEPS_3um | 0.80 | 0.80 | 0.80 | 0.75 |

The switching-center reference requires complete cycles and one midpoint crossing on each branch. Readings outside either oracle require independent physical review.

The paired intervals describe seed-to-seed variation within each map. The frozen configuration and switch-reference coverage are in the manifest.
