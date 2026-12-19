# External PZT transfer · 10.5281/zenodo.1482091

Simulator-selected policy **gp_qc**, fitted on PTO before scoring PZT. The 60 × 60 field supplies 9 opening-reference regions and 4 switching-center regions.

Coordinate-only comparison across 20 paired seeds in one external field. Reference maps are published derived observables. The faults are injected and no real remediations are available.

| Scenario | Arm | Opening AUC | Final opening fraction | Center AUC | Accepted artifacts |
|---|---|---:|---:|---:|---:|
| replay | ungated_gp | 0.175 | 0.328 | 0.000 | 0.00 |
| replay | maximin | 0.213 | 0.411 | 0.000 | 0.00 |
| replay | selected | 0.175 | 0.328 | 0.000 | 0.00 |
| external_mixed | ungated_gp | 0.202 | 0.361 | 0.000 | 20.40 |
| external_mixed | maximin | 0.196 | 0.356 | 0.000 | 9.35 |
| external_mixed | selected | 0.159 | 0.311 | 0.000 | 10.00 |
