# GP kernel comparison

864 test episodes, 100 calls per episode. GP + QC and SLICO with texture use the same QC and budget.

| Scenario | Structure | Kernel | Role | AUC | Final regions | Accepted artifacts |
|---|---|---|---|---:|---:|---:|
| Mixed faults | GP + QC | m52_default | Original | 0.162 | 27.4% | 0.42 |
| Mixed faults | GP + QC | rbf_short | Selected | 0.171 | 28.6% | 0.36 |
| Mixed faults | SLICO + texture + GP + QC | m52_default | Original | 0.163 | 28.3% | 0.29 |
| Mixed faults | SLICO + texture + GP + QC | rbf_long | Selected | 0.176 | 27.8% | 0.28 |
| Replay without injection | GP + QC | m52_default | Original | 0.165 | 27.5% | 0.00 |
| Replay without injection | GP + QC | rbf_short | Selected | 0.158 | 28.4% | 0.00 |
| Replay without injection | SLICO + texture + GP + QC | m52_default | Original | 0.180 | 29.6% | 0.00 |
| Replay without injection | SLICO + texture + GP + QC | rbf_long | Selected | 0.182 | 29.4% | 0.00 |
| Linear drift | GP + QC | m52_default | Original | 0.157 | 25.6% | 8.31 |
| Linear drift | GP + QC | rbf_short | Selected | 0.150 | 26.3% | 8.57 |
| Linear drift | SLICO + texture + GP + QC | m52_default | Original | 0.169 | 28.0% | 8.72 |
| Linear drift | SLICO + texture + GP + QC | rbf_long | Selected | 0.181 | 28.7% | 8.39 |

Kernel selection used the development seeds. The test estimates apply to the three studied PTO maps. The CSV intervals use paired seed resampling.
