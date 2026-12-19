# GP kernel comparison

1152 test episodes, 200 calls per episode. GP + QC and SLICO with texture use the same QC and budget.

| Scenario | Structure | Kernel | Role | AUC | Final regions | Accepted artifacts |
|---|---|---|---|---:|---:|---:|
| Mixed faults | GP + QC | m52_default | Original | 0.244 | 38.2% | 0.82 |
| Mixed faults | GP + QC | rbf_short | Selected | 0.245 | 39.6% | 0.65 |
| Mixed faults | SLICO + texture + GP + QC | m52_default | Original | 0.241 | 36.7% | 0.92 |
| Mixed faults | SLICO + texture + GP + QC | rbf_long | Selected | 0.227 | 34.0% | 0.88 |
| Replay without injection | GP + QC | m52_default | Original | 0.253 | 37.7% | 0.00 |
| Replay without injection | GP + QC | rbf_short | Selected | 0.230 | 37.0% | 0.00 |
| Replay without injection | SLICO + texture + GP + QC | m52_default | Original | 0.246 | 39.7% | 0.00 |
| Replay without injection | SLICO + texture + GP + QC | rbf_long | Selected | 0.247 | 35.7% | 0.00 |
| Step drift | GP + QC | m52_default | Original | 0.236 | 38.5% | 17.22 |
| Step drift | GP + QC | rbf_short | Selected | 0.209 | 34.6% | 17.44 |
| Step drift | SLICO + texture + GP + QC | m52_default | Original | 0.227 | 36.0% | 17.36 |
| Step drift | SLICO + texture + GP + QC | rbf_long | Selected | 0.246 | 35.4% | 17.03 |
| Smooth drift | GP + QC | m52_default | Original | 0.226 | 34.0% | 18.97 |
| Smooth drift | GP + QC | rbf_short | Selected | 0.235 | 36.8% | 17.14 |
| Smooth drift | SLICO + texture + GP + QC | m52_default | Original | 0.244 | 36.8% | 18.19 |
| Smooth drift | SLICO + texture + GP + QC | rbf_long | Selected | 0.230 | 33.2% | 17.90 |

Kernel selection used the development seeds. The test estimates apply to the three studied PTO maps. The CSV intervals use paired seed resampling.
