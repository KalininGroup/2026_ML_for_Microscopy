| method | IoU w/ GT | GT covered | centre dist (um) | defect capture | defect enrichment | capture pctile vs random |
|---|---|---|---|---|---|---|
| random (expectation, N=5000) | 0.163 | 0.247 | 15.4 | 0.113 | 0.99 | - |
| uniform 3x3 grid (mean tile) | 0.093 | 0.111 | 21.7 | 0.111 | 1.00 | - |
| SE-variance heuristic | 0.165 | 0.282 | 14.0 | 0.119 | 1.04 | 66.5 |
| correlative engine only (ROI priority) | 0.013 | 0.025 | 21.7 | 0.103 | 0.96 | 31.8 |
| engine + Claude agent (blind) [opus-5-5_eval_20261217-202818] (LEAKED: excluded) | 0.032 | 0.061 | 20.6 | 0.119 | 1.04 | 66.8 |
| engine + Claude agent (blind) [opus-5-5_eval1_20261217-213216] | 0.025 | 0.049 | 20.5 | 0.102 | 0.92 | 30.0 |
| engine + Claude agent (blind) [opus-5-5_eval2_20261217-213650] | 0.081 | 0.150 | 16.8 | 0.102 | 0.89 | 30.0 |
| (reference) hidden ground-truth box itself | 1.000 | 1.000 | 0.0 | 0.103 | 0.90 | 33.7 |
| (reference) stage-nominal box of the hidden scan | 0.025 | 0.050 | 19.4 | 0.112 | 0.98 | 54.6 |
