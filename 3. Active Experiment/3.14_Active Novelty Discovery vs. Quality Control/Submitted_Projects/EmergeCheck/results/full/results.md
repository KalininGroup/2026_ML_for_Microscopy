# Benchmark results

Profile **full** · 200 calls per episode · 20 seed(s) per preset and scenario

Discovery AUC is the mean fraction of reference regions discovered after calls 1 through the budget. An injected reading never counts as a true discovery, even inside a reference region.

| Scenario | Policy | AUC | Final fraction | Accepted injections | Repeats | Valid repeats |
|---|---|---:|---:|---:|---:|---:|
| Recorded replay | Random | 0.012 | 0.042 | 0.00 | 0.00 | 0.00 |
| Recorded replay | GP, no QC | 0.096 | 0.167 | 0.00 | 0.00 | 0.00 |
| Recorded replay | GP + spike filter | 0.105 | 0.167 | 0.00 | 0.00 | 0.00 |
| Recorded replay | GP + QC, no repeat | 0.102 | 0.158 | 0.00 | 0.00 | 0.00 |
| Recorded replay | GP + QC, threshold repeat | 0.101 | 0.158 | 0.00 | 8.82 | 0.00 |
| Recorded replay | GP + QC, selective repeat | 0.101 | 0.158 | 0.00 | 5.85 | 0.00 |
| Recorded replay | Selective repeat + image2 | 0.098 | 0.183 | 0.00 | 6.30 | 0.00 |
| Transient failures | Random | 0.012 | 0.042 | 19.65 | 0.00 | 0.00 |
| Transient failures | GP, no QC | 0.093 | 0.158 | 19.78 | 0.00 | 0.00 |
| Transient failures | GP + spike filter | 0.101 | 0.167 | 6.58 | 0.00 | 0.00 |
| Transient failures | GP + QC, no repeat | 0.095 | 0.158 | 1.93 | 0.00 | 0.00 |
| Transient failures | GP + QC, threshold repeat | 0.097 | 0.150 | 1.83 | 10.60 | 3.52 |
| Transient failures | GP + QC, selective repeat | 0.097 | 0.158 | 1.95 | 7.42 | 1.65 |
| Transient failures | Selective repeat + image2 | 0.095 | 0.175 | 1.88 | 7.33 | 1.75 |
| Transient + persistent | Random | 0.012 | 0.042 | 19.98 | 0.00 | 0.00 |
| Transient + persistent | GP, no QC | 0.081 | 0.158 | 16.63 | 0.00 | 0.00 |
| Transient + persistent | GP + spike filter | 0.096 | 0.167 | 9.58 | 0.00 | 0.00 |
| Transient + persistent | GP + QC, no repeat | 0.084 | 0.142 | 0.98 | 0.00 | 0.00 |
| Transient + persistent | GP + QC, threshold repeat | 0.092 | 0.167 | 1.35 | 9.87 | 2.28 |
| Transient + persistent | GP + QC, selective repeat | 0.090 | 0.158 | 1.15 | 7.08 | 1.40 |
| Transient + persistent | Selective repeat + image2 | 0.097 | 0.167 | 0.95 | 6.87 | 1.13 |
| Unseen drift | Random | 0.012 | 0.042 | 19.72 | 0.00 | 0.00 |
| Unseen drift | GP, no QC | 0.074 | 0.133 | 20.82 | 0.00 | 0.00 |
| Unseen drift | GP + spike filter | 0.079 | 0.158 | 19.60 | 0.00 | 0.00 |
| Unseen drift | GP + QC, no repeat | 0.075 | 0.125 | 19.08 | 0.00 | 0.00 |
| Unseen drift | GP + QC, threshold repeat | 0.077 | 0.125 | 18.73 | 8.83 | 1.13 |
| Unseen drift | GP + QC, selective repeat | 0.075 | 0.125 | 18.55 | 6.37 | 0.90 |
| Unseen drift | Selective repeat + image2 | 0.093 | 0.142 | 18.00 | 6.55 | 0.82 |

## Held-out matched readings

Average precision and Brier scores reweight the counterfactual panel to 10% injection prevalence.

| Preset | Injected family | Average precision | ROC AUC | Valid retention |
|---|---|---:|---:|---:|
| PTO_BEPS_1d3um | spikes | 0.879 | 0.962 | 0.996 |
| PTO_BEPS_1d3um | low_snr | 0.962 | 0.991 | 0.996 |
| PTO_BEPS_1d3um | contact_loss | 1.000 | 1.000 | 0.996 |
| PTO_BEPS_1d3um | clipping | 1.000 | 1.000 | 0.996 |
| PTO_BEPS_1d3um | drift | 0.083 | 0.359 | 0.996 |
| PTO_BEPS_1d7um | spikes | 0.288 | 0.810 | 0.547 |
| PTO_BEPS_1d7um | low_snr | 0.715 | 0.945 | 0.547 |
| PTO_BEPS_1d7um | contact_loss | 0.807 | 0.987 | 0.547 |
| PTO_BEPS_1d7um | clipping | 0.783 | 0.983 | 0.547 |
| PTO_BEPS_1d7um | drift | 0.091 | 0.446 | 0.547 |
| PTO_BEPS_3um | spikes | 0.715 | 0.957 | 0.984 |
| PTO_BEPS_3um | low_snr | 0.893 | 0.986 | 0.984 |
| PTO_BEPS_3um | contact_loss | 0.989 | 0.999 | 0.984 |
| PTO_BEPS_3um | clipping | 0.949 | 0.997 | 0.984 |
| PTO_BEPS_3um | drift | 0.075 | 0.351 | 0.984 |

Paired intervals and per-preset effects are in `paired_differences.csv`. They describe seed-to-seed variation conditional on the recorded presets. A one-seed smoke run omits intervals.
