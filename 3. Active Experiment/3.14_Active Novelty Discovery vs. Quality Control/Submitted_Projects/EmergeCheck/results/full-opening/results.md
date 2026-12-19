# Benchmark results

**Exploratory follow-up.** After the generic score missed candidate regions on two presets, this run replaced the unsupervised distance with a one-sided utility derived from openings at three voltages. It is closer to the evaluator definition and was evaluated on the same recordings. These results do not constitute independent confirmation.

Profile **full** · 200 calls per episode · 20 seed(s) per preset and scenario

Discovery AUC is the mean fraction of reference regions discovered after calls 1 through the budget. An injected reading never counts as a true discovery, even inside a reference region.

| Scenario | Policy | AUC | Final fraction | Accepted injections | Repeats | Valid repeats |
|---|---|---:|---:|---:|---:|---:|
| Recorded replay | Random | 0.132 | 0.238 | 0.00 | 0.00 | 0.00 |
| Recorded replay | GP, no QC | 0.276 | 0.397 | 0.00 | 0.00 | 0.00 |
| Recorded replay | GP + spike filter | 0.288 | 0.438 | 0.00 | 0.00 | 0.00 |
| Recorded replay | GP + QC, no repeat | 0.234 | 0.359 | 0.00 | 0.00 | 0.00 |
| Recorded replay | GP + QC, threshold repeat | 0.227 | 0.356 | 0.00 | 7.23 | 0.00 |
| Recorded replay | GP + QC, selective repeat | 0.229 | 0.356 | 0.00 | 6.88 | 0.00 |
| Recorded replay | Selective repeat + image2 | 0.231 | 0.342 | 0.00 | 6.92 | 0.00 |
| Transient failures | Random | 0.131 | 0.233 | 19.65 | 0.00 | 0.00 |
| Transient failures | GP, no QC | 0.272 | 0.393 | 19.85 | 0.00 | 0.00 |
| Transient failures | GP + spike filter | 0.258 | 0.389 | 7.13 | 0.00 | 0.00 |
| Transient failures | GP + QC, no repeat | 0.251 | 0.369 | 1.92 | 0.00 | 0.00 |
| Transient failures | GP + QC, threshold repeat | 0.246 | 0.381 | 1.73 | 9.65 | 3.40 |
| Transient failures | GP + QC, selective repeat | 0.244 | 0.342 | 1.73 | 7.80 | 1.83 |
| Transient failures | Selective repeat + image2 | 0.239 | 0.361 | 2.03 | 7.85 | 1.98 |
| Transient + persistent | Random | 0.129 | 0.233 | 19.98 | 0.00 | 0.00 |
| Transient + persistent | GP, no QC | 0.262 | 0.400 | 19.98 | 0.00 | 0.00 |
| Transient + persistent | GP + spike filter | 0.288 | 0.410 | 10.73 | 0.00 | 0.00 |
| Transient + persistent | GP + QC, no repeat | 0.254 | 0.364 | 0.78 | 0.00 | 0.00 |
| Transient + persistent | GP + QC, threshold repeat | 0.246 | 0.355 | 0.68 | 8.23 | 1.95 |
| Transient + persistent | GP + QC, selective repeat | 0.256 | 0.362 | 0.72 | 7.23 | 1.37 |
| Transient + persistent | Selective repeat + image2 | 0.236 | 0.353 | 0.93 | 7.32 | 1.48 |
| Unseen drift | Random | 0.122 | 0.217 | 19.72 | 0.00 | 0.00 |
| Unseen drift | GP, no QC | 0.256 | 0.390 | 20.07 | 0.00 | 0.00 |
| Unseen drift | GP + spike filter | 0.273 | 0.408 | 20.55 | 0.00 | 0.00 |
| Unseen drift | GP + QC, no repeat | 0.221 | 0.340 | 17.42 | 0.00 | 0.00 |
| Unseen drift | GP + QC, threshold repeat | 0.225 | 0.353 | 17.10 | 7.30 | 0.95 |
| Unseen drift | GP + QC, selective repeat | 0.229 | 0.362 | 16.85 | 6.92 | 1.03 |
| Unseen drift | Selective repeat + image2 | 0.216 | 0.344 | 16.65 | 6.95 | 0.92 |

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
