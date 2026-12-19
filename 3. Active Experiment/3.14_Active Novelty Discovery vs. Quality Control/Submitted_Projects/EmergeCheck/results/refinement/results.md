# Refinement study · amplitude-free QC and spent rejections

Profile **full** · 200 calls · confirmation seeds 52001–52020 · leave-one-map-out on the three PTO recordings

**Decision.** No candidate meets every promotion margin. The published GP + QC stays the default. The switches are opt-in and the archived benchmark reproduces exactly with both off.

The candidates came from two observations in the archived logs. The published gate abstains on about a third of the calls on the 1.7 µm map, and it spends more calls on injected faults than the ungated control. Exploratory runs on the benchmark seeds and on scratch seeds 27001–27020 shaped the candidates. The confirmation seeds were first used here.

## Mixed faults

| Policy | Discovery AUC | Final regions (%) | Accepted artifacts | Calls on injected faults | Inconclusive calls | Artifacts nominated |
|---|---:|---:|---:|---:|---:|---:|
| Published GP + QC | 0.236 | 35.8 | 1.07 | 26.13 | 23.5 | 0.40 |
| GP, no QC | 0.299 | 42.0 | 16.38 | 16.38 | 0.0 | 4.77 |
| Rejections spend the bonus | 0.231 | 38.0 | 1.07 | 14.07 | 23.2 | 0.27 |
| Amplitude-free QC | 0.257 | 37.2 | 1.48 | 24.43 | 13.4 | 0.45 |
| Amplitude-free QC + spent rejections | 0.265 | 39.6 | 1.48 | 14.05 | 12.3 | 0.42 |

Paired differences under mixed faults, mean and 95% interval over seeds shared across maps.

| Comparison | Discovery AUC | Final regions | Accepted artifacts | Calls on injected faults |
|---|---:|---:|---:|---:|
| Rejections spend the bonus − Published GP + QC | -0.006 [-0.029, +0.019] | +0.022 [-0.027, +0.074] | -0.00 [-0.20, +0.23] | -12.07 [-17.65, -6.82] |
| Amplitude-free QC − Published GP + QC | +0.021 [-0.000, +0.040] | +0.014 [-0.012, +0.040] | +0.42 [+0.15, +0.72] | -1.70 [-2.97, -0.52] |
| Amplitude-free QC + spent rejections − Published GP + QC | +0.029 [-0.005, +0.064] | +0.038 [-0.029, +0.100] | +0.42 [+0.12, +0.70] | -12.08 [-17.80, -6.65] |
| Published GP + QC − GP, no QC | -0.063 [-0.086, -0.042] | -0.062 [-0.116, -0.006] | -15.32 [-17.75, -13.23] | +9.75 [+5.35, +14.47] |
| Rejections spend the bonus − GP, no QC | -0.068 [-0.098, -0.038] | -0.040 [-0.087, +0.008] | -15.32 [-17.65, -13.23] | -2.32 [-4.67, -0.18] |
| Amplitude-free QC − GP, no QC | -0.042 [-0.068, -0.015] | -0.048 [-0.090, -0.003] | -14.90 [-17.32, -12.77] | +8.05 [+4.02, +12.47] |
| Amplitude-free QC + spent rejections − GP, no QC | -0.034 [-0.073, +0.006] | -0.023 [-0.083, +0.036] | -14.90 [-17.22, -12.92] | -2.33 [-4.93, -0.28] |
| Amplitude-free QC + spent rejections − Amplitude-free QC | +0.008 [-0.028, +0.044] | +0.024 [-0.039, +0.087] | -0.00 [-0.32, +0.33] | -10.38 [-15.62, -5.58] |

## Every scenario

Means per episode. The last column gives the paired AUC difference from the published policy.

| Scenario | Policy | Discovery AUC | Final regions (%) | Accepted artifacts | AUC − published |
|---|---|---:|---:|---:|---:|
| replay | Published GP + QC | 0.251 | 38.8 | 0.00 | — |
| replay | GP, no QC | 0.284 | 39.7 | 0.00 | +0.033 [+0.009, +0.057] |
| replay | Rejections spend the bonus | 0.236 | 36.9 | 0.00 | -0.015 [-0.032, +0.001] |
| replay | Amplitude-free QC | 0.278 | 40.4 | 0.00 | +0.027 [+0.013, +0.040] |
| replay | Amplitude-free QC + spent rejections | 0.274 | 40.2 | 0.00 | +0.022 [-0.001, +0.045] |
| transient | Published GP + QC | 0.245 | 38.1 | 1.68 | — |
| transient | GP, no QC | 0.261 | 38.8 | 20.07 | +0.016 [-0.013, +0.044] |
| transient | Rejections spend the bonus | 0.206 | 34.8 | 1.93 | -0.039 [-0.062, -0.018] |
| transient | Amplitude-free QC | 0.266 | 39.8 | 2.62 | +0.021 [-0.004, +0.044] |
| transient | Amplitude-free QC + spent rejections | 0.243 | 40.4 | 2.37 | -0.003 [-0.021, +0.016] |
| mixed | Published GP + QC | 0.236 | 35.8 | 1.07 | — |
| mixed | GP, no QC | 0.299 | 42.0 | 16.38 | +0.063 [+0.042, +0.086] |
| mixed | Rejections spend the bonus | 0.231 | 38.0 | 1.07 | -0.006 [-0.029, +0.019] |
| mixed | Amplitude-free QC | 0.257 | 37.2 | 1.48 | +0.021 [-0.000, +0.040] |
| mixed | Amplitude-free QC + spent rejections | 0.265 | 39.6 | 1.48 | +0.029 [-0.005, +0.064] |
| drift_step_holdout | Published GP + QC | 0.235 | 36.2 | 16.85 | — |
| drift_step_holdout | GP, no QC | 0.255 | 40.2 | 19.08 | +0.019 [-0.013, +0.055] |
| drift_step_holdout | Rejections spend the bonus | 0.213 | 33.0 | 17.38 | -0.023 [-0.036, -0.010] |
| drift_step_holdout | Amplitude-free QC | 0.246 | 37.7 | 19.15 | +0.010 [-0.013, +0.031] |
| drift_step_holdout | Amplitude-free QC + spent rejections | 0.232 | 36.6 | 19.23 | -0.003 [-0.023, +0.015] |
| drift_smooth_holdout | Published GP + QC | 0.255 | 41.5 | 17.45 | — |
| drift_smooth_holdout | GP, no QC | 0.265 | 41.3 | 19.52 | +0.010 [-0.020, +0.038] |
| drift_smooth_holdout | Rejections spend the bonus | 0.245 | 38.9 | 17.93 | -0.010 [-0.025, +0.005] |
| drift_smooth_holdout | Amplitude-free QC | 0.271 | 40.0 | 19.78 | +0.015 [-0.001, +0.032] |
| drift_smooth_holdout | Amplitude-free QC + spent rejections | 0.275 | 39.6 | 19.47 | +0.020 [+0.001, +0.039] |

## Final regions found by map · mixed faults

| Policy | 1d3um | 1d7um | 3um |
|---|---:|---:|---:|
| Published GP + QC | 55.0 | 35.7 | 16.7 |
| GP, no QC | 62.5 | 44.3 | 19.2 |
| Rejections spend the bonus | 65.0 | 30.7 | 18.3 |
| Amplitude-free QC | 55.0 | 40.0 | 16.7 |
| Amplitude-free QC + spent rejections | 62.5 | 36.4 | 20.0 |

## Quality gate on the held-out panel

Readings without an injected fault that pass the gate, and injected readings that pass it. Each map is scored by the model fitted on the other two.

| Map | QC | Clean readings kept | Reference-region readings kept | Spikes | Low SNR | Contact loss | Clipping | Step drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1d3um | previous | 99.6% | 100.0% | 31% | 14% | 0% | 0% | 100% |
| 1d3um | amplitude_free | 99.6% | 100.0% | 29% | 23% | 0% | 0% | 100% |
| 1d7um | previous | 54.7% | 53.4% | 9% | 1% | 0% | 0% | 71% |
| 1d7um | amplitude_free | 83.2% | 79.3% | 17% | 9% | 0% | 9% | 95% |
| 3um | previous | 98.4% | 100.0% | 32% | 18% | 0% | 0% | 99% |
| 3um | amplitude_free | 98.4% | 100.0% | 29% | 25% | 0% | 0% | 99% |

## Promotion gate

Margins from the earlier improvement tests: paired AUC lower bound above zero under mixed faults, AUC loss of at most 0.02 in every scenario, at most 0.25 additional accepted artifacts per episode under mixed faults, and at most 5 points of retention loss on the panel.

| Candidate | AUC lower bound > 0 | AUC within margin everywhere | Artifacts within margin | Retention within margin | Promote |
|---|---|---|---|---|---|
| Rejections spend the bonus | No | No | Yes | Yes | No |
| Amplitude-free QC | No | Yes | No | Yes | No |
| Amplitude-free QC + spent rejections | No | Yes | No | Yes | No |

## PZT transfer

40 paired cases on the public PZT field with models fitted on PTO only. The injected mix includes three drift families, which neither gate detects.

| Scenario | Policy | Opening AUC | Final opening regions (%) | Accepted artifacts |
|---|---|---:|---:|---:|
| external_mixed | Amplitude-free QC | 0.169 | 33.9 | 9.40 |
| external_mixed | Amplitude-free QC + spent rejections | 0.191 | 36.7 | 9.60 |
| external_mixed | Published GP + QC | 0.159 | 31.1 | 10.00 |
| external_mixed | Rejections spend the bonus | 0.190 | 34.4 | 10.20 |
| external_mixed | GP, no QC | 0.202 | 36.1 | 20.40 |
| replay | Amplitude-free QC | 0.175 | 32.8 | 0.00 |
| replay | Amplitude-free QC + spent rejections | 0.175 | 32.8 | 0.00 |
| replay | Published GP + QC | 0.175 | 32.8 | 0.00 |
| replay | Rejections spend the bonus | 0.175 | 32.8 | 0.00 |
| replay | GP, no QC | 0.175 | 32.8 | 0.00 |

New seeds vary trajectories and injected faults on the same three PTO recordings, which informed all earlier development. Reference regions are operational rarity targets.
