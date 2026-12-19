# Unseen-fault study · quality gate without one fault family

Profile **full** · 200 calls · seeds 61001–61020 · leave-one-map-out on the three PTO recordings

The published gate learned all four synthetic families. Each blind gate is the same model refitted without one of them. "Unseen" still means a synthetic fault from this project's generator, not a real instrument fault. A pilot preceded this protocol, so the offline part is a check of a known effect.

The published and ungated arms reproduce 120 archived mixed-fault episodes (`reproduction.csv`).

## Offline panel

Share of faulty readings accepted, rejected and left inconclusive, and share of clean readings kept. Each cell is seen → unseen, in percent, on identical readings. Pooled is the mean of the maps (`offline.csv`).

| Family | Map | Accepted | Rejected | Inconclusive | Clean kept |
|---|---|---:|---:|---:|---:|
| spikes | 1d3um | 31.2 → 100.0 | 22.7 → 0.0 | 46.1 → 0.0 | 99.6 → 100.0 |
| spikes | 1d7um | 9.0 → 73.4 | 32.4 → 13.7 | 58.6 → 12.9 | 54.7 → 78.1 |
| spikes | 3um | 31.6 → 99.2 | 14.5 → 0.4 | 53.9 → 0.4 | 98.4 → 99.2 |
| spikes | pooled | 24.0 → 90.9 | 23.2 → 4.7 | 52.9 → 4.4 | 84.2 → 92.4 |
| low_snr | 1d3um | 14.1 → 64.1 | 60.5 → 1.2 | 25.4 → 34.8 | 99.6 → 98.8 |
| low_snr | 1d7um | 1.2 → 37.9 | 81.6 → 15.6 | 17.2 → 46.5 | 54.7 → 85.9 |
| low_snr | 3um | 17.6 → 65.2 | 57.0 → 4.3 | 25.4 → 30.5 | 98.4 → 98.8 |
| low_snr | pooled | 10.9 → 55.7 | 66.4 → 7.0 | 22.7 → 37.2 | 84.2 → 94.5 |
| contact_loss | 1d3um | 0.0 → 0.0 | 100.0 → 86.7 | 0.0 → 13.3 | 99.6 → 99.2 |
| contact_loss | 1d7um | 0.0 → 0.0 | 100.0 → 100.0 | 0.0 → 0.0 | 54.7 → 55.5 |
| contact_loss | 3um | 0.0 → 0.0 | 100.0 → 100.0 | 0.0 → 0.0 | 98.4 → 98.0 |
| contact_loss | pooled | 0.0 → 0.0 | 100.0 → 95.6 | 0.0 → 4.4 | 84.2 → 84.2 |
| clipping | 1d3um | 0.0 → 94.9 | 100.0 → 0.4 | 0.0 → 4.7 | 99.6 → 99.2 |
| clipping | 1d7um | 0.0 → 52.3 | 99.6 → 15.2 | 0.4 → 32.4 | 54.7 → 59.4 |
| clipping | 3um | 0.0 → 98.4 | 100.0 → 0.8 | 0.0 → 0.8 | 98.4 → 98.0 |
| clipping | pooled | 0.0 → 81.9 | 99.9 → 5.5 | 0.1 → 12.6 | 84.2 → 85.5 |

Accepted share, lowest to highest map, against the pilot ranges recorded in `protocol.json`.

| Family | Pilot seen | Seen | Pilot unseen | Unseen |
|---|---:|---:|---:|---:|
| spikes | 10–28% | 9–32% | 79–100% | 73–100% |
| low_snr | 2–19% | 1–18% | 36–70% | 38–65% |
| contact_loss | 0–0% | 0–0% | 0–0% | 0–0% |
| clipping | 0–0% | 0–0% | 60–98% | 52–98% |

## Closed loop with a single fault family

In each scenario 10% of the readings carry that family. Means per episode, pooled over maps (`means.csv`).

| Family | Policy | Calls on faults | Accepted artifacts | Artifacts nominated | Discovery AUC | Final regions (%) |
|---|---|---:|---:|---:|---:|---:|
| spikes | Published GP + QC | 19.15 | 4.90 | 1.78 | 0.249 | 38.7 |
| spikes | GP + QC blind to the family | 20.03 | 18.42 | 7.32 | 0.281 | 42.7 |
| spikes | GP, no QC | 19.68 | 19.68 | 8.18 | 0.274 | 41.7 |
| low_snr | Published GP + QC | 20.17 | 2.57 | 0.48 | 0.248 | 38.3 |
| low_snr | GP + QC blind to the family | 20.77 | 12.48 | 1.12 | 0.263 | 41.0 |
| low_snr | GP, no QC | 20.17 | 20.17 | 1.15 | 0.265 | 43.2 |
| contact_loss | Published GP + QC | 21.55 | 0.00 | 0.00 | 0.266 | 39.2 |
| contact_loss | GP + QC blind to the family | 20.83 | 0.00 | 0.00 | 0.267 | 40.0 |
| contact_loss | GP, no QC | 20.57 | 20.57 | 0.15 | 0.218 | 35.8 |
| clipping | Published GP + QC | 20.27 | 0.00 | 0.00 | 0.241 | 36.0 |
| clipping | GP + QC blind to the family | 20.27 | 16.52 | 7.57 | 0.245 | 35.6 |
| clipping | GP, no QC | 20.18 | 20.18 | 10.17 | 0.258 | 36.9 |

Paired differences, mean and 95% interval over seeds shared across maps (`paired.csv`).

| Family | Comparison | Accepted artifacts | Artifacts nominated | Discovery AUC | Final regions (fraction) |
|---|---|---:|---:|---:|---:|
| spikes | GP + QC blind to the family − Published GP + QC | +13.52 [+12.27, +14.70] | +5.53 [+4.67, +6.35] | +0.032 [+0.001, +0.062] | +0.040 [-0.010, +0.090] |
| spikes | GP + QC blind to the family − GP, no QC | -1.27 [-1.90, -0.58] | -0.87 [-1.23, -0.50] | +0.006 [-0.013, +0.029] | +0.010 [-0.017, +0.041] |
| spikes | Published GP + QC − GP, no QC | -14.78 [-16.08, -13.55] | -6.40 [-7.17, -5.63] | -0.026 [-0.059, +0.007] | -0.031 [-0.087, +0.025] |
| low_snr | GP + QC blind to the family − Published GP + QC | +9.92 [+9.08, +10.70] | +0.63 [+0.35, +0.87] | +0.015 [-0.010, +0.038] | +0.026 [-0.023, +0.077] |
| low_snr | GP + QC blind to the family − GP, no QC | -7.68 [-8.88, -6.57] | -0.03 [-0.33, +0.27] | -0.003 [-0.038, +0.034] | -0.023 [-0.087, +0.044] |
| low_snr | Published GP + QC − GP, no QC | -17.60 [-18.67, -16.47] | -0.67 [-0.95, -0.40] | -0.017 [-0.055, +0.024] | -0.049 [-0.115, +0.018] |
| contact_loss | GP + QC blind to the family − Published GP + QC | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.001 [-0.017, +0.018] | +0.008 [-0.026, +0.039] |
| contact_loss | GP + QC blind to the family − GP, no QC | -20.57 [-21.38, -19.73] | -0.15 [-0.27, -0.05] | +0.049 [+0.014, +0.084] | +0.042 [-0.020, +0.105] |
| contact_loss | Published GP + QC − GP, no QC | -20.57 [-21.35, -19.73] | -0.15 [-0.27, -0.05] | +0.048 [+0.016, +0.079] | +0.035 [-0.023, +0.090] |
| clipping | GP + QC blind to the family − Published GP + QC | +16.52 [+15.35, +17.70] | +7.57 [+7.00, +8.07] | +0.004 [-0.028, +0.038] | -0.004 [-0.071, +0.060] |
| clipping | GP + QC blind to the family − GP, no QC | -3.67 [-4.97, -2.52] | -2.60 [-3.35, -1.85] | -0.014 [-0.042, +0.017] | -0.013 [-0.059, +0.033] |
| clipping | Published GP + QC − GP, no QC | -20.18 [-21.83, -18.70] | -10.17 [-11.08, -9.30] | -0.018 [-0.039, +0.005] | -0.009 [-0.069, +0.058] |

The same cost of blindness by map, blind gate minus published gate.

| Family | Map | Accepted artifacts | Artifacts nominated | Discovery AUC | Final regions (fraction) |
|---|---|---:|---:|---:|---:|
| spikes | 1d3um | +13.75 [+12.20, +15.20] | +6.65 [+5.20, +8.15] | +0.007 [-0.065, +0.073] | +0.100 [-0.025, +0.225] |
| spikes | 1d7um | +12.60 [+10.95, +14.35] | +3.55 [+2.60, +4.50] | +0.061 [+0.023, +0.099] | +0.021 [-0.057, +0.100] |
| spikes | 3um | +14.20 [+12.00, +16.20] | +6.40 [+5.15, +7.60] | +0.028 [-0.011, +0.070] | +0.000 [-0.058, +0.067] |
| low_snr | 1d3um | +10.85 [+9.20, +12.40] | +1.20 [+0.65, +1.75] | -0.018 [-0.077, +0.032] | +0.025 [-0.100, +0.150] |
| low_snr | 1d7um | +8.70 [+7.35, +10.05] | +0.20 [-0.05, +0.50] | +0.076 [+0.033, +0.120] | +0.079 [-0.000, +0.171] |
| low_snr | 3um | +10.20 [+8.40, +11.95] | +0.50 [+0.05, +0.90] | -0.014 [-0.047, +0.020] | -0.025 [-0.100, +0.058] |
| contact_loss | 1d3um | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.002 [-0.008, +0.001] | +0.000 [-0.075, +0.075] |
| contact_loss | 1d7um | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.003 [-0.051, +0.059] | +0.014 [-0.071, +0.100] |
| contact_loss | 3um | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.002 [-0.012, +0.017] | +0.008 [+0.000, +0.025] |
| clipping | 1d3um | +18.80 [+16.75, +20.85] | +10.85 [+9.70, +12.00] | +0.022 [-0.026, +0.076] | -0.025 [-0.150, +0.100] |
| clipping | 1d7um | +9.65 [+8.45, +10.80] | +2.45 [+1.80, +3.15] | -0.052 [-0.114, +0.013] | -0.036 [-0.114, +0.043] |
| clipping | 3um | +21.10 [+19.20, +22.90] | +9.40 [+8.35, +10.40] | +0.041 [-0.007, +0.091] | +0.050 [-0.033, +0.142] |

## Faults in bursts

Both scenarios use all four families at 10% prevalence. In `burst` a run of calls shares one family and lasts 10 calls on average. Realized prevalence varies between episodes, so read accepted artifacts next to calls on faults. Pooled over maps.

| Scenario | Policy | Calls on faults | Accepted artifacts | Artifacts nominated | Discovery AUC | Final regions (%) |
|---|---|---:|---:|---:|---:|---:|
| transient | Published GP + QC | 20.97 | 1.68 | 0.50 | 0.250 | 37.0 |
| transient | GP, no QC | 21.02 | 21.02 | 4.78 | 0.267 | 41.3 |
| burst | Published GP + QC | 19.95 | 1.40 | 0.48 | 0.244 | 37.2 |
| burst | GP, no QC | 19.95 | 19.95 | 5.72 | 0.250 | 41.4 |

Published gate minus ungated GP within each scenario, then burst minus transient within each policy.

| Comparison | Map | Accepted artifacts | Artifacts nominated | Discovery AUC | Final regions (fraction) |
|---|---|---:|---:|---:|---:|
| Published − ungated, transient | 1d3um | -19.00 [-21.65, -16.40] | -4.85 [-6.00, -3.75] | -0.038 [-0.101, +0.020] | -0.150 [-0.275, -0.025] |
| Published − ungated, burst | 1d3um | -15.00 [-22.10, -9.30] | -5.45 [-8.85, -2.45] | +0.008 [-0.037, +0.059] | -0.075 [-0.200, +0.050] |
| Burst − transient, Published GP + QC | 1d3um | -0.20 [-1.40, +1.10] | +0.10 [-0.50, +0.80] | -0.010 [-0.076, +0.047] | +0.025 [-0.075, +0.125] |
| Burst − transient, GP, no QC | 1d3um | -4.20 [-10.90, +3.55] | +0.70 [-3.05, +4.65] | -0.057 [-0.123, +0.004] | -0.050 [-0.175, +0.075] |
| Published − ungated, transient | 1d7um | -20.55 [-22.65, -18.50] | -4.05 [-4.95, -3.25] | -0.019 [-0.062, +0.027] | +0.021 [-0.050, +0.086] |
| Published − ungated, burst | 1d7um | -23.90 [-31.55, -16.20] | -7.35 [-11.15, -4.00] | -0.041 [-0.096, +0.018] | -0.043 [-0.129, +0.043] |
| Burst − transient, Published GP + QC | 1d7um | -0.45 [-1.10, +0.15] | +0.05 [-0.15, +0.25] | -0.022 [-0.068, +0.023] | -0.036 [-0.114, +0.043] |
| Burst − transient, GP, no QC | 1d7um | +2.90 [-5.40, +11.80] | +3.35 [-0.40, +7.65] | -0.000 [-0.043, +0.040] | +0.029 [-0.036, +0.086] |
| Published − ungated, transient | 3um | -18.45 [-20.05, -16.85] | -3.95 [-4.95, -2.90] | +0.007 [-0.029, +0.039] | -0.000 [-0.067, +0.058] |
| Published − ungated, burst | 3um | -16.75 [-22.65, -11.05] | -2.90 [-4.70, -1.30] | +0.015 [-0.025, +0.054] | -0.008 [-0.083, +0.067] |
| Burst − transient, Published GP + QC | 3um | -0.20 [-1.60, +1.40] | -0.20 [-0.80, +0.45] | +0.016 [-0.032, +0.058] | +0.017 [-0.058, +0.092] |
| Burst − transient, GP, no QC | 3um | -1.90 [-8.15, +5.20] | -1.25 [-3.35, +0.90] | +0.007 [-0.043, +0.053] | +0.025 [-0.058, +0.108] |
| Published − ungated, transient | pooled | -19.33 [-20.38, -18.27] | -4.28 [-4.85, -3.73] | -0.017 [-0.043, +0.008] | -0.043 [-0.101, +0.012] |
| Published − ungated, burst | pooled | -18.55 [-22.38, -15.02] | -5.23 [-7.03, -3.62] | -0.006 [-0.032, +0.020] | -0.042 [-0.102, +0.014] |
| Burst − transient, Published GP + QC | pooled | -0.28 [-0.87, +0.32] | -0.02 [-0.33, +0.33] | -0.006 [-0.032, +0.020] | +0.002 [-0.052, +0.052] |
| Burst − transient, GP, no QC | pooled | -1.07 [-5.12, +3.17] | +0.93 [-0.98, +2.98] | -0.017 [-0.049, +0.016] | +0.001 [-0.064, +0.062] |

## Limits

- Intervals resample seeds on three fixed recordings. They describe trajectory and fault variation and are not evidence of generalization to new samples.
- Outside `burst`, a fault depends on position and attempt, so paired arms meet the same fault at the same position. In `burst` it depends on the call index: paired arms share the fault timeline and call count, and meet those faults at different positions.
- Removing a family also gives the remaining ones more training examples, and model selection may pick another classifier. Both are part of the measured difference; `offline.csv` names the classifier.
- Reference regions are operational rarity targets. Comparisons are not corrected for multiplicity.
