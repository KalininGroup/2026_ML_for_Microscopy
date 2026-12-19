# GPU Queue #2: Expanded Lamella Closed-Loop Learning Curve (5 Folds × 5 Seeds, K ∈ [3, 5])

Runtime: `0s` | Device: `cuda` | Smoke: `False` | Zero holdout.

| Budget K | Strategy | Held-Out Seq Error | Δ vs Random (pp, 95% seq CI) | Macro-IoU |
|---:|---|---:|---|---:|
| 3 | `base` | 5.82% | — | 0.7831 |
| 3 | `random` | 4.55% | — | 0.8025 |
| 3 | `arrival` | 5.23% | +0.68 (+0.34 to +1.05) | 0.8010 |
| 3 | `mc_worst_1m` | 4.61% | +0.06 (-0.26 to +0.41) | 0.7954 |
| 3 | `mc_diverse_1m` | 4.34% | -0.22 (-0.55 to +0.11) | 0.7995 |
| 3 | `oracle` | 4.21% | -0.34 (-0.86 to +0.14) | 0.8085 |
| 5 | `base` | 5.82% | — | 0.7831 |
| 5 | `random` | 4.46% | — | 0.8099 |
| 5 | `arrival` | 4.49% | +0.03 (-0.21 to +0.31) | 0.8235 |
| 5 | `mc_worst_1m` | 3.91% | -0.55 (-1.06 to -0.09) | 0.8106 |
| 5 | `mc_diverse_1m` | 3.80% | -0.66 (-1.13 to -0.23) | 0.8121 |
| 5 | `oracle` | 3.94% | -0.52 (-1.20 to +0.03) | 0.8174 |
