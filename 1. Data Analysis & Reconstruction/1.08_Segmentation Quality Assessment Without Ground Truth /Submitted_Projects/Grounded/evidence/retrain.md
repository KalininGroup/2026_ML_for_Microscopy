# GPU Queue #2: Expanded Lamella Closed-Loop Learning Curve (5 Folds × 5 Seeds, K ∈ [10, 15, 20])

Runtime: `0s` | Device: `cuda` | Smoke: `False` | Zero holdout.

| Budget K | Strategy | Held-Out Seq Error | Δ vs Random (pp, 95% seq CI) | Macro-IoU |
|---:|---|---:|---|---:|
| 10 | `base` | 5.53% | — | 0.7741 |
| 10 | `random` | 3.75% | — | 0.8213 |
| 10 | `arrival` | 4.14% | +0.39 (+0.06 to +0.77) | 0.8192 |
| 10 | `mc_worst_1m` | 3.27% | -0.48 (-0.79 to -0.20) | 0.8247 |
| 10 | `mc_diverse_1m` | 3.05% | -0.70 (-1.01 to -0.41) | 0.8301 |
| 10 | `oracle` | 3.75% | +0.00 (-0.37 to +0.37) | 0.8204 |
| 15 | `base` | 5.53% | — | 0.7741 |
| 15 | `random` | 3.58% | — | 0.8276 |
| 15 | `arrival` | 3.74% | +0.16 (-0.10 to +0.45) | 0.8208 |
| 15 | `mc_worst_1m` | 3.16% | -0.43 (-0.72 to -0.14) | 0.8315 |
| 15 | `mc_diverse_1m` | 3.06% | -0.53 (-0.81 to -0.27) | 0.8431 |
| 15 | `oracle` | 3.34% | -0.25 (-0.62 to +0.10) | 0.8309 |
| 20 | `base` | 5.53% | — | 0.7741 |
| 20 | `random` | 3.46% | — | 0.8323 |
| 20 | `arrival` | 3.51% | +0.05 (-0.22 to +0.31) | 0.8289 |
| 20 | `mc_worst_1m` | 3.04% | -0.42 (-0.74 to -0.11) | 0.8431 |
| 20 | `mc_diverse_1m` | 2.99% | -0.47 (-0.83 to -0.16) | 0.8471 |
| 20 | `oracle` | 3.05% | -0.41 (-0.83 to -0.04) | 0.8411 |
