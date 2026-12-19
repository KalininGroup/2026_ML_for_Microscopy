| method | folds | episodes | exact success (95% CI over volumes) | images per run | wrong stop | left area |
|---|---|---|---|---|---|---|
| Stop at start | 0,1,2,3,4 | 2560 | 0.2% (0.1-0.4) | 1.0 | 99.8% | 0.0% |
| Naive hill climb (high/low ratio) | 0 | 512 | 11.3% (3.5-21.5) | 24.5 | 60.4% | 28.3% |
| Mid-band hill climb (no classifier) | 0,1,2,3,4 | 2560 | 65.7% (55.0-75.8) | 19.5 | 34.3% | 0.0% |
| Defocus-pair jump, up to 4 rounds, no refine | 0 | 512 | 43.2% (18.8-69.3) | 11.5 | 56.1% | 0.8% |
| Jump + mid-band refine | 0,1,2,3,4 | 2560 | 78.8% (67.4-89.1) | 15.6 | 19.4% | 1.9% |
| PPO, retrained per fold (held-out, seed 0) | 0,1,2,3,4 | 2560 | 80.2% (72.2-87.1) | 22.7 | 18.9% | 0.8% |
| PPO, authors' bundle (saw test volumes)* | 0,1,2,3,4 | 2560 | 88.0% (81.5-93.2) | 21.6 | 10.6% | 1.4% |

Paired over shared start points (a - b; 95% CI over volumes):

| a - b | starts | success diff (points) | images diff per run | relative images | volumes a better / b better / tied | images when both succeed |
|---|---|---|---|---|---|---|
| pd_phys - rl_cv | 2560 | -1.5 (-11.1 to +7.0) | -7.15 (-9.07 to -5.42) | -31.5% | 23 / 9 / 8 | 15.34 vs 19.77 (n=1754) |
| pd_phys - rl | 2560 | -9.2 (-18.8 to -0.7) | -5.99 (-7.44 to -4.69) | -27.8% | 20 / 11 / 9 | 15.38 vs 19.42 (n=1888) |
| rl_cv - rl | 2560 | -7.7 (-11.6 to -4.4) | +1.16 (-0.07 to +2.42) | +5.4% | 6 / 27 / 7 | 19.90 vs 19.49 (n=1939) |
| pd_phys - phys_hill | 2560 | +13.0 (+8.4 to +18.2) | -3.91 (-4.81 to -3.01) | -20.1% | 28 / 4 / 8 | 15.30 vs 21.39 (n=1617) |
| pd_phys - rl_cv, folds 1-4 only | 2048 | -2.8 (-14.1 to +6.7) | -7.51 (-9.84 to -5.42) | -32.5% | 17 / 8 / 7 | 15.47 vs 19.70 (n=1360) |

Mean images by starting distance (L1 lattice steps; 10 = ten or more):

| method | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pd_phys | 11.0 | 11.6 | 14.2 | 14.5 | 14.9 | 15.4 | 15.3 | 15.7 | 16.5 | 16.6 | 17.1 |
| rl_cv | 17.0 | 14.8 | 18.4 | 19.5 | 20.7 | 21.0 | 22.4 | 23.4 | 24.6 | 26.5 | 28.0 |
| rl | 10.5 | 15.0 | 18.9 | 18.5 | 19.3 | 20.2 | 20.8 | 22.0 | 23.8 | 25.1 | 26.4 |
| episodes | 6 | 21 | 105 | 179 | 289 | 342 | 500 | 401 | 339 | 190 | 188 |

Exact success within an image budget (same runs; a run counts only if it stopped on the optimum having used at most that many images; 95% CI over volumes):

| method | 10 | 12 | 15 | 18 | 20 | 25 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|---|
| Jump + mid-band refine | 0.0% | 19.8% | 46.5% | 63.0% | 70.7% | 77.1% | 78.4% | 78.8% | 78.8% |
| Mid-band hill climb (no classifier) | 1.2% | 3.4% | 8.9% | 20.2% | 27.9% | 51.0% | 62.9% | 65.5% | 65.7% |
| PPO, retrained per fold (held-out, seed 0) | 1.8% | 6.4% | 20.9% | 38.0% | 49.2% | 67.7% | 73.9% | 77.8% | 80.2% |
| PPO, authors' bundle (saw test volumes)* | 2.6% | 7.4% | 22.3% | 40.6% | 52.0% | 73.6% | 82.4% | 85.9% | 88.0% |
| pd_phys - rl_cv (points) | -1.8 (-2.5 to -1.1) | +13.4 (+8.9 to +18.3) | +25.6 (+18.6 to +32.7) | +24.9 (+16.2 to +33.7) | +21.5 (+13.1 to +30.1) | +9.4 (+0.7 to +17.9) | +4.4 (-4.5 to +12.8) | +0.9 (-8.8 to +9.7) | -1.5 (-11.1 to +7.0) |
| pd_phys - rl (points) | -2.6 (-3.6 to -1.6) | +12.4 (+8.7 to +16.5) | +24.2 (+17.9 to +30.5) | +22.4 (+14.9 to +29.8) | +18.6 (+11.0 to +25.9) | +3.5 (-4.8 to +11.1) | -4.0 (-12.8 to +3.7) | -7.1 (-16.2 to +0.9) | -9.2 (-18.8 to -0.7) |
