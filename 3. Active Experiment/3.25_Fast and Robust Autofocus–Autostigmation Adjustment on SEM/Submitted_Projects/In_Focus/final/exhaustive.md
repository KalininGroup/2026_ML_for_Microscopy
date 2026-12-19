| method | start points | exact success (95% CI over volumes) | mean of per-volume success | images per run |
|---|---|---|---|---|
| Jump + mid-band refine (ours) | 25346 | 76.9% (64.0-88.5) | 78.1% | 15.8 |
| Mid-band hill climb, no classifier (ours) | 25346 | 64.7% (52.9-76.2) | 65.7% | 19.8 |
| PPO retrained per fold, seed 0 | 25346 | 77.1% (67.3-85.5); 78.8% if runs truncated on the optimum are counted | 78.7% | 23.5 |
| PPO retrained per fold, seed 1 | 25346 | 74.3% (64.5-83.3); 75.6% if runs truncated on the optimum are counted | 76.4% | 22.9 |
| PPO retrained per fold, seed 2 | 25346 | 77.0% (68.7-84.8); 78.2% if runs truncated on the optimum are counted | 77.9% | 22.7 |
| PPO retrained per fold, mean of 3 seeds | 25346 | 76.1% (67.3-84.1); single seeds 74.3% to 77.1%; 77.5% if runs truncated on the optimum are counted | 77.7% | 23.0 (single seeds 22.7 to 23.5) |

Ours (jump + mid-band refine) minus PPO, paired over shared start points (PPO = mean of seeds [0, 1, 2]):

| PPO success counted as | starts | success diff (points, 95% CI) | images diff per run (95% CI) | relative images |
|---|---|---|---|---|
| STOP on the optimum (repository's rule) | 25346 | +0.7 (-9.4 to +10.2) | -7.18 (-8.96 to -5.51) | -31.2% |
| the same, plus runs truncated on the optimum | 25346 | -0.6 (-10.7 to +8.5) | -7.18 (-8.96 to -5.51) | -31.2% |

Exact success within an image budget, every start point (a run counts only if it stopped on the optimum having used at most that many images; PPO = mean of seeds, repository's stop rule):

| | 10 | 12 | 15 | 18 | 20 | 25 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|---|
| ours | 0.0% | 17.2% | 44.9% | 60.4% | 68.7% | 75.1% | 76.6% | 76.9% | 76.9% |
| PPO retrained | 1.8% | 6.1% | 19.1% | 35.7% | 45.8% | 63.4% | 70.8% | 75.1% | 76.1% |
| difference (points) | -1.8 (-2.3 to -1.3) | +11.1 (+7.6 to +14.9) | +25.8 (+19.0 to +33.1) | +24.7 (+16.6 to +33.1) | +22.8 (+14.3 to +31.3) | +11.7 (+2.4 to +20.6) | +5.8 (-3.9 to +15.0) | +1.8 (-8.3 to +11.2) | +0.7 (-9.4 to +10.2) |

Per volume (ours / PPO mean of 3 seeds): at 100% on 20 / 0 volumes, at 25% or less on 7 / 2, below 60% on 9 / 9; ours higher on 30, PPO higher on 9, tied on 1.

By nominal magnification of the held-out volume, every start point:

| magnification | volumes | start points | ours: success | PPO retrained: success | ours: images | PPO: images |
|---|---|---|---|---|---|---|
| not recorded | 7 | 2401 | 100.0% | 87.3% | 13.7 | 19.1 |
| 3,500-5,000x | 4 | 2144 | 84.0% | 82.6% | 16.2 | 21.1 |
| 10,000x | 8 | 5832 | 71.2% | 78.7% | 17.0 | 23.4 |
| 15,000-20,000x | 11 | 7247 | 76.5% | 80.1% | 15.7 | 23.1 |
| 25,000-40,000x | 10 | 7722 | 72.4% | 65.3% | 15.7 | 24.4 |
