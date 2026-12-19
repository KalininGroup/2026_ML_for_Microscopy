# LR-Main: Thon-ring RATIO vs DIFFERENCE as the defocus feature (17 Dec)

**Short answer: the ratio is the better defocus feature, but on top of the current 92.4 model it is a trade-off, not a clear win.**
On 300 held-out sim cases (New_folder_3, never used for training) the ratio adds **+9 cases (263 -> 272)**. On the 30 organizer dev cases it **ties (28/30) or loses 1 case**, depending on the penalty setting.
The model file was not changed.

## The two features
- **Difference (`df_step`)**: fit a defocus value to each frame's Thon rings, then take the biggest jump between neighbouring frames, in Å. The fit is noisy on graphene and protein, and it often lands on the wrong ring (25 Å grid steps).
- **Ratio (`ratio_osc`)**: divide frame k+1's ring spectrum by frame k's. The specimen's own pattern cancels, so if focus moved, the ratio wiggles in rings. The feature measures how much it wiggles. No fitting is needed, so it is more stable.

Each feature was tested in 4 forms: plain, log, crystal-only (Au/Si/SrTiO3, 0 elsewhere), and **specz** (log, compared with other cases of the same material, like the dose z-score).

## Results: added to the current model (A + kV + dose + scaled phase residual)
| Version | Penalty (L2) | NF3 held-out (300) | Official on NF3 | Dev (30) | Official on dev |
|---|---|---|---|---|---|
| **Current model** | 3 | 263 | 86.3 | **28** | **92.4** |
| + ratio, specz | 3 | **272** | 89.0 | **28** | **92.4** |
| + ratio, specz | 100 (sim-CV pick) | **272** | **90.0** | 27 | 86.0 |
| + ratio, plain | 0.3 (sim-CV pick) | 270 | 87.9 | 27 | 86.0 |
| + ratio, log | 3 (sim-CV pick) | 266 | 86.4 | 27 | 86.0 |
| + ratio, crystal | 100 (sim-CV pick) | 264 | 87.6 | 26 | 81.8 |
| + difference, specz | 10 (sim-CV pick) | 268 | 88.7 | 27 | 90.7 |
| + difference, log | 10 (sim-CV pick) | 268 | 88.7 | 26 | 84.2 |
| + difference, crystal | 30 (sim-CV pick) | 264 | 87.2 | 25 | 82.6 |
| + difference, plain | 10 (sim-CV pick) | 264 | 87.2 | 26 | 80.8 |

5-fold sim CV macro-F1: current 0.853 -> ratio specz 0.884, ratio plain 0.887, difference specz 0.860.

## What the ratio changes
- **On NF3, it finds more instrument faults:** instrument recall goes from 0.71 to 0.81. Most of the fixes are SrTiO3, gold and protein instrument cases that had been called sample.
- **Cost on NF3:** some graphene samples get called instrument (5 -> up to 8-10 in the plain/log forms), because graphene's ring pattern is mostly noise.
- **On dev:** the cases where the ratio is strong (Si 020, Au 045, Au 067) are already fixed by the phase residual, so there is little left for it to win. The two misses stay: SrTiO3 021 (ratio 0.16) and protein 055 (0.10) look like samples to this feature, so their fault is not a focus change. The one case it can lose is **protein 079** (true instrument), which the current model already gets right only with low confidence. With the heavier penalty it slips to sample.

## Caveats
- NF3 is our own simulation, so its instrument faults may be easier than the organizers'. Dev is the organizers' data, but it has only 30 cases, so one case = ~3-6 official points.
- With L2 = 3 the ratio-specz model keeps 28/30 on dev at every penalty from 0.01 to 3. Sim CV alone would pick L2 = 100 (27/30), so choosing 3 is a small judgement call.

Files: `lr_main/ratio_osc/` (`lr_main_ratio.py` dev + sim CV, `results.txt`; `nf3_features.py`, `nf3_feats.csv`, `holdout.py`, `holdout.txt`).
