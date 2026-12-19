# P7 · Fast tunnelling-current prescan

**English** | [中文](README_CN.md)

Idea: the tunnelling current in the simulator has no instrument lag. Once Z has settled, a current-only raster scan takes almost no time, so a full-resolution near-surface structure map can be obtained first and used as a reference for the subsequent frequency-shift measurements.

## Method

The scan order of [prescan.py](../../src/prescan.py) is as follows; all time costs are deducted from the same budget:

1. Initialise at the top corner, then descend to Z = 0 and wait according to the Z response model until the error is below 0.001 Å.
2. Read the current along a 64×64 serpentine path, 0.1 ms per point.
3. Return to the top and wait again.
4. Use the remaining time to run the stable layer-change scan of P5.

The total prescan overhead is **0.719 s**, of which the current raster takes 0.41 s and the two layer-change waits take 0.31 s.

Usage: take the log|I| map and apply Gaussian blur of 0, 0.5, 1, 2, 3, 4 and 6 Å, corresponding to the "range represented by one point" at each height. At each height, the one that explains the most variance at the measured points is selected automatically and used as a linear regression term, i.e. Δf = a + b·blur(log|I|) + GP residual. It is enabled only when it explains at least half of the variance. No reference data are read.

## Rationale

On dense data, the Z = 0 current map correlates strongly with the smoothed Δf of each layer: r = +0.87 at Z = 0, and r is about −0.90 to −0.93 at Z = 1.2, 2.1 and 3.3 Å. The contrast flips at Z = 0.53 Å, where r ≈ 0. Using the unblurred current map directly as a prior actually makes things worse, because the current at Z = 0 is much sharper than the Δf of the layers above. After blurring by height, at the 1.2 Å layer the in-plane error at 16×16 falls from 0.051 to 0.032 Hz. This result comes from an oracle test, with exact readings.

## Results

In [paired.csv](paired.csv), the prescan trajectory and the P5 trajectory have identical XY/Z coordinates. Potential RMSE is in meV, with the smoothed reference given first, then the original reference.

| Budget | Grid | P5 + wide GP | Prescan + wide GP + current prior | Layers with prior enabled |
|---|---|---:|---:|---:|
| 12.8 s | 8×8 | 2.279 / 5.313 | 2.265 / 5.314 | 7 |
| 12.8 s | 16×16 | 0.849 / 4.897 | 0.838 / 4.900 | 7 |
| 25.6 s | 16×32 | 0.576 / 4.843 | 0.585 / 4.847 | 6 |

At an additional 2048 positions, the three groups are 2.092 → 2.077, 0.957 → 0.955 and 0.639 → 0.643. Near-surface Δf: at 16×16 it drops from 0.0911 to 0.0895 Hz, and at 8×8 it rises from 0.2037 to 0.2218 Hz.

**Conclusion: the prescan is cheap and the prior is selected automatically, but its effect on the potential is within ±2%, so it cannot count as an effective improvement.** The reason is consistent with [P6](../floor/README.md): the remaining potential error comes mainly from the far-field plane at Z ≥ 3 Å, where the current is zero. The current can only improve the lowest few layers, which contribute little to the integrated potential. The default pipeline does not enable this prior.

## Directions still worth pursuing

- Use the current map to decide the near-surface XY sampling positions. Previously, the 20% of the area with the largest gradient at 2 Å covered 52% of the high-error area, but the active point selection of P2 never beat the regular grid under short budgets.
- Use the current to distinguish the contributions of the tip apex and the bulk tip: the current comes from the tip apex and decays quickly, so it can serve as a marker of "where the local interaction takes place".
- The current amplifier of a real STM has bandwidth and noise; 0.1 ms/point holds only in the simulator.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/prescan.py
.venv/Scripts/python.exe src/prescan_eval.py
.venv/Scripts/python.exe -m unittest test_floor_prescan
~~~
