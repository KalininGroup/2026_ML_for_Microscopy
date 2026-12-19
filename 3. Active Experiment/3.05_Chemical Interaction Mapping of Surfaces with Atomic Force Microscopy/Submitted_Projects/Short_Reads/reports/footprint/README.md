# P18 · "At different heights, one point represents a different area" as a physical constraint

**English** | [中文](README_CN.md)

## Problem

The self-calibrated confidence band of P14 is too conservative at large noise (0.05 Hz); its width is 4–8 times the actual error.

**First attempt**: use the per-layer leave-one-out (LOO) standardised residuals to scale the GP standard deviation ([selfcal_v2.csv](../selfcal/selfcal_v2.csv)). It had no effect, because the per-layer LOO residual RMS is already close to 1 (0.85–1.00), so the GP is self-consistent at measured points.

**Real cause**: at 0.05 Hz noise, the GP fit of the far-field layers degenerates. The noise ratio hits the upper limit of 100 and the length scale falls to the lower limit of 1.1 Å. These two parameters can no longer be told apart, and the GP effectively treats every point as uncorrelated, no longer using neighbouring points for averaging, so the standard deviation at unmeasured positions returns to the prior value.

## Method

This is exactly the idea that "at greater height one point represents a larger area": a signal measured at height z cannot vary laterally on a scale much smaller than z. So a lower bound l ≥ c·z is put on the length scale of each layer's GP (`gp_xy.predict(..., min_length=...)`, `pipeline.reconstruct(..., footprint=c)`). c = 1 comes from this physical argument, and c = 0.5 serves as a sensitivity control. No reference data are used anywhere.

## Results ([footprint.csv](footprint.csv))

Self-calibrated band: LOO cross-layer correlation plus correlated Monte Carlo. The test region has 451 columns, checked against the smoothed reference.

| Budget | Noise | Seed | Actual error c=0 → c=1 | Whole-curve coverage c=0 → c=1 | Band half-width c=0 → c=1 |
|---:|---:|---:|---:|---:|---:|
| 25.6 | 0.05 | 0 | 0.97 → **0.80** | 100% → 99.6% | 6.12 → **2.84** |
| 25.6 | 0.05 | 1 | 1.61 → 1.57 | 100% → 92.5% | 5.89 → **2.92** |
| 12.8 | 0.05 | 0 | 1.30 → 1.34 | 100% → 100% | 6.45 → **3.98** |
| 12.8 | 0.05 | 1 | 0.85 → **0.77** | 100% → 100% | 6.58 → **3.79** |
| 25.6 | 0.01 | 0 | 0.77 → 0.81 | 91.8% → **32.6%** | 1.35 → 0.75 |
| 25.6 | 0.01 | 1 | 0.89 → 0.93 | 85.8% → **63.6%** | 1.37 → 0.78 |
| 12.8 | 0.01 | 0 | 0.73 → 0.73 | 98.5% → 87.1% | 1.54 → 1.03 |
| 12.8 | 0.01 | 1 | 0.69 → 0.67 | 99.1% → 86.0% | 1.59 → 1.01 |
| 25.6 | 0 | – | 0.576 → 0.574 | 0% → 0% | 0.66 → 0.55 |
| 12.8 | 0 | – | 0.85 → **0.79** | 0% → 0% | 1.04 → 0.74 |

The results for c = 0.5 lie between the two.

## Conclusion: a trade-off, not made the default for now

- **Effective at large noise**: the confidence band narrows by about half (6 → 3 meV) while coverage stays at 92–100%; in 2 of the 4 groups the error drops by 10–17%, and the rest are essentially unchanged. The problem in P15 that stopping by accuracy "reaches no target" at large noise was mainly caused by this band being too wide.
- **Overconfident at moderate noise**: at 0.01 Hz, after the band narrows, coverage falls to 33–87%, from 86–99% originally.
- So the physical lower bound is reasonable in itself but should not be applied across the board. A better approach is to **enable it only on layers where the fit degenerates**, i.e. layers where the noise ratio hits the upper limit. This step was not completed for lack of time. The default pipeline keeps c = 0, and the `footprint` parameter is kept as an option.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/footprint_study.py
~~~
