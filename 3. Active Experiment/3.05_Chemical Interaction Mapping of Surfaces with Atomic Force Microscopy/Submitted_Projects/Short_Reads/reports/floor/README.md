# P6 · Error floor and "how large an area one point can represent"

**English** | [中文](README_CN.md)

Why does the potential error of P5 stall at about 4.8 meV after densifying to 8192 points? This report uses dense CoPc data for diagnosis (it reads the reference field and is not part of an acquisition strategy), and improves the XY reconstruction accordingly.

## 1. Z is not the bottleneck

On the 451 test columns, take the exact Δf directly, downsample only in Z, then apply PCHIP and SJ inversion ([z_floor.csv](z_floor.csv)).

| Number of quadratically spaced layers | 8 | 12 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|
| Original reference potential RMSE (meV) | 1.798 | 0.663 | **0.375** | 0.173 | 0.047 |
| Smoothed reference (meV) | 1.521 | 0.362 | **0.194** | 0.026 | 0.012 |

As long as XY is exact, the error with 16 layers is under 0.4 meV, so all the remaining error comes from the XY direction and the readings.

## 2. About 4.7 meV of the original scoring is unpredictable pixel texture

Every height plane carries a pixel-level texture: in XY its half-correlation length is about 1 pixel (0.1 Å), yet along Z it is highly correlated (correlation coefficient 0.97 at a separation of 10 samples, and still about 0.23 at 500 samples). This batch is experimental data, and this texture is most likely per-spectrum measurement noise. Δf is integrated twice to give the potential, and this texture contributes on its own in the potential:

- Gaussian smoothing of only 0.2 Å (2 pixels) in XY already makes the potential differ from the original reference by **4.717 meV** ([noise_floor.csv](noise_floor.csv)). With 0.5 Å or 1 Å smoothing it is 4.83 and 4.86 meV.
- For planes above about 6 Å, almost all of the standard deviation of the whole plane comes from this texture (see the left of the figure below).

A sparse scan cannot possibly predict the texture at an unmeasured pixel, so the original metric has a floor of about 4.7 meV, and the 4.842 meV of P5 is already close to it. We therefore added a **smoothed reference** in [layered.py](../../src/layered.py): apply the same 2-pixel XY Gaussian smoothing first, then the same SJ inversion, keeping all Å-scale structure: over 0–10 Å, the half-correlation length of the smooth part is 1.8–4 Å, much larger than the 0.2 Å smoothing scale. At 13.3 Å the estimate is only 0.4 Å, because the signal there is extremely weak and the estimate is unstable. Later reports give both metrics.

## 3. At different heights, one point represents a different area

![footprint](footprint.png)

The GP parameters in [footprint.csv](footprint.csv) were fitted from the measured readings of the P5 16×32 run.

- **Near surface (Z ≤ 2 Å)**: the signal is strong and texture accounts for only about 3%. The GP noise ratio is close to 0 and the length scale is about 4.5 Å, so fairly dense points are needed to resolve the structure.
- **Far field (Z ≥ 6.5 Å)**: the Å-scale signal is very weak, and the measured plane fluctuations are mainly texture. The noise ratio chosen by the GP lies between 0.5 and 0.99, and the length scales are mostly between 9 and 18 Å (one anomalous fit of 1.1 Å appears at 13.3 Å, because the signal there is extremely weak). Here one point can represent a large area, but a single reading is noisy relative to the signal, so the smooth part must be estimated by averaging multiple points.

The original GP had an upper limit of 0.1 on the noise ratio and about 18 Å on the length, so it could only interpolate the far-field texture as if it were structure, and the error was then amplified by integration. `gp_xy.predict(..., "wide")` extends the noise ratio to 1, 10, 100 and the length to 36 and 73 Å, still chosen automatically per layer by the marginal likelihood. This change involves only the reconstruction and adds no measurements.

## 4. Measured effect

The data are the existing dynamic trajectories of P5; the readings are unchanged and only the GP is swapped. Full data are in [../prescan/paired.csv](../prescan/paired.csv).

| Budget | Grid | Original GP, smoothed reference | Wide GP, smoothed reference | Original reference |
|---|---|---:|---:|---:|
| 12.8 s | 8×8 | 2.625 | **2.279** | 5.466 → 5.313 |
| 12.8 s | 16×16 | 1.210 | **0.849** | 5.003 → 4.897 |
| 25.6 s | 16×32 | 0.627 | **0.576** | 4.842 → 4.843 |
| Control: 25.6 s classic 8×8 raw readings | | 2.872 | | 5.594 |

On the extra 2048 positions, all three groups improve in the same direction: 2.374 → 2.092, 1.331 → 0.957, 0.718 → 0.639.

## 5. Oracle test: densifying near the surface does not improve the potential

Oracle test with exact readings: 32×32 for the 5 near-surface layers and 8×8 for the far field gives almost the same smoothed-reference error as 8×8 for all 16 layers (2.92 versus 2.94 meV, using the original GP). Replacing the far field with the ground truth reduces the error to 0.47 meV (original reference); replacing the near surface with the ground truth leaves the error unchanged. The potential is integrated downward from the far field, so the estimation error of the far-field planes affects all heights below.

## Limitations

- The 2-pixel smoothing is an operational definition, not independent ground truth. The conclusions are consistent across smoothing scales (4.72 to 4.86 meV).
- Only one sample. The 8×8 grid result is sensitive to grid offset: for the same 64 points, placing them at pixel centres versus dividing evenly in Å gives smoothed errors of 0.94 and 2.28 meV respectively. So only paired results on the same set of coordinates are compared.
- The simulator has no read noise, and the corrected-reading error of P5 is below 2×10⁻⁴ Hz.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/floor_study.py
.venv/Scripts/python.exe src/prescan_eval.py
~~~
