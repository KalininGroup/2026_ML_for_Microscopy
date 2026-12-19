# P8 · Trade-off between point count and dwell time under read noise

**English** | [中文](README_CN.md)

TipVoxel itself adds no read noise. Without noise, the corrected readings of P5 are almost exact: with dwell times of 2.7 ms and 5.8 ms per point, the maximum difference between corrected readings is only 4×10⁻⁴ Hz. So the conclusion that "shorter dwell is better" needs to be checked again with noise.

[noise_study.py](../../src/noise_study.py) adds white noise to every public reading: the standard deviation of the driven frequency shift is σ_f = s·√(1 ms / t), and the standard deviation of the phase error is 2π·σ_f·t. s is the frequency noise at 1 kHz bandwidth, with two levels, 0.01 Hz and 0.05 Hz. The estimator, layer-change wait, 16-layer quadratic Z and scoring are the same as in P5/P6. Each configuration is run with two random seeds.

## Results

The table shows the potential RMSE (meV) against the smoothed reference, averaged over the two seeds. Full data are in [noise.csv](noise.csv).

| s (Hz) | Budget | Grid | Dwell ms | Raw readings + original GP | Corrected + original GP | Corrected + wide GP |
|---:|---:|---|---:|---:|---:|---:|
| 0.01 | 12.8 | 8×8 | 10.9 | 4.10 | 3.00 | 1.38 |
| 0.01 | 12.8 | 16×16 | 2.72 | 4.39 | 1.69 | **0.68** |
| 0.01 | 12.8 | 32×32 | 0.68 | 4.77 | 1.44 | 0.76 |
| 0.01 | 25.6 | 8×8 | 23.4 | 3.29 | 2.74 | 1.65 |
| 0.01 | 25.6 | 16×32 | 2.92 | 2.66 | 1.18 | 0.78 |
| 0.01 | 25.6 | 32×32 | 1.46 | 3.88 | 1.07 | **0.76** |
| 0.05 | 12.8 | 8×8 | 10.9 | 13.03 | 8.55 | 1.61 |
| 0.05 | 12.8 | 16×16 | 2.72 | 11.29 | 6.97 | **1.30** |
| 0.05 | 12.8 | 32×32 | 0.68 | 13.21 | 6.89 | 1.96 |
| 0.05 | 25.6 | 8×8 | 23.4 | 9.41 | 6.20 | 1.34 |
| 0.05 | 25.6 | 16×32 | 2.92 | 7.37 | 4.76 | **1.31** |
| 0.05 | 25.6 | 32×32 | 1.46 | 9.32 | 4.66 | 1.36 |

## Conclusions

- With noise, transient inversion is still necessary. Without inversion the error is 2.7 to 13 meV.
- The wide GP matters more with noise. The original GP treats noise as far-field structure, with errors of 1.1 to 8.6 meV; the wide GP gives 0.68 to 1.96 meV.
- The larger the noise, the more very short dwell hurts. With a 12.8 s budget, 16×16 is best at both noise levels; but the gap between 32×32 (0.68 ms per point) and it grows from 0.08 meV at s = 0.01 Hz to 0.66 meV at s = 0.05 Hz. With a 25.6 s budget and s = 0.05 Hz, the three grids differ by within 0.05 meV. The noiseless simulator cannot show this trade-off between dwell time and point count.
- The difference between the two seeds can reach 0.7 meV (for example 1.66 and 0.97 at s = 0.05, 16×32, 25.6 s), so a single comparison only shows the rough trend.

## Limitations

The noise model is an assumption and has not been calibrated on a real instrument. 1/f noise, drift and current noise are not simulated. There is only one sample, and the evaluation uses 451 test columns.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/noise_study.py
~~~
