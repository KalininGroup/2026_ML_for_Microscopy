# P14 · Self-calibrated confidence without ground truth

**English** | [中文](README_CN.md)

The P11 confidence band needs a scale factor fitted on a validation region against the smoothed reference. Real experiments have no reference, so this stage tries to calibrate the confidence band using only the measured data. This is also a prerequisite for "stop on precision" (P15).

## Diagnosis: why the error bars are too narrow

On the noise-free 25.6 s scan, the GP prediction was compared with the smoothed truth layer by layer on the test columns:

- **The GP standard deviation of each layer is basically accurate**: the RMS of the standardised error is between 0.75 and 1.6. Only the 30 Å top layer deviates (12.8), but the absolute error there is only 3×10⁻⁷ Hz.
- **Errors of adjacent far-field layers are highly correlated**: above 8 Å the correlation coefficient of the errors between adjacent layers is 0.84–1.00. The SJ inversion accumulates these errors in the same direction, whereas the P11 Monte Carlo assumes independent layers, so the potential error bars were about 4 times too narrow.
- With 0.05 Hz noise, the far-field correlation drops to 0.25–0.88, but the GP then overestimates the far-field uncertainty (standardised error only 0.2–0.4).

## Method ([confidence.py](../../src/confidence.py))

1. For each layer, a closed-form GP leave-one-out (LOO) on the measured points gives the standardised residuals.
2. The residuals of all layers give the cross-layer correlation matrix R, shrunk 5% towards the identity. An alternative is to bootstrap-resample the whole residual vector; the results are almost identical.
3. Correlated Monte Carlo according to R: each sample goes through PCHIP and SJ to give U, and the standard deviation is taken as the pointwise error bar; the whole-curve multiplier is taken directly from the 95% quantile of the samples themselves.

No reference data are used anywhere in the process.

## Results ([selfcal.csv](selfcal.csv))

451 test columns, coverage checked against the smoothed reference; "half-width" is the mean half-width of the whole-curve band.

| Budget | Noise | Seed | Independent layers: pointwise / whole curve | **LOO correlated: pointwise / whole curve** | Half-width | Actual error |
|---:|---:|---:|---:|---:|---:|---:|
| 25.6 | 0 | – | 41% / 0% | 65% / 0% | 0.66 | 0.58 |
| 25.6 | 0.01 | 0 | 96% / 83% | **98% / 92%** | 1.35 | 0.77 |
| 25.6 | 0.01 | 1 | 94% / 78% | **95% / 86%** | 1.37 | 0.89 |
| 25.6 | 0.05 | 0 | 100% / 100% | 100% / 100% | 6.12 | 0.97 |
| 25.6 | 0.05 | 1 | 100% / 100% | 100% / 100% | 5.89 | 1.61 |
| 12.8 | 0 | – | 43% / 0% | 65% / 0% | 1.04 | 0.85 |
| 12.8 | 0.01 | 0 | 98% / 96% | **99% / 98%** | 1.54 | 0.73 |
| 12.8 | 0.01 | 1 | 98% / 96% | **99% / 99%** | 1.59 | 0.69 |
| 12.8 | 0.05 | 0 | 100% / 100% | 100% / 100% | 6.45 | 1.30 |
| 12.8 | 0.05 | 1 | 100% / 100% | 100% / 100% | 6.58 | 0.85 |

## Conclusions

- **With realistic read noise (0.01 Hz), the self-calibrated confidence band is usable**: without any ground truth, pointwise coverage is 95–99% and whole-curve coverage is 86–99%; accounting for inter-layer correlation is better than the independence assumption.
- **With larger noise (0.05 Hz) it is conservative**: the half-width of the whole-curve band is about 4–8 times the actual RMSE (6.3, 3.7, 5.0 and 7.7 times for the four cases). The reason is that noise dominates the far field and the GP overestimates the uncertainty of the smooth part. Using this band for stopping decisions is safe, but it leads to extra scanning.
- **With no noise at all it is too narrow**: the LOO residuals in the far field mainly reflect pixel texture, which is weakly correlated between layers 1–4 Å apart; the error relative to the smoothed reference, however, is mainly the interpolation error of the smooth shape of the molecule, which is almost identical between adjacent layers. A remedy using the cross-layer correlation of the reconstructed pattern itself was also tried; pointwise coverage dropped to 53% instead, so it was not adopted.
- Real instruments always have read noise, so the noise-free case is in fact unrealistic. Combined with P11: if a known reference region is available, the scale factor can be fitted as in P11, with test coverage of 93–95%; if not, use this method, which is reliable at realistic noise and conservative at large noise.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/alloc_study.py      # generate the required uniform scans (cached)
.venv/Scripts/python.exe src/confidence_selfcal.py
~~~
