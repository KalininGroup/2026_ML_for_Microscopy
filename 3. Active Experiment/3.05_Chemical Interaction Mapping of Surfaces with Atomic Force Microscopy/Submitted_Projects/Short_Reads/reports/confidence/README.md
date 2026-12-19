# Full-Z Potential Prediction Band

**English** | [中文](README_CN.md)

Fix a lateral position and take the maximum absolute potential error over the 3001 heights as a single score. Over n calibration curves, take the ceil((n+1) × (1−α))-th smallest score r. For a new curve, use the prediction ± r at every height. This split conformal method targets the marginal probability that an entire new curve falls inside the band simultaneously; it requires the calibration and new-curve scores to be exchangeable. It does not guarantee conditional coverage at each position, nor simultaneous coverage of the whole map. If there are so few calibration curves that the specified order exceeds n, the function raises an error.

## Results

[Two nominal coverage levels and measured data](bands.csv). Width is the difference between upper and lower bounds, in meV, and pointwise statistics include all heights. The calibrated half-width does not include the test reference data.

| 95% target | Calibration / test curves | Whole-curve coverage | Pointwise coverage | Full width |
|---|---:|---:|---:|---:|
| Independent synthetic exponential potential | 512 / 512 | 94.53% | 99.84% | 19.72 |
| CoPc dynamic PCHIP | 648 / 648 | 96.14% | 99.80% | 62.99 |
| CoPc dynamic Akima | 648 / 648 | 95.83% | 99.78% | 61.09 |

- The synthetic model uses independent exponential forces, with decay length uniformly distributed over 0.5–2 Å and initial attractive force amplitude 50–150 pN. The frequency shift uses an analytic Bessel function model with 0.04 Hz independent Gaussian white noise added, then SJ inversion, compared with the analytic true potential. Seed 2026. No sampling or spatial reconstruction is simulated, and the coverage of a single test is allowed to fluctuate randomly.
- CoPc uses the same 1024-point 51.2 s dynamic sampling, 8×8×16, quadratic Z, XY bilinear, SJ inversion. The original XY map is divided into 10×10 blocks, each 20×20 pixels. Every fourth pixel is sampled, and edge buffer zones and rows and columns close to sampled coordinates are discarded. Seed 42 assigns 50 blocks to calibration and 50 blocks to test, with no overlap. Scores are compared with the full equilibrium-field inversion reference, which cannot validate the true physical potential. Spatial correlation, prior algorithm screening and sharing the same molecule limit exchangeability, so only empirical coverage is reported. Using these bands requires usable reference calibration curves; calibration cannot be treated as a free online measurement.
- Pointwise coverage is higher than whole-curve coverage, and the constant-width band is conservative in the far field. The current data are insufficient to judge cross-sample coverage, and the bands here must not be transplanted to different budgets or instrument conditions.

## Rerun

~~~powershell
.venv/Scripts/python.exe src/score1024.py
.venv/Scripts/python.exe src/confidence_study.py
.venv/Scripts/python.exe -m unittest test_confidence_study
~~~

The first line is for when the matching reference field and dynamic measurement cache are missing. The interface calibrate(pred, truth, alpha=.05) takes 2D arrays and returns a half-width in the same unit. evaluate(pred, truth, radius) returns profile_coverage, point_coverage and width.
