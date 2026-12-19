# P19 · A confidence band that is trustworthy at all noise levels and uses no ground truth

**English** | [中文](README_CN.md)

## Problem

The self-calibrated confidence band of P14 uses no ground truth, but it is reliable only at moderate noise:

- With no noise, the coverage of the whole curve is 0%;
- At 0.05 Hz noise it is too wide, with a width 4–8 times the actual error;
- The length floor of P18 can halve the band at high noise, but at 0.01 Hz it becomes overconfident.

## Investigation

1. **Calibrate by holding out some of the measured columns on a sparse grid**: every measured position has a complete Δf curve, which can be inverted into an "observed potential". Hold out 1/4 of the positions, reconstruct from the rest, and check the fraction of held-out observed curves that fall inside the band. The result was too conservative, with a width 10–50 times the actual error. The reason is that the observed curves carry read noise, which is amplified by the integration. **Abandoned.**
2. **Why coverage was 0% with no noise**: binning by height showed that for Z < 15 Å the band coverage is about 93% (for example at 0–1 Å the actual error is 1.35 meV and the half-width 3.1 meV), and the failures **all occur at 15–30 Å**. There the actual error is only 0.007–0.04 meV, yet the band shrinks almost to 0. What is missing is the error from interpolating along Z between layers, which the GP does not account for at all.

## Method (`confidence.robust_band`)

The confidence band has three parts, and no reference data are used anywhere:

1. **Lateral GP with a length floor l ≥ z** (the physical constraint from P18): the signal at height does not vary laterally faster than the height itself.
2. **The cross-layer correlated Monte Carlo of P14**: estimate the inter-layer error correlation from the per-layer leave-one-out residuals, then propagate it to U.
3. **Z interpolation term**: connect the same readings into curves using PCHIP and linear interpolation separately, invert each, and take the difference between the two as an estimate of the Z interpolation error, added in quadrature to the first two terms.

## Results ([holdout.csv](holdout.csv))

CoPc test region, 451 columns, 10 scans, checking the coverage of the 95% band over the whole curve against the smoothed reference:

| Noise | P14 (original self-calibrated band) | **P19b (this method)** | P19b half-width | Actual error |
|---:|---|---|---:|---:|
| 0 | 0%, 0% | **100%, 100%** | 3.07, 3.11 meV | 0.57, 0.79 |
| 0.01 Hz | 92%, 86%, 98%, 99% | **100% (4/4)** | 3.14–3.25 | 0.67–0.93 |
| 0.05 Hz | 100% (4/4), half-width about 6.1–6.6 | **100% (4/4)** | 4.32–5.16 | 0.77–1.57 |

**Synthetic sample (ground truth known, independent validation)**:

| Case | Actual error | Pointwise coverage | Whole-curve coverage | Half-width |
|---|---:|---:|---:|---:|
| 25.6 s, no noise | 0.12 | 100% | 100% | 3.30 |
| 25.6 s, 0.01 Hz | 0.54 | 100% | 100% | 3.40 |
| 12.8 s, 0.01 Hz | 0.67 | 100% | 100% | 3.50 |
| 25.6 s, 0.05 Hz | 1.49 | 100% | 100% | 4.52 |

End-to-end pipeline (25.6 s, drift 0.01 Å/s, noise 0.01 Hz): whole-curve coverage 100%, half-width 3.05 meV.

## Conclusions

- **The statistical confidence item is done**: one method, using no ground truth, whose 95% whole-curve band covers in all cases, at no noise, 0.01 Hz and 0.05 Hz, and on two different samples. We can say that "the whole potential curve lies within ±3–5 meV with 95% confidence".
- **The cost is being conservative**: the half-width is 3–7 times the actual error, mainly from the Z interpolation term (the difference between PCHIP and linear overestimates the error of PCHIP). This is a deliberate trade-off: without ground truth, better wide than dishonest.
- `robust_band_test` is added to the evaluation output of `pipeline.py`.

## Appendix: plugging into accuracy-based stopping (observation only, P15 unchanged)

Recomputing from the existing multi-round scan data of P15: with 16 layers, on a 33×33 grid the coverage is 100% for all 3 scans; on 17×17 it is 88%, 99%, 100%, with half-widths of 3.1–5.7 meV. **But on the coarsest 9×9 grid, one scan fails** (0.01 Hz, seed 1: actual error 1.88 meV, half-width 3.6 meV, coverage only 3%). So the band is basically reliable only at about 16×16 per layer or more; with a 4 meV target, scanning should reach at least 17×17 before stopping. This also gives a suggested minimum grid for accuracy-based stopping.

## Reproduction

~~~powershell
.venv/Scripts/python.exe src/holdout_study.py
.venv/Scripts/python.exe src/pipeline.py --budget 25.6 --grid 16 32 --drift 0.01 --noise 0.01
~~~
