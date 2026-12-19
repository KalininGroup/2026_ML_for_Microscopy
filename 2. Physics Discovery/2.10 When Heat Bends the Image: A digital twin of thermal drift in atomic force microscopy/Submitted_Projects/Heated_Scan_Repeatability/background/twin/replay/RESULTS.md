# The same peak displacement gave two different AFM images

**Private simulation.** Extending a temperature plateau from 64 to 112 seconds raised absolute height-map RMS error from **2.832 to 3.515 nm** on this synthetic mount and surface. The maximum XYZ displacement during acquisition was **95.459 nm in both scans**. Peak motion alone missed the change in image quality.

[Height maps](plots/height-maps.png) · [Thermal histories](plots/compare.png) · [Reference inputs](software/inputs/standard/) · [Source and commands](software/README.md)

![Reference and distorted maps with signed errors for both temperature holds](plots/height-maps.png)

## How the demonstration was constructed

One 4×9 holder model, two unequal supports, a scanner head and a base were coupled by a passive heat network. Four virtual corner probes recorded biased, delayed temperatures at 1 Hz. Relative XYZ motion is the sum of six signed thermal responses. The forward model is specified independently of the sensor readings. It assumes the expansion coefficients and mounting geometry are known. It is not an estimator of these coefficients from four sensors.

Both predeclared stage programmes start at 20 °C, rise by 10 K in 48 seconds, hold, and cool to ambient over 72 seconds. Cooling begins at t=112 s in [A](software/inputs/standard/A.csv) and t=160 s in [B](software/inputs/standard/B.csv). The reserved programme B was defined before solving and excluded from model setup. A’s numerical outputs were locked before computing B. There was no training or tuning on either. The two runs use the same hypothetical device and are paired counterfactuals. They provide no independent-device evidence, uncertainty sample or measured laboratory drift.

The 96-second wait and 160-second raster are the same for both. The scanner makes 128 forward traces of 1.05 s interspersed with .20 s retrace, at 16 nm pixel pitch. Every pixel is read once. At a given time, displacement shifts the site sampled on the original surface and adds a vertical offset. We do not remove a plane. There are no extra position references, pauses, learned corrections or actuator commands. Correction studies elsewhere have different clocks and costs.

## Fixed comparisons

| Quantity | A, 64 s hold | B, 112 s hold |
|---|---:|---:|
| Raster pixels | 16,384 | 16,384 |
| First / last pixel (s) | 96.004 / 255.796 | 96.004 / 255.796 |
| XYZ displacement RMS during scanning (nm) | 50.656 | 59.956 |
| Maximum displacement during scanning (nm) | 95.459 | 95.459 |
| Net change in XYZ between hold endpoints, norm (nm) | 4.532 | 24.282 |
| Lateral-resampling height RMS (nm) | 1.323 | 1.537 |
| Vertical offset RMS (nm) | 2.525 | 3.227 |
| Twice the mean product of the two height errors (nm²) | −0.106 | −0.420 |
| Combined height RMS (nm) | 2.832 | 3.515 |
| XYZ displacement norm at t=256 s (nm) | 28.785 | 52.877 |

The first 1,658 pixel times lie before the two programmes diverge. Their indicated heights agree exactly. Across all 16,384 paired sites the RMS difference between the two distorted images was 2.255 nm. This is different from the 0.683 nm increase in RMS error relative to the reference. The vertical and lateral terms partially cancel here. The net motion between hold endpoints is a displacement, not the total distance traveled during a hold.

[Run A](numeric/A/metrics.json) · [Run B](numeric/B/metrics.json) · [Paired differences](numeric/comparison.json) · [Separate height components](plots/height-components.png) · [A response and sensors](plots/response-A.png) · [B response and sensors](plots/response-B.png)

## A mechanism visible in the stored states

![The four holder readings and the temperatures of the left and right supports at the two hold endpoints](plateau/hold.png)

This extra endpoint decomposition is **post hoc**. Compare the last moments of each plateau. The stage target is unchanged, but the moments are 48 seconds apart and occur on different scan rows. The four delayed sensor readings differ by at most 0.172 K. The left-minus-right support temperature difference falls from 3.001 to 1.856 K. The model gives this contrast a sensitivity of 15 nm/K in X, accounting for −17.183 nm of the −19.296 nm change in X. Other terms supply the remaining −2.114 nm, rounded. A near-constant stage target or small changes at a holder probe do not establish that relative position has settled on this device.

[Endpoint numbers](plateau/hold-facts.json) · [Compute the schematic from the recorded outputs](hold_snapshot.py)

## Numerical evidence and limits

The [equations and boundaries](software/METHOD.md) define a fixed synthetic model. We compared direct modal propagation with an augmented matrix-exponential calculation including heat entering and leaving. On both schedules the maximum energy defect over integer seconds was below 10⁻¹² J and the maximum temperature difference below 5×10⁻¹³ K. Interpolating from .5 s and .25 s states instead of evaluating at the exact pixel times gave maximum XYZ differences below .0040 nm and .0011 nm, respectively. These are numerical checks, not a measure of physical model error.

[Balance A](numeric/A/checks.json) · [Balance B](numeric/B/checks.json) · [Independent output checker](verify.py) · [Check log](verify.log)

For an experimental decision, compare the whole expected trajectory with the acquisition clock and local surface gradients. Do not infer an optimal hold time from these two examples. Independent calibration would be needed for actual sensor offsets, thermal properties, mechanical transfer, height-feedback bandwidth, surface stability and time alignment. A repeatable physical displacement standard would be needed to test a correction. No claims about experimental reliability, sample safety, acceleration or benefit of machine learning follow.
