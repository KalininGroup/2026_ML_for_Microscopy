# Can an independent solver contrast remove an angle bias?

17 December 2026. A post-seal diagnostic. We have seen all scan labels,
the sign of the experimental residuals, previous simulated controls and
the single-reference discrepancies. This is a new, numerical test of the
idea that one mechanism explains them. It is not a second blind entry.
No scan angle or measured intensity is available to the calibration program.
Use a new set of random instruments with identical nuisances within a pair.

## Freeze before simulation

Use the single unstrained 11.6 K CT-QMC reference, sorted by occupation.
Conditionally associate it with the CPU IPT reference at 1.05 degrees,
epsilon 6 and ratio .8. These are assumptions about a theoretical control.
Use total spectral weight throughout generation and the original Task 3
estimator for inference, including its restricted range of f and c weights.
Preserve the field and columns for each survey and fine scan. Include
the fifth, Choi, at its own gate scale, as a diagnostic only. The site,
substrate and probe differ. Model uncertainty therefore dominates the
Monte Carlo variation. No device-specific estimate is used in the simulation.

Use 64 paired acquisitions per geometry. Seed 912605 and independent
panel index and repetition. Follow real_synth.py (3.5 percent white noise
and the other distortions there), with the lever arm drawn from ±4% and
origin from ±1 V. For Choi scale the latter range to 0.1 of its lever arm.
Keep the same noise seed and geometry for each estimator contrast.
Use all 86 materials and the same top 32 nuisance choices, 2,000 block
draws with seed 20261217, width 0.25. Verify the accelerated block sums
against the original implementation. Do not select angles from a profile
of errors against the published labels.

For each panel apply a *single* additive vector in the three material
coordinates. The primary offset is mean IPT estimate minus mean CT-QMC
estimate. No scale, shrinkage or clipping. Secondary offset is assigned
theory point minus mean CT-QMC estimate. Report the offsets, results,
extrapolation outside the public coordinate box, and the same calculation
using just half the offset. Probe the dependence on either sign of ±0.01°
uncertainty in the assumed reference angle in the secondary rule.
Compare the primary mean absolute angle error across the four original
panels with both the sealed values and constant 1.05°. A practical success
requires lower MAE than both, no device with higher mean error than the
sealed table, and no increase in mean within-device angle disagreement.
Report each condition. Keep all original CSV files unchanged. Epsilon and
tunnelling ratio have no independent measured truth in this experiment.

## Does this recipe even work when a solver shift is real?

Use the two newly solved alternative orbital models as a controlled
simulation of transfer to another solver. Here the exact 1.05-degree
counterpart is known. Compare HF to the same numerical LMF as in the
interaction test and separately HF2 to LMF. Estimate the two matched
offsets at the reference point on the same 64 acquisitions as above.
Apply each correction only to its corresponding model on every common
eligible material of the 86, excluding the reference point. Use a single
new instrument per material and per challenge geometry with seed 912606.
All 4 panels are simulated anew. This is a necessary stress test for a
transportable bias correction. It does not certify performance on real
spectra. Use an equal average over materials of the mean absolute errors
across the four scan geometries. Compare angles, epsilon and ratio
separately. Also give the angle error of a constant prediction of 1.05.
Count evidence of general transfer only if angle MAE drops for both HF
and HF2 with positive lower 95% limits for both reductions. Resample
entire (epsilon, ratio) families within the library, 20,000 percentile
resamples with seed 912607, retaining the original ratio of sums.

The reference-only calibration comes first. Store and hash it before
opening the table of measured angles or assessing the new 85-member
test. Report failures in either part. The data used in the original
spectroscopic fits are unchanged.
