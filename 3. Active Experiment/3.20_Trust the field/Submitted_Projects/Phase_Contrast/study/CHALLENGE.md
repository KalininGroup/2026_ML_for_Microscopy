# Challenge 3.20 · Trust the field

For each field, should an analyst report a phase difference, request more exposures or decline? The [challenge brief](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/3.%20Active%20Experiment/3.20_Trust%20the%20field/3.20_README.md) and [starter code](https://github.com/DL4EM/michack3-trustworthy-holography/tree/6fdbd786ccd36db7eb5dbd4d4bf4ab925c674e17) combine controlled synthetic replay with diagnostics on recordings. The results here come from our own studies. They are independent of any organizer scoring.

## Regional phase contrast

The [evaluation protocol](https://github.com/DL4EM/michack3-trustworthy-holography/blob/6fdbd786ccd36db7eb5dbd4d4bf4ab925c674e17/docs/evaluation.md) defines one number on a 128 × 128 map. Take the mean phase on rows 42–84, columns 80–111, and subtract the mean on the same rows, columns 16–47. Coordinates are zero-based and inclusive. Use the same eight-bin Fourier aperture, remove one constant phase offset and omit the eight-pixel border for map metrics.

In [sections 2–4 of the replay](Replay.ipynb), each controller observes only the pairs it buys. After four or eight pairs it can issue, continue or decline. The last opportunity is 16 pairs. Each pair includes one specimen frame and one vacuum reference. Count every frame, even when a reading is withheld.

- **Error.** Absolute regional error above 30 mrad counts as wrong. Divide wrong reports by all attempts to measure their frequency and by issued reports to measure conditional error. Conditional error is undefined when nothing is issued.
- **Intervals.** The starter estimates interval width. The weighted estimator gives a fixed ±30 mrad tolerance band. [Observed coverage and width](STATISTICS.md) describe the specific simulated population.
- **Cost.** Compare with the starter and fixed 4- and 16-pair rules. Check the [eight-condition comparison](science/ACQUISITION.md) separately from the [exact default](evidence/recovery/README.md). The [software inventory](SOFTWARE.md) explains which controls use a learned forecast.
- **Map quality.** Check the phase RMSE in radians and vector-gradient RMSE in radians per pixel, both on all attempts and among reports. In the original six-scene starter check, Compact issued once for 80 frames and the starter once for 144. Mean phase RMSE over all attempts was worse for Compact, 1.235 versus 0.779 rad. This small interface check is separate from the noisy studies and the five deterministic examples.

When extending the comparison, keep each scene and all of its variants together. Freeze the models, thresholds and selection rule before opening test targets.

## What else can fail?

[Section 5](Replay.ipynb) estimates the initial phase and both gradients from all 32 frames. The [whole-map test](science/RECONSTRUCTION.md) requires every interior pixel to meet 80 mrad phase and 16 mrad/pixel derivative limits, with an independently bounded horizontal ramp coefficient of ±10 mrad. The correction recovered 780 of 1,600 changing maps, versus 566 for linear correction and 729 with switching. On 800 stationary fields, weighting won 796 to 786. These retrospective counts use simulation truth.

The [display test](science/REPORTING.md) separately asks whether selected regions can be shown. All 24 procedures failed calibration and withheld all 1,920 test displays.

Section 6 checks whether alternate Fourier origins or a change in spatial correspondence alters a reading. The [vacuum collection](https://github.com/DL4EM/michack3-trustworthy-holography/blob/6fdbd786ccd36db7eb5dbd4d4bf4ab925c674e17/data/README.md) uses exposure labels for pairing. Those labels cannot establish independent repeats. Physical interpretation requires independent registration, signed carrier, tilt and phase calibration. A magnetic field estimate additionally needs geometry and separation of electrostatic effects.

[Compatible inputs](INPUTS.md) · [Measured diagnostics](science/REFERENCE.md) · [Sources and transformations](ATTRIBUTION.md) · [Starter license](STARTER-LICENSE.txt) · [Author’s acknowledgment](../CONTRIBUTIONS.md)
