# Why the reference needs its own check

## A measurement ambiguity

![Opposite specimen and instrument ramps give the same added phase at the detector](figures/ambiguity.png)

The [plotted construction](figures/ambiguity.csv) is mathematical. Write q(x) = (x−63.5)/64 for detector column x. Its right-minus-left region contrast is one because the region centers are 64 pixels apart. A change g q(x) in specimen phase can be canceled exactly by −g q(x) in the object path. The two complex exponential factors multiply to one at each detector coordinate. With the reference unchanged, both explanations give the same intensity and the same count distribution.

Set g to −40 or +40 mrad. Identical counts are then compatible with two true contrasts 80 mrad apart. By the triangle inequality a shared estimate is wrong by at least 40 mrad in one case. The two acceptable ±30 mrad intervals do not overlap. This example deliberately exceeds the assumed ±10 mrad bound. It explains why that bound needs independent support. The cancellation is imposed at the detector plane. Motion or tilt before propagation can also change the amplitude envelope.

## A passing map can still miss the requested scalar

The [scalar and map tolerances](RECONSTRUCTION.md) answer different questions. Consider the analytical phase error e(x) = 60 sin(6πx/128) mrad, constant across rows. It lies inside the flat part of the Fourier aperture. Its magnitude is at most 60 mrad and its centered gradient is at most 60 sin(6π/128) = 8.804 mrad/pixel. Including the 10 mrad horizontal coefficient allowance gives bounds of 68.672 mrad and 8.961 mrad/pixel throughout the tested interior. Both pass the map criterion.

Yet the difference of the two regional means is 35.948 mrad, above the scalar tolerance. Conversely, an error outside both rectangles need not affect the scalar at all. The [offline arithmetic check](verify.py) evaluates this counterexample directly. It is a mathematical error pattern, separate from the simulated and experimental observations.

## What was observed in real recordings

![One measured Fourier-origin stress and a separate set of vacuum reference shifts](figures/reference.png)

**One magnetite session.** With a common origin the pooled contrast was −1.358022 rad. Centering the two arms separately gave +1.789328 rad. The two chronological halves agreed internally to within 2.30 and 3.27 mrad under those respective conventions. Both could look repeatable. Restoring the differential ramp brought the discrepancy down to 0.887 mrad at the 64-bin aperture. The smaller 8-bin aperture retained 12.844 mrad. Reprocess the original stacks using one signed origin and inspect the reference before interpreting any apparent reversal. This was an exploratory check after observing a peak mismatch. No ground-truth sign was available. [Same-session arithmetic and crossed halves](reference/README.md) · [Aggregate settings](data/reference/gauge.csv)

**Thirty-eight paired vacuum records.** Hold the frequency choice fixed and assign a different spatial coordinate to the reference, without interpolation or wraparound. At each radius, examine shifts along one axis at a time. Compare with the zero-shift reconstruction on the same support. With one-pixel changes the maximum scalar contrast change was 1.308 mrad. For shifts through eight pixels the maximum reached 11.101 mrad, while a local derivative changed by up to 97.51 mrad per native pixel. Maxima may come from different pairs. The largest observed difference cannot bound the unknown registration error. [Whole collection and subgroup summaries](data/reference/summary.csv)

This second check reused 76 public images at every radius, excluding two unmatched references. These are 38 pairs across detector regions and exposure labels, not 38 realizations of the same specimen and acquisition. No new frames were obtained. All 38 were withheld. Spatial reassignment and the magnetite Fourier-origin experiment answer different questions. Neither supplies repeated-frame accuracy or a magnetic-field measurement.

## Before an interpretation

1. Confirm arm order, signed carrier and aperture, image orientation, registration and a consistent phase branch. Recompute with a shared convention when the choice changes across arms.
2. If repeated stacks exist, check object and reference halves separately as well as together. Relative phase integration can reveal partial cancellation. Do not interpret a repeatable bias as proof of accuracy.
3. If the starting state, reference bound or magnetic separation is unknown, withhold the quantitative interpretation. Keep the diagnostic, the raw exposures and the processing settings together.

The two public sources are [Clausen and Khelfallah's off-axis stacks](https://doi.org/10.5281/zenodo.21108532) and [Luo Ye's Holograms](https://doi.org/10.5281/zenodo.22226804). Both carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processing includes Fourier filtering, reconstruction, origin and correspondence variations, registration where stated and numerical summaries. No raw image is included here.
