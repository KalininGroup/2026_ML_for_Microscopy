# Ti–O column shifts with thermal motion and thickness · SrTiO₃ [001]

16 December 2026 · Same Sites 3d49281 · Private · Simulation only · Not part of the archived record

In the archived [shift study](../shift-study/README.md), Ti was moved by ±10 pm in a 3.1 nm static slab while the oxygen in the same column stayed put. The U-Net read 9.77 pm of the 20 pm difference. The archived Gaussian fit read 41%, 50% and 63% at 5, 10 and 20 pm, and this study uses that fit throughout. This study asks whether that survives thermal motion and thickness. The [pre-registration](PREREGISTRATION_118_PHYSICS.md), [Amendment 1](AMENDMENT_1.md) and [Amendment 2](AMENDMENT_2.md) were hashed before the Ti-only thermal scenes were rendered. Corrections are in [NOTES.md](NOTES.md).

**Result.** With thermal motion, a Ti-only shift is still under-read at every thickness from 3.1 to 25 nm. The size changes: the gain is 0.78 at 3.1 nm and 0.61 to 0.71 from 6.2 to 25 nm in the registered analysis, and about 0.03 higher with more configurations. The archived 0.50 belongs to the static 3.1 nm slab. A ±10 pm Ti shift should read as roughly 16 pm of 20 at 3.1 nm with thermal motion, where the static slab gave 10. Moving the whole column reads back within 1.1% everywhere.

## Gain by thickness

Gain is recovered shift over imposed shift. Thermal rows are means over four seed blocks of four configurations, with 95% intervals across blocks.

| Thickness (nm) | 3.1 | 6.2 | 9.4 | 12.5 | 15.6 | 18.7 | 21.9 | 25.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ti only 10 pm, static | 0.503 | 0.857 | 0.772 | 0.639 | 0.762 | 0.839 | 0.631 | 0.757 |
| Ti only 10 pm, thermal | 0.779 | 0.614 | 0.664 | 0.705 | 0.697 | 0.673 | 0.676 | 0.689 |
| lower | 0.675 | 0.538 | 0.609 | 0.639 | 0.629 | 0.600 | 0.608 | 0.621 |
| upper | 0.883 | 0.691 | 0.718 | 0.770 | 0.765 | 0.746 | 0.744 | 0.757 |
| Ti only 5 pm, thermal | 0.766 | 0.605 | 0.660 | 0.697 | 0.682 | 0.668 | 0.674 | 0.681 |
| Ti only 20 pm, thermal | 0.838 | 0.663 | 0.682 | 0.727 | 0.741 | 0.708 | 0.695 | 0.713 |
| O only 10 pm, thermal | 0.223 | 0.392 | 0.345 | 0.306 | 0.300 | 0.326 | 0.319 | 0.303 |
| Ti and O together, thermal | 1.002 | 1.007 | 1.009 | 1.011 | 0.997 | 0.999 | 0.994 | 0.992 |
| Ti and O opposed, thermal | 0.682 | 0.322 | 0.351 | 0.442 | 0.483 | 0.416 | 0.391 | 0.428 |

Thermal motion removes most of the thickness oscillation seen in the static lattice. Ti-only and O-only gains add up to the whole-column gain at 3.1 nm (0.779 + 0.223 = 1.002). The opposed case does not follow from them (0.682 against 0.556), so the readout is not a fixed weighting of the two species.

## Rules

| Rule | Outcome |
|---|---|
| T1 · static gains add within 0.05 | **Fails** for the opposed case (+0.262). No species-weight language. |
| T2 · thermal Ti-only gain at 3.1 nm within 0.10 of 0.50 | **Fails.** 0.779. The 9.77 pm figure is not a thermal expectation. |
| T3 · upper interval below 0.90 at valid thicknesses | **Holds at the three valid planes** (3.1, 6.2, 18.7 nm). The same inequality is met at the other five. The margin is thin at 3.1 nm: upper end 0.883, and 0.909 with the Abramov amplitudes, so under that set the 3.1 nm plane is inconclusive. |
| T4 · gain at 20 pm exceeds gain at 5 pm by 0.10 at 3.1 nm | **Fails.** 0.072, standard error 0.027. |

My recorded expectation was that thermal motion would raise the Ti-only gain above 0.50. It did at 3.1 nm. I did not expect it to settle near 0.7 at depth.

## Gates

| Gate | Outcome |
|---|---|
| V0 · 3.1 nm planes match the archive | Pass, 7.5 × 10⁻⁸ on CPU and 1.2 × 10⁻⁷ on GPU |
| V1 · null | Pass. Static null under 0.005 pm. Thermal pair means sit inside the null's block spread (2 to 3 pm) |
| V2 · whole column within 0.05 of 1 | Pass at all thicknesses |
| V2 · whole-column interval covers 1 | **Fails at 9.4, 12.5, 15.6 and 25.0 nm.** Gains there are 0.992 to 1.011 with standard errors near 0.001 |
| V2a · analytic image at matched contrast | Pass, 1.001 |
| V3 · 4 against 8 configurations at 3.1 nm | Pass, 0.779 against 0.781 |
| V4 · 5×5 box, static | Pass, largest difference 0.013 |
| V4 · 5×5 box, thermal | **Fails at 21.9 and 25.0 nm** (0.031 and 0.036). The combined standard error is 0.022 |

Valid as registered: **3.1, 6.2 and 18.7 nm**. Dropping only the interval clause, which I wrote too tightly, gives 3.1 to 18.7 nm. Both are shown. The [calibration file](calibration.json) uses the registered set.

## Convergence, sensitivity

**Configurations.** The registered gate compared 4 and 8 configurations at 3.1 nm only. Looking at all thicknesses afterwards, the Ti-only gain rises with the number of configurations:

| Thickness (nm) | 3.1 | 6.2 | 9.4 | 12.5 | 15.6 | 18.7 | 21.9 | 25.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 per block (registered) | 0.779 | 0.614 | 0.664 | 0.705 | 0.697 | 0.673 | 0.676 | 0.689 |
| 8 per block | 0.781 | 0.655 | 0.690 | 0.728 | 0.719 | 0.695 | 0.701 | 0.716 |
| 16 per block (exploratory) | 0.800 | 0.667 | 0.698 | 0.733 | 0.722 | 0.702 | 0.709 | 0.723 |

The 8 and 16 configuration sets contain the 4, so these are nested comparisons. The registered numbers sit about 0.02 to 0.05 below the 16-configuration ones. The step from 8 to 16 is 0.02 or less everywhere, which meets the rule I wrote in the notes before reading it. At 16 per block the interval is 0.751 to 0.850 at 3.1 nm, still below 0.90. The whole-column gain does not move with configurations.

The 5×5 box at 4 configurations agrees with the 3×3 box at 16 within about 0.01 from 9.4 nm onward (0.724 against 0.723 at 25 nm). The box-size failures at 21.9 and 25.0 nm therefore look like the same low bias at 4 configurations and not a box effect. The registered valid set is kept.

**Thermal amplitudes.** The primary set is Jauch and Reehuis (2005). With the larger Abramov et al. (1995) values the Ti-only gain is 0.804 at 3.1 nm (interval 0.699 to 0.909) and 0.63 to 0.71 beyond. It differs from the primary by 0.025 or less. The Abramov values are Table 2, 296 K, model I, read from the scanned page and re-read on 16 December. They are 1.29 to 1.41 times the Jauch values, which matches Jauch and Reehuis's remark that they are about 40% high.

## Limits

- Simulation only. Nothing here is a measurement on a specimen.
- One material, one zone axis, one set of optics: 200 kV, 22 mrad, 60 to 110 mrad, no source size, no noise, no tilt, no scan distortion.
- Uncorrelated (Einstein) thermal displacements, four seed blocks. Intervals are across blocks with three degrees of freedom.
- A Ti shift with oxygen held still is a model case. Whether it occurs in a given specimen is a materials question this study does not answer.
- The under-reading of a cation in a shared cation–oxygen column is known: Smeaton et al., Nano Lett. 2023, for LaNiO₃, and Harikrishnan and Muller, Microsc. Microanal. 2025, for PbTiO₃. The contribution here is its size for a polar Ti shift in SrTiO₃ [001] and its effect on one displacement readout.

## Reproduce

```
python -E -B analyze118.py static static     # static gains from saved planes
python -E -B gates118.py                     # gates, rules, results.json
python -E -B extra118.py                     # sensitivity and 16-configuration check
python -E -B calibrate118.py                 # calibration.json for the trust tool
python -E -B verify.py                       # hashes, then every result recomputed byte for byte
```

These need NumPy and SciPy only. Rendering needs the pinned abTEM runtime; the thermal planes were rendered on an RTX 5060 through CuPy 14.2.0, which matches the CPU planes within 6 × 10⁻⁷ and the static gains within 0.00001.
