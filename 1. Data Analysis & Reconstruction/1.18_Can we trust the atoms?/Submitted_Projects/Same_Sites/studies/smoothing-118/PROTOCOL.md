# Protocol · does a Gaussian filter change the simulated Ti-shift gain?

16 December 2026 · Same Sites 47336ee · Private · Written before any filtered gain was computed

The [thermal study](../physics-118/README.md) found that a Ti-only shift is under-read in noiseless, unfiltered simulated images. The challenge asks about enhancement. This checks whether the Gaussian filter itself moves that read. It reuses the saved renders and runs no new simulation.

## What is fixed

- **Renders**: `physics-118/thermal`, four blocks of four frozen-phonon configurations (seeds 118001 to 118004), and `physics-118/static`. Nothing in `physics-118` is written.
- **Readout**: the archived Gaussian fit at 15.625 pm per pixel over four sampling phases, as in the thermal study. With no filter this folder's code must return the saved static gains and the saved four-configuration gains exactly, or nothing is reported.
- **Filter**: a Gaussian filter applied to the periodic 32 × 32 tile in Fourier space, which is exact periodic convolution with no edge. It is applied before the image is resampled and before it is divided by its maximum.

## Filter widths

On the ten experimental frames the starter's filter is σ = 1 px and the median nearest reference spacing is 12.69 px, so σ is 0.0788 of a spacing. The nearest bright columns in SrTiO₃ along [001] are Sr and Ti–O, 276.1 pm apart.

| Level | σ | Role |
|---|---|---|
| literal | 15.625 pm, one readout pixel | secondary |
| matched | 21.76 pm, 0.0788 of 276.1 pm | **primary** |
| double | 43.52 pm | secondary |

## Outcome and rule

Gain is recovered over imposed shift for the ±10 pm Ti pair, as before. For each block the difference is filtered gain minus unfiltered gain on the same renders. The interval is the mean over four blocks ± 3.182 standard errors.

- **Changes the gain**: the interval excludes 0 and the mean difference is at least 0.02 in size.
- **No material change**: the whole interval lies inside ±0.02.
- **Inconclusive**: anything else.

The headline is the primary width at the three planes that passed every registered gate: 3.1, 6.2 and 18.7 nm. All eight thicknesses and all three widths are shown. The other pairs (Ti ±5, Ti ±20, O, joint, opposed) are reported the same way as secondary.

## Controls

- Joint ±10 gain stays within 0.02 of its unfiltered value.
- The null scene's displacement stays below the unfiltered noise floor for that thickness in `physics-118/calibration.json`.
- All 16 sites are found in every readout.

A failed control is reported beside the result it affects.

## Limits fixed in advance

- Noiseless images only. This tests whether the filter biases the read. It does not test filtering of noisy images, which would need a new registered matrix.
- The readout is the Gaussian fit. The experimental results used the starter finder, so nothing carries across.
- One material, one set of optics, simulation only.
