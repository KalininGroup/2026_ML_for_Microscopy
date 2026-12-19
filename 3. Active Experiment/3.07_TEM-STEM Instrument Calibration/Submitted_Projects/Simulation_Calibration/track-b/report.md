# Camera calibration and angular intensity in gold diffraction

Les Fortiches | Challenge 3.7, Track B

## What the camera length explains

We calibrated the camera length on one gold diffraction ring. The lattice model predicted four other radii within one pixel of their measured positions. TEM-view still concentrated more intensity into discrete spots than we observed experimentally.

## Data and calibration

We analysed `au_xgrating_20cm.tif`, a 256 × 256 pattern from Carter Francis’s [Pyxem 4D STEM Demo Data](https://doi.org/10.5281/zenodo.15490547) (CC BY 4.0). Pyxem describes this gold grating measurement as position-averaged convergent-beam electron diffraction (PACBED). We adopted 200 kV and a detector pitch of 55 μm from the [pyxem calibration example](https://pyxem.org/v0.21.0/examples/processing/calibrating_recip_space.html). Magnification and defocus were unavailable.

To preserve the nominal angular sampling, we converted the experimental camera length of 200 mm to 625 mm for the simulator’s 44 mm detector with 256 pixels across. We fitted a Gaussian peak on a quadratic background to the azimuthally averaged 220 ring. Its radius of 69.24 pixels and the gold lattice parameter of 4.0782 Å gave a reciprocal spacing of 0.010017 Å⁻¹ per pixel. We changed only `camLCal` in the generic 200 kV profile, setting it to 1.09471.

The inferred experimental camera length was 218.94 mm, compared with 216.08 mm in pyxem’s published output. Omitting opposite pairs of 30° sectors gave 218.19–219.73 mm. Shifting the centre by up to half a pixel along each axis gave 218.66–219.05 mm. These ranges describe sensitivity within one pattern. They exclude systematic uncertainty in detector pitch and peak modelling.

## Where the simulation differs

For 111, 200, 311 and 222, measured radii minus lattice predictions were −0.03, −0.75, +0.32 and +0.90 pixels. We assessed angular intensity separately using TEM-view’s gold nanoparticles on carbon. Within ±2 pixels of the 220 radius, we divided the standard deviation of 36 sector means by their mean. This coefficient of variation was 0.029 experimentally and 1.711 in the simulation. Gaussian smoothing of the simulation with a standard deviation of four pixels reduced it to 0.735.

Across 162 combinations of centre, sector count, angular offset and annular width, the coefficient ranged from 0.019 to 0.056 experimentally, 0.952 to 2.839 in the simulation and 0.516 to 0.773 after smoothing.

## Does averaging over grains explain the difference?

We varied only the in-plane rotations of gold particles in 256 simulations. In each of eight batches, we averaged the first 1, 4, 16 or 32 intensity images before measuring angular variation. The median coefficient fell from 1.655 to 0.799, 0.387 and 0.260, respectively. Even the lowest value at 32 configurations (0.180) exceeded the experimental value.

This test isolates orientation sampling in the model. The selected-area simulation and the grating measurement differ in specimen and acquisition mode. We did not simulate scanning a convergent probe.

## Reproduction

Run all cells in `TrackB.ipynb` with [TEM-view](https://github.com/Advanced-EM/TEM-view/tree/54f8bba11a448ea0872020695580ede2923d27b8) and the [hackathon kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc) by Roberto dos Reis. A temporary in-memory hook varies orientations. The unmodified control matched the kit image exactly. See `grains.json` for batch results.
