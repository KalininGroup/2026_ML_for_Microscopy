# Pre-registration · 1.18 thermal motion and thickness

16 December 2026 · Same Sites 3d49281 · Private · Not launched

This file fixes the simulation matrix and the decision rules before any displaced scene is rendered with thermal motion. It extends Part B of the [counter-design](../../Submission%20review/Jury%2016/Counter-design.md). The archived [render.py](../shift-study/render.py), its lock, the 64 scenes and every existing result stay untouched. New code and outputs live only in this folder.

Written by Claude Fable 5.2 as reported by the session. The effort level is not reported to the model.

## Environment

The 64 archived scenes were rendered in the Python bundled with the Microscopy Hackathon 3 application. The same interpreter ran the smoke test.

| Item | Value |
|---|---|
| Python | 3.12.12, MSC v.1944, 64-bit, Windows 11 10.0.26300 |
| abTEM | 1.0.12 |
| ASE | 3.30.0 |
| NumPy / SciPy | 2.5.4 / 1.18.1 |
| Numba / Dask | 0.68.1 / 2026.11.0 |
| FFT backend | FFTW through pyFFTW 0.15.1 |
| Device / precision | CPU, float32 |

The full package list, 192 lines, is in [requirements.lock.txt](requirements.lock.txt). The interpreter sits under `%APPDATA%\Microscopy Hackathon 3\runtime\cc9c11310ff8357c118ef65a1af0e7f6\venv`.

## Smoke test

[smoke.py](smoke.py) rendered the null scene only, 64 cells deep with an exit plane every 8 cells. No displaced scene was rendered, so no hypothesis outcome has been seen. [Record](smoke/smoke.json).

- The 8-cell plane of the static run matches archived scene 000 within 2.2 × 10⁻⁸.
- The static run took 68 s. Two thermal configurations took 132 s, so 66 s per configuration per scene.
- All values were finite.

Mean detector signal for the null scene:

| Thickness (nm) | 3.1 | 6.2 | 9.4 | 12.5 | 15.6 | 18.7 | 21.9 | 25.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Static, ×10⁻³ | 1.15 | 1.02 | 0.87 | 0.86 | 0.80 | 0.81 | 0.82 | 0.86 |
| Thermal, ×10⁻³ | 4.52 | 10.08 | 14.81 | 18.59 | 22.11 | 25.42 | 29.31 | 32.82 |

The static signal does not grow with thickness. With thermal motion it grows about sevenfold from 3.1 to 25 nm and is four times the static value even at 3.1 nm. Most of the signal a real detector collects is absent from the static model. The smoke test used placeholder amplitudes, so these figures show feasibility only.

**Null-scene pilot.** [readout.py](readout.py) loads the archived fit from read.py unchanged and reads the null planes. The static null reads under 0.005 pm at every thickness. With two thermal configurations the null reads 2 to 11 pm, rising with thickness. That is sampling noise as large as the shifts under test. The scan covers one cell, so the readout's 16 cells are copies and do not average it down. Shared seeds within a pair should cancel much of it, and Stage 0 below measures how much before any hypothesis scene is rendered.

## Open item before launch

The thermal amplitudes must come from a published table. Candidate source: Abramov et al., Acta Crystallographica B (1995), 296 K. I have not read the table, and an attempt to fetch it from open databases on 16 December returned no displacement parameters. From memory the B factors are near 0.62, 0.44 and 0.73 Å² for Sr, Ti and O, which gives per-direction amplitudes of 0.089, 0.075 and 0.096 Å. In abTEM `sigmas` is the standard deviation along each direction in Å. The confirmed numbers and their source go into the lock file before launch, and the production script reads them from the lock. Isotropic amplitudes are a simplification, since oxygen is anisotropic.

## Matrix

Fifteen scenes. Each displaced scene has a mirror, so gain is half the difference in read displacement divided by the imposed shift.

| Condition | Shifts along x | Scenes |
|---|---|---:|
| Null | 0 | 1 |
| Ti only | ±5, ±10, ±20 pm | 6 |
| Apical O only | ±10 pm | 2 |
| Ti and O together | ±10 pm | 2 |
| Ti and O opposed | ±10 pm | 2 |
| Ti only along y | ±10 pm | 2 |

Physical settings copy render.py: 200 kV, 22 mrad, 60 to 110 mrad detector, Lobato potential, finite projection, half-cell slices, 3×3 cells, 192 grid points, 32×32 scan, no tilt or astigmatism.

Each scene is rendered twice at 64 cells: once static and once with thermal motion. Both are read at eight thicknesses from 3.1 to 25.0 nm.

Thermal motion uses four blocks with seeds 118001 to 118004 and four configurations per block. Every scene shares each block's seed, so a pair sees the same configurations. Intensities are averaged within a block before readout. Standard errors come from the spread across the four blocks. Four blocks leave three degrees of freedom, so intervals use the t multiplier 3.18 in place of 2. One scene rendered twice with seed 118001 must be identical, or the pairing is void.

The primary readout is the archived Gaussian fit at 15.625 pm per pixel, with the archived sampling phases and no noise, imported unchanged. Starter and U-Net readouts are secondary.

Thickness stops at 25 nm. At that depth the probe cone is about as wide as the 11.7 Å box, and gate V4 decides whether the deepest planes count. Going past 30 nm needs a larger box and is outside this protocol.

## Validity gates

| Gate | Requirement |
|---|---|
| V0 | Static 8-cell planes match the archived scenes within 10⁻⁶. Met for the null scene |
| V1 | Revised after the null pilot and before any displaced render. The static null reads under 0.5 pm at each thickness. The thermal null is reported per block, and each mirrored pair's mean displacement must lie within the null's block spread |
| V2 | Column rung of the control ladder: Ti and O together read within 0.05 of gain 1 at each thickness, with its interval covering 1 |
| V2a | Analytic rung: the archived analytic scene, matched to each plane's contrast, reads within 0.02 of gain 1 through the same readout |
| V3 | Doubling to eight configurations per block moves the Ti-only gain at 10 pm and 3.1 nm by under 0.02. Double all scenes once if not |
| V4 | A 5×5 box with 320 grid points moves the Ti-only gain at 10 pm by under 0.03 at each thickness, static and thermal |

A thickness that fails the static part of V1, or V2, V2a or V4, gives no interpretable Ti-only number. It is reported as failed and excluded from every rule below.

## Hypotheses and decision rules

| Rule | Statement | Decision |
|---|---|---|
| T1 | Static, 3.1 nm: Ti-only gain plus O-only gain equals the joint gain within 0.05, and the opposed gain equals their difference within 0.05 | Holds: gain is a species weight. Fails: report each condition and drop the weight language |
| T2 | With thermal motion at 3.1 nm, Ti-only gain at 10 pm stays within 0.10 of the static 0.50 | Holds: the static value replicates |
| T3 | Under-reading persists: the upper end of the gain's interval is below 0.90 at each valid thickness | If the lower end reaches 0.90 at a thickness, the half-response is a static-lattice artefact there. The 9.77 pm figure is then withdrawn as a physical expectation and kept as a property of the static model |
| T4 | Gain rises with shift under thermal motion at 3.1 nm: 20 pm minus 5 pm exceeds 0.10 | Fails: the rise was specific to the static model |

A gain between the T3 bounds is inconclusive and reported as such. The gain curve against thickness is reported with its standard errors at all valid thicknesses, with no claim about its shape.

Expectation, recorded before any displaced thermal scene exists: the smoke test shows thermal scattering dominates the signal, so I lean toward the Ti-only gain rising above the static 0.50. T2 may fail while T3 holds. I am not confident.

## Stage 0 · sizing pilot

Before any hypothesis scene, render only the null and the joint ±10 pm control with thermal motion, in four blocks. The joint scene is a control with an expected gain of 1. Choose the configurations per block, 4, 8 or 16, as the smallest that brings the block standard error of the joint gain to 0.03 or less at 3.1 and 12.5 nm. If 16 does not, the thermal comparison is not feasible in this box and the report says so. No Ti-only or O-only thermal scene is rendered during Stage 0.

## Compute and fallback

The 66 s figure was probably measured with all cores busy, so parallel scenes may not scale. Two concurrent scenes are timed before any wall time is quoted.

Fifteen thermal scenes at 16 configurations need about 4.4 hours in sequence, plus 17 minutes for the static set. Scenes can run in parallel on the 32-core machine. V4 adds four larger renders.

If the projected wall time exceeds five hours, drop in this order: the y pair, the ±5 and ±20 pm scenes, then two configurations per block instead of four. Without the ±5 and ±20 pm scenes T4 is untested and the report says so.

## Order

1. Rohit confirms the amplitudes and approves this file. The hash record is regenerated.
2. Static set and T1.
3. Stage 0, which fixes the configurations per block.
4. Thermal set, then the gates, then T2 to T4.
5. The calibration tool in Step 3 uses only thicknesses that passed the gates. Anything else is marked uncalibrated.

## What the result can support

Statements about this multislice model of SrTiO₃. It is not a physical validation and says nothing measured about a specimen. Smeaton et al. (2023) and Harikrishnan and Muller (2025) describe related under-reading.
