# Protocol: phonon convergence and defocus

Written 17 December 2026, shortly after midnight CET, before any render in this folder beyond the gate and the vacuum focus test described below. The hash of this file, `render.py`, `analyze.py`, `focus_check.py` and `focus_check.json` is in `protocol.lock.json`.

This is a follow-up to the [thermal study](../physics-118/README.md). Nothing in `physics-118/` changes. The crystal, thermal amplitudes, seeds, optics, detector and readout are imported from that folder as they stand.

## Questions

1. Has the Ti-only gain stopped moving with the number of frozen-phonon configurations?
2. Does the Ti-only under-read at 3.1 nm survive a realistic focus error?

## What I have already seen

The Ti-only gain at 4, 8 and 16 configurations per block is published in the thermal study. At the three valid planes (3.1, 6.2 and 18.7 nm) the step from 8 to 16 was 0.020, 0.012 and 0.006. I have not rendered 32 configurations. I have not rendered any scene with a defocus other than zero. So the 32-configuration step and the whole defocus series are prospective. The 4, 8 and 16 numbers are not.

## Fixed settings

SrTiO3 [001], 3×3 cells laterally, 200 kV, 22 mrad, annular detector 60 to 110 mrad, 15.625 pm scan step, Lobato potentials, half-cell slices. Thermal amplitudes are the primary set, Jauch and Reehuis (2005), anisotropic by site. Four blocks with seeds 118001 to 118004. The + and − scenes of a pair use the same seed within a block, as in the thermal study, so part of the phonon noise cancels in the difference. Intervals are two-sided 95% t intervals over the four blocks. The gain is `analyze118.disp` applied to both scenes, difference divided by twice the imposed shift.

`render.py` copies `render118.run` and adds one argument, the probe defocus.

## Gate

G0. The copied function at zero defocus must reproduce the saved render `physics-118/thermal/Ti+10-118001-8.npz` with a largest absolute difference of 1e-6 or less. Two GPU runs of one scene differed by 4.5e-8 in the thermal study. If G0 fails, nothing else is rendered.

`analyze.py` also asserts that the saved planes give the published 4, 8 and 16 configuration gains before it reads the new ones.

## Part 1: configurations

Render Ti+10 and Ti−10 at 32 configurations per block, four blocks, eight renders.

C1. A plane has converged if the block-mean gain moves by less than 0.01 from 16 to 32 configurations. The verdict is "converged" only if all three valid planes pass. If any fails, I report which, quote the 32-configuration value, and say the gain may still be rising. I do not run 64 tonight to rescue the verdict.

C2. Reported beside C1: whether the upper end of the 95% interval at 32 configurations stays below 1 at the three valid planes.

The other five planes come out of the same renders and are reported as a table without a verdict.

## Part 2: defocus

Defocus values are −8, −4, −2, 0, +2, +4 and +8 nm. The zero entry is the saved 8-configuration render from the thermal study. For the other six I render Ti±10 and the whole-column pair (joint±10) at 8 configurations per block, four blocks, 96 renders.

Why these values. At 200 kV the wavelength is 2.508 pm, and λ/α² for 22 mrad is 5.2 nm. An operator focusing by eye on image contrast is plausibly off by a few nanometres. So ±2 and ±4 nm sit inside one λ/α² and are the realistic range. ±8 nm is a stress case.

Sign. `focus_check.py` sends a probe through 12 nm of near-vacuum in the pinned abTEM 1.0.12. With `defocus=+40 Å` the probe is sharpest 40 Å below the entrance surface. With −40 Å it is sharpest at the entrance and already diverging. So a positive value here puts the crossover inside the specimen. +2 nm is close to the middle of the 3.1 nm slab.

The verdicts use the 3.1 nm plane only.

D1. A defocus is valid if every readout finds all 16 sites, in both pairs. An invalid defocus is reported as "readout failed" and leaves D2 and D3.

D2. "The under-read persists" if the upper end of the 95% interval of the Ti-only gain is below 1 at every defocus from −4 to +4 nm. If a defocus in that range is invalid, D2 is "not established".

D3. "Focus sensitive" if the largest and smallest block-mean Ti-only gain from −4 to +4 nm differ by more than 0.05. Otherwise "no material sensitivity within ±4 nm".

D4. Control. The whole-column gain should stay within 0.05 of 1. Where it does not, I flag the Ti-only number at that defocus as affected by the readout and not by oxygen.

±8 nm is reported in the same table and does not enter D2 or D3. The thicker planes are saved and tabulated without a verdict, because a fixed defocus means something different at each depth.

## What this cannot show

It is one material, one zone axis and one set of optics, in simulation. Other aberrations, source size, scan noise and detector noise are absent. The thermal model is Einstein, with no correlated motion. Four blocks give wide intervals. A converged gain at 32 configurations says nothing about whether the amplitudes are right.

## Reporting

Every verdict is reported as it falls, including a failed C1. `verify.py` will check the protocol hash and the render hashes and rebuild `results.json` byte for byte with NumPy and SciPy only.
