---
name: qmc-solver
description: Conventions, design decisions, measured accuracy and pitfalls of the strained QMC solver in src/cascade_sol/solver (segment CT-HYB, dynamical mean field steered by the impurity level, maximum-entropy spectra). Use when changing, reviewing or debugging the solver, when computing cascades with analysis/run_qmc.py, when changing strain, temperature, eps or statistics, and before trusting or quoting any feature of a QMC spectrum.
---

# The strained QMC solver

## Model

- Per spin and valley: 4 c and 2 f orbitals. The f block is written in the basis of its upper and lower level, which strain separates by 50.8 meV per 1 %.
- Interactions and mean field are those of the dataset (`lmf`): U between f electrons, WAV between f and c, V between c electrons, the last two in mean field.
- Strain and relaxation terms: arXiv:2405.13880, Eq. 22, 23 and Table 1, row "BM: 1.05". They exist for theta 1.05 and w0/w1 0.8 only, so `OTHER_BANDS` in `analysis/run_qmc.py` varies the unstrained part alone.
- `strain_percent` is the relative strain between the layers, as in the STM papers.
- The supplement of arXiv:2509.19436 prints the relaxation velocity v2 as an f-c34 coupling. The original definition (c12 block) is right: with it the deviation from the reference spectra is 1.6, with the printed one 2.9.
- The hybridisation between the two f levels is dropped, as in arXiv:2509.19436.

## Decisions that the code cannot explain

- **The impurity level is the input, the filling is the output.** Solving the chemical potential for a fixed self-energy diverges at fractional fillings. The compressibility for the next step is learned from the last two steps.
- **Equal levels are averaged.** Without strain, noise alone polarises the two levels at zero filling and spoils the low energies.
- **Spectra come from the Green function, not from the self-energy.** The route through the self-energy gives false double peaks (splitting 40 to 56 meV for the same data).
- **The continuation needs the full covariance of the samples.** With independent errors it merges two real peaks of the far branch. `spectrum` picks the smoothest spectrum whose chi-square is within sqrt(2N) of the best.
- **`local_green` runs on one thread.** In parallel it is three times slower, because the small inversions compete in LAPACK.
- The number of threads does not change the result: every chain has its own seed.

## Accuracy (measured on 2026-12-18)

- **Without strain** the solver agrees with the QMC of the dataset: correlation of the sharpened maps 0.96, splitting 26.4 against 25.2 meV, and G(iw) within 0.5 % at most frequencies (2 % at the lowest).
- **With strain, take 5 meV as the uncertainty of a splitting.** At 0.15 % strain with relaxation, the model agrees: the band energies at Gamma match within about 1 meV, and the two levels at K are 36 meV apart here and 38 meV in the dataset. The local spectra do not: the raw peaks are 35 and 31 meV apart, the sharpened ones 32.0 and 27.2 meV, and G(iw) is 5 to 10 % smaller here at the lowest frequencies.
- None of these explains the difference: the sign of the strain, other forms of the relaxation terms, the dropped hybridisation between the levels, 127 instead of 469 k points, the strained shape of the Brillouin zone (below 1 %), continuing the sum of both levels instead of each one.
- Impurity and lattice Green functions agree within 1 to 2 % for each level separately.
- The far branch lies within 1 meV of the distance between the levels from 0.2 to 0.5 % strain, for eps 5.3 to 10, and for 5.8 and 11.6 K. At 0.1 % the levels are only 5 meV apart, and the branch cannot be read (7 to 27 meV, depending on the reading).
- Relaxation leaves the splitting unchanged at 0.4 % strain and lowers it by 3 meV at 0.3 %.
- Features come in steps of 0.8 meV, the energy step of the simulated STM map.

## Run times

On the DGX Spark with 18 threads, a cascade with 41 fillings takes 11 to 16 minutes and a point at zero filling 40 to 70 seconds. The whole of `analysis/run_qmc.py` takes 3 hours and overwrites the stored results.
