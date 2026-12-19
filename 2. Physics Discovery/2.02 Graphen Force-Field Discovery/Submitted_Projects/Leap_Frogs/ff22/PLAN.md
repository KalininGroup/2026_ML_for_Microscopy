# Challenge 2.2: Graphene force-field discovery (plan, 2026-12-14)
Data: external/2026_ML_for_Microscopy/2. Physics Discovery/2.2 Graphen Force-Field Discovery/data
(public, Valleti/Ziatdinov/Kalinin, Sci. Adv. 2021). Nion UltraSTEM 100 kV HAADF, 50 frames x 512^2, ~33.5 s/frame.

## Data facts (checked)
- Pixel size from the FFT {10-10} graphene spot (2.13 Å): 0.159 Å/px, FOV 8.1 nm.
  The README's "16 nm" is wrong for these 512 px frames (probably the 1024 px original). Using 16 nm gives C-C = 2.9 Å.
- Per frame: 1344-2038 C, 14-29 Si. Si sit mostly at hole edges and amorphous patches.
- Projected bond lengths (r < 1.9 Å, all frames): C-C 1.436 ± 0.125 Å (n = 117k); Si-C median 1.60 Å, sd 0.26 (n = 1845).
- Si coordination (r < 1.9 Å): 0:69, 1:220, 2:324, 3:327, 4:26. Most Si are edge or under-coordinated.
- The C-C spread (0.125 Å) is much larger than thermal vibration (~0.05 Å). Localisation error dominates, so naive
  Boltzmann inversion of g(r) gives a force constant several times too soft. This is the central pitfall.
- The scale is calibrated on graphene, so the absolute C-C length is not a result. Only ratios (Si-C/C-C), strain fields and dynamics are.
- Images are 2D projections. A 3-fold Si buckles out of plane, so its projected Si-C is shorter than the 3D bond (DFT ~1.77-1.8 Å).
- The dynamics are beam-driven (non-equilibrium). Hops are knock-on or electronic-excitation events, not thermal ones.

## Approach
1. Error model (abTEM, own pipeline). Simulate known relaxed Si-graphene cells at matched dose, probe and blur.
   Run the same peak finder on them to get the localisation error vs species and environment.
2. Reference physics (MACE-MP / own DFT, local). Relax the 3-fold substitutional Si, Si in a divacancy (4-fold) and Si at
   zigzag/armchair edges. Get the Si-C and C-C U(r), force constants and projected bond lengths.
3. Fit an interpretable potential (Morse or Tersoff-like Si-C, fixed C-C). Its relaxed and projected structures, passed
   through the error model, must reproduce the observed per-environment projected bond and strain distributions
   (forward model, not Boltzmann inversion).
4. Prediction test. Hold out frames 40-49. Predict the strain field of C-C bonds vs distance from Si, plus the Si-C/C-C ratio
   for each coordination. Compare with the data.
5. Independent validation: compare with DFT and literature Si-C values (Ramasse 2013 Nano Lett; Susi 2014 PRL,
   to verify), and check that error-model-corrected MSDs agree with phonon MSDs.
6. Stretch: track Si between frames, count hop events, compare with NEB barriers.

## Next decisions
- Which detector: use the given coordinates as-is (the challenge default) or refit sub-pixel 2D Gaussians.
- Compute: MACE runs locally (≤4 threads); DFT only if needed and only after an OK for Curta.
