# QE reference for SiC3 (Si substitutional in graphene)

Converged Quantum ESPRESSO reference used to cross-check GPAW (Ameyo) and MACE-MP-0.

## Files

| File | What it is |
|---|---|
| `SiG2.in` / `SiG2.out` | Relaxation of SiC3 (Elena). Converged: 10 BFGS steps, final energy −581.6943347376 Ry, `JOB DONE`. |
| `final.xyz` | Relaxed geometry from `SiG2.out` (same as `DFT_Si_graphene_relaxed_PBE_4x4.xyz` in Drive). |
| `scan_p0.00.in` | Undisplaced point of the in-plane Si vibration scan (Daniel). SCF on Elena's relaxed geometry, same settings. |
| `QE_SiC_scan.csv` | Vibration scan: Si moved toward one C neighbour, lattice frozen. all 7 points (−0.24 to +0.24 Å; positive = toward the C). |

## Settings (same in both runs)

- PBE; QE 7.5 (conda-forge), Google Colab
- Pseudopotentials: `C.pbe-n-kjpaw_psl.0.1.UPF`, `Si.pbe-nl-rrkjus_psl.1.0.0.UPF`
- 4×4 supercell, 31 C + 1 Si, a = 2.467 Å (cell 9.868 Å), cell height 16.0 Å
- `ecutwfc` 45 Ry, `ecutrho` 360 Ry, k-points 4×4×1
- Smearing MV, `degauss` 0.02 Ry
- Relaxation: `forc_conv_thr` 1e-3 Ry/bohr (0.0257 eV/Å), `etot_conv_thr` 1e-5 Ry, `conv_thr` 1e-7 (scan: 1e-8), `mixing_beta` 0.3

## Results

| | QE (this folder) | GPAW (Ameyo, MV 0.01 Ry) | MACE-MP-0 | STEM frames |
|---|---|---|---|---|
| Si–C 3D | 1.758 Å | 1.766 Å | 1.805 Å | — |
| Si height over its 3 C (Δz) | 0.73 Å | 0.755 Å | 0.87 Å | — |
| Projected Si–C | 1.598 Å | 1.597 Å | 1.581 Å | 1.593 Å (strict SiC3, n = 103) |

Vibration scan (frozen lattice): k = 38.3 eV/Å² → ħω = 75.5 meV (3-, 5- and 7-point fits agree within 0.1 meV). The well is anharmonic: at 0.24 Å the energy rises 1.33 eV toward the C but only 0.92 eV away from it (cubic term ≈ 14 eV/Å³), i.e. the Si–C repulsion is steeper than the pull. MACE on the same frozen lattice: 22.5 eV/Å² → 57.8 meV. EELS (Hage 2020): 55 meV. A frozen lattice gives an upper bound. Hage et al. (Science 2020, p. 5) get 52 meV for a 13-atom fragment (Si + 12 C) and 55 meV with full phonons (p. 4); MACE shows the same trend (56.6 → 48.9 meV with Si + 3 C moving). The matching GPAW calculation is `gpaw/phonon.py` (branch `gpaw-phonon`).

Note: an earlier run, `SiG_r2`, was cancelled and never converged; it is not a reference.
