# DFT-derived electrostatics for ppafm (Challenge 1.4, v1.1 experiment)

Computed with PySCF 2.15 (B3LYP/def2-SVP, density fitting) on planar MMFF geometries.
For each molecule: `<name>.xyz` (geometry, Angstrom, molecule in the xy plane) and
`<name>_charges.json`:
- `charges_esp_atoms_only`: ESP-fitted atomic charges (e), drop-in replacement for Gasteiger.
- `charges_esp`: same, plus for Cl/Br one extra off-site charge ("sigma-hole extra point")
  per halogen at 1.5 A (Cl) / 1.6 A (Br) beyond the halogen along the C-X bond.
  Extra-point positions in `extra_points_bohr` (Bohr, same frame as the xyz after Angstrom->Bohr),
  their charges are the LAST entries of `charges_esp` (after the atoms).
- ESP fit RMS (a.u.): TOAT-Cl-2Br 0.00152 atoms-only -> 0.00057 with extra points.
Same atom order as the xyz. Total charge constrained to 0.
