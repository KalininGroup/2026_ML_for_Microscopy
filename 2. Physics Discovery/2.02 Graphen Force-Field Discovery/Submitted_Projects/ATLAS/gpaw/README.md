# gpaw/: GPAW (PBE) reference data for Challenge 2.2

**Owner:** Ameyo · **Team:** ATLAS · **Challenge:** ML for Microscopy Hackathon 2026, 2.2 Graphene Force-Field Discovery

## Purpose

1. **Cross-check** the team's Quantum ESPRESSO (QE) and MACE-MP-0 results for a substitutional Si in graphene (SiC3)
   with an independent DFT code (GPAW, PBE).
2. **Produce DFT training data** (energies + forces) for the ML potential (NequIP).

The STEM coordinates are 2-D, noisy and beam-damaged, so they are not used as DFT input. They tell us which Si
sites exist and they are the **test**: the model must reproduce the measured projected Si–C
distance (strict SiC3 median 1.593 Å) and the C–C distance (1.42 Å).

## The five structures (4×4 graphene supercell, 16 Å vacuum)

| Name | What it is | Atoms |
|---|---|---|
| `pristine` | perfect graphene, reference | 32 C |
| `SiC3` | one C replaced by Si (3 C neighbours); Si buckles out of the sheet | 31 C + Si |
| `SiC4` | Si in a divacancy (two C removed, 4 C neighbours); the vacancy case | 30 C + Si |
| `Si_pair` | two neighbouring C replaced by Si (Si–Si dimer in the lattice) | 30 C + 2 Si |
| `Si_adatom` | extra Si on top of a C–C bond (bridge site), spin-polarised | 32 C + Si |

## Files

Same layout as my `catalytic_interface` project: one settings file, one helpers file, one script per task, each with `--dry-run`.

| File | What it does |
|---|---|
| `settings.py` | every number: lattice constant, supercell, cutoff, k-points, smearing, fmax, rattle settings |
| `helpers.py` | `gpaw_calculator`, `build_structure`, `geometry` (Si–C as STEM sees it), `run_checkpoint`, database helpers |
| `relax.py <structure>` | relaxes one structure (BFGS) |
| `rattle.py <structure>` | extra training data: 20 copies of the relaxed structure with every atom shifted randomly by ~0.05 Å, energy + forces each (no relaxation) |
| `export.py [structure]` | collects everything into `.extxyz` for the ML potential |
| `run_local.sh`, `run_fg.sh` | run a job on a PC (WSL): in the background / in the foreground |
| `setup_env.sh` | **once**, on the cluster login node: installs GPAW (conda-forge, OpenMPI) only if it is missing |
| `job.sh` | Slurm job for one CPU node (partition `normal`, 24 cores, 100 GB) |
| `submit_all.sh` | submits relax + rattle for the structures; each rattle waits for its relax |

Every job can be restarted with the same command: finished database rows are skipped and a relaxation continues
from its trajectory.

## Settings (current values)

Matched to the team's QE run (16 Dec 01:41 IST).

| Setting | GPAW | QE | Note |
|---|---|---|---|
| XC functional | PBE | PBE | same |
| Cell | 4×4 supercell, fixed cell | 4×4, C31Si (32 atoms), fixed cell | same (MACE run was 5×5) |
| Pseudopotentials | GPAW PAW datasets 24.11 | pslibrary PAW | different libraries; expect differences of ~0.01 Å |
| Cutoff | 612 eV | ecutwfc 45 Ry (= 612 eV), ecutrho 360 Ry | ecutrho has no GPAW equivalent (GPAW sets its own density grid) |
| k-points | 4×4×1, Γ-centred | 4×4×1 (unshifted, includes Γ) | same |
| Smearing | Marzari–Vanderbilt 0.136 eV (0.01 Ry) | mv, degauss 0.02 Ry (= 0.272 eV) | different; the projected Si–C distance agrees to 0.001 Å, so no rerun was needed |
| SCF mixing | GPAW default | mixing_beta 0.3 | different algorithms; only affects speed, not the answer |
| Lattice constant a0 | 2.467 Å | 2.467 Å | same |
| Vacuum | 16 Å | 16 Å | same |
| Force threshold | 0.0257 eV/Å | 1e-3 Ry/Bohr (= 0.0257 eV/Å) | same |
| Spin | off (SiC3) | off assumed (QE default) | adatom only is spin-polarised here |
| `FAST = True` | 300 eV, 2×2×1, 0.1 eV/Å | | cheap smoke test; its files are kept apart by cutoff |

Compare: 3-D Si–C, Si height above the sheet, and **Δz = Si height above its own 3 C neighbours**
(`dz_Si_vs_neighbours_A`), which is what sets the projected Si–C length.

## Run on a PC (WSL, GPAW in `~/gpaw-env`)

```
cd gpaw                                  # inside the repo
python relax.py SiC3 --dry-run           # check the structure, no GPAW
bash run_fg.sh relax.py SiC3             # keep the window open until it finishes
tail -f logs/bfgs_SiC3.log               # progress, in a second window
```

## Run on the cluster (Slurm)

```
git clone https://github.com/XxAragon120xX/ml-microscopy-challenge-2.2.git
cd ml-microscopy-challenge-2.2 && git checkout gpaw-ameyo && cd gpaw
bash setup_env.sh                        # once, on the login node (needs internet)
bash submit_all.sh SiC3 --relax-only     # first the SiC3 cross-check
bash submit_all.sh                       # then all five structures, relax + rattle
squeue -u $USER                          # job list
tail -f logs/bfgs_SiC3.log               # relaxation progress
conda activate gpaw && python export.py  # when the jobs are done -> export/*.extxyz
```
`job.sh` asks for partition `normal`, 1 node, 24 cores, 100 GB, 48 h; change the `#SBATCH` lines if the cluster differs.

## Outputs

| Path | Content |
|---|---|
| `results/relax/summary_<structure>.json` | energy, 3-D Si–C bonds, projected Si–C (Å and px), Si height; for SiC3 also the MACE and STEM numbers to compare |
| `results/relax/`, `results/rattle/` | ASE databases (one row per finished calculation) |
| `traj/relax_<structure>_ecut<E>.traj` | every relaxation step |
| `logs/` | GPAW logs (`gpaw_*.txt`), BFGS logs, job output |
| `export/<structure>_GPAW.extxyz`, `export/all_GPAW.extxyz` | positions (Å), energy (eV), forces (eV/Å); no stress. Each frame has `structure`, `kind` (relax/rattle), `step`, `code`, `xc`, `ecut` in its info line |

## Numbers to compare SiC3 with

| Quantity | MACE-MP-0 | STEM (strict SiC3, frames 1–32) | QE | GPAW |
|---|---|---|---|---|
| Si–C, 3-D | 1.805 Å | – | 1.758 Å | 1.766 Å |
| Si height above sheet | 1.54 Å | – | 1.28 Å | 1.31 Å |
| Δz (Si height above its 3 C) | 0.87 Å | – | 0.73 Å | 0.755 Å |
| Si–C, projected (seen from above) | 1.581 Å | 1.593 Å (95 % range 1.569–1.617) | 1.598 Å | 1.597 Å |

Si height above sheet is measured from the mean height of the 15 farthest C atoms (same as `helpers.geometry`); the QE value is computed the same way from `src/validation/qe/final.xyz`.

## Status (Dec 16, 03:00 IST)

- Settings matched to the QE run, including lattice constant (2.467 Å), vacuum (16 Å) and force threshold (0.0257 eV/Å).
- SiC3 relaxation with these settings running on a local PC; all five structures ready for the cluster.
