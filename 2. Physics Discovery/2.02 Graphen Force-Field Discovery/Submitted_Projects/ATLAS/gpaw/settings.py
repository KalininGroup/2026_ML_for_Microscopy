"""
Shared parameters for the Si-in-graphene GPAW runs (Challenge 2.2).
Imported by every other file: paths, scope and numerical settings only.

"""

from pathlib import Path

# --------------------------------------------------------------------------
#  Paths
# --------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / 'results'       # ase databases, one per task and structure
LOG_DIR = PROJECT_DIR / 'logs'              # GPAW text logs and job output
TRAJ_DIR = PROJECT_DIR / 'traj'             # relaxation trajectories (restartable)
EXPORT_DIR = PROJECT_DIR / 'export'         # .extxyz files for the ML potential

# --------------------------------------------------------------------------
# Scope: the five structures agreed in the team
# --------------------------------------------------------------------------

STRUCTURES = ['pristine', 'SiC3', 'SiC4', 'Si_pair', 'Si_adatom']
VALIDATION_STRUCTURES = ['SiC3']            # the QE / MACE / STEM cross-check comes first

# --------------------------------------------------------------------------
# Numerical settings
# --------------------------------------------------------------------------

# Matched to the team's QE run (16 Dec 01:41 IST): 4x4 cell, C31Si, fixed cell, PBE,
# pslibrary PAW, ecutwfc 45 Ry / ecutrho 360 Ry, k 4x4x1, Marzari-Vanderbilt smearing 0.01 Ry.
# Lattice constant, vacuum and force threshold also match the QE input (confirmed 17 Dec).
FAST = False                # True = cheap smoke-test settings
XC = 'PBE'
A0 = 2.467                  # graphene lattice constant, Angstrom (PBE)  -> same as QE
SUPERCELL = 4               # 4x4 graphene cell (32 atoms), as the QE run (MACE run was 5x5)
VACUUM = 16.0               # total vacuum along z, Angstrom             -> same as QE
ECUT = 300 if FAST else 612                         # eV; 45 Ry = 612 eV (QE ecutwfc). ecutrho has no GPAW equivalent
KPTS = {'size': (2, 2, 1) if FAST else (4, 4, 1), 'gamma': True}   # QE "4 4 1 0 0 0" also includes Gamma
OCCUPATIONS = 'marzari-vanderbilt'                  # QE smearing='mv'
SMEARING = 0.136            # eV; QE degauss = 0.01 Ry = 0.136 eV
FMAX = 0.10 if FAST else 0.0257                     # eV/A; QE default forc_conv_thr 1e-3 Ry/Bohr -> same as QE
OPT_STEPS = 300

SI_KICK = 0.3               # push Si out of plane to break the flat symmetry (as in run_mace.py)
ADATOM_HEIGHT = 2.0         # starting height of the Si adatom above the C-C bridge, Angstrom
SPIN_POLARISED = {'Si_adatom': 1.0}     # structure -> initial moment on Si (others: no spin)

# Extra training data for the ML potential: random small displacements of the relaxed structure
RATTLE_N = 5 if FAST else 20            # snapshots per structure
RATTLE_STDEV = 0.05                     # Angstrom

PIXEL_A = 0.157             # STEM pixel size, Angstrom per pixel
