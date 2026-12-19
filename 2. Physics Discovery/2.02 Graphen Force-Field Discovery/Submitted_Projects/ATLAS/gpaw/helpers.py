"""
Helper functions shared by the Si-in-graphene scripts.
This file imports the values from settings.py and contains functions to:
- create database path for any task-> result_db_path(kind, *labels)
- create gpaw calculators-> gpaw_calculator(label, structure, **kwargs)
- build the five structures-> build_structure(name)
- find the Si atom and its carbon neighbours-> si_index(atoms), geometry(atoms)
- delete rows left by reserve() when a run was killed-> clear_empty_rows(db)
- find finished rows matching the key-> finished_row(db, **key)
- run operations and save them to the database-> run_checkpoint(db, keys, compute)
- read a finished relaxation-> relaxed_structure(name)
"""

import sys
from pathlib import Path

import numpy as np
from ase.build import graphene
from ase.db import connect
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s  # noqa: E402


# -------------------------------------------------------------------------------------------------------------
# Function to create database path for any task
# -------------------------------------------------------------------------------------------------------------

def result_db_path(kind, *labels):
    """
    kind-> 'relax' or 'rattle'
    labels-> passed straight to the file name, e.g. result_db_path('relax', 'SiC3')
    """
    labels_list = [str(item) for item in [kind, *labels]]
    folder = s.RESULTS_DIR / labels_list[0]
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f'{"_".join(labels_list)}.db'


# -------------------------------------------------------------------------------------------------------------
# Function to create gpaw calculator for the calculation
# -------------------------------------------------------------------------------------------------------------

def gpaw_calculator(label, structure=None, **kwargs):
    """
    label-> log file name: logs/gpaw_<label>.txt
    structure-> turns on spin polarisation for the structures in settings.SPIN_POLARISED
    kwargs-> passed straight to GPAW
    gpaw is imported here so that --dry-run works without GPAW.
    """
    from gpaw import GPAW, PW

    if structure in s.SPIN_POLARISED:
        kwargs.setdefault('spinpol', True)
    s.LOG_DIR.mkdir(parents=True, exist_ok=True)
    return GPAW(
        mode=PW(s.ECUT), xc=s.XC, kpts=s.KPTS,
        occupations={'name': s.OCCUPATIONS, 'width': s.SMEARING},
        txt=str(s.LOG_DIR / f'gpaw_{label}.txt'), **kwargs)


# -------------------------------------------------------------------------------------------------------------
# Functions to build the five structures
# -------------------------------------------------------------------------------------------------------------

def pristine():
    """4x4 graphene, 21 C. Atoms 0 and 1 are bonded neighbours (A and B sublattice)."""
    atoms = graphene(formula='C2', a=s.A0, size=(s.SUPERCELL, s.SUPERCELL, 1), vacuum=s.VACUUM / 2)
    atoms.pbc = True
    return atoms


def build_structure(name):
    """
    pristine  -> perfect graphene
    SiC3      -> one C replaced by Si (3 C neighbours), Si pushed out of plane
    SiC4      -> two neighbouring C removed (divacancy), Si placed in the middle (4 C neighbours)
    Si_pair   -> two neighbouring C replaced by Si (Si-Si dimer in the lattice)
    Si_adatom -> extra Si above the middle of a C-C bond (bridge site)
    """
    atoms = pristine()
    if name == 'pristine':
        pass
    elif name == 'SiC3':
        atoms.symbols[0] = 'Si'
        atoms.positions[0, 2] += s.SI_KICK
    elif name == 'SiC4':
        mid = atoms.positions[[0, 1]].mean(axis=0)
        del atoms[[0, 1]]
        atoms.append('Si')
        atoms.positions[-1] = mid
    elif name == 'Si_pair':
        atoms.symbols[[0, 1]] = 'Si'
        atoms.positions[[0, 1], 2] += s.SI_KICK
    elif name == 'Si_adatom':
        mid = atoms.positions[[0, 1]].mean(axis=0)
        atoms.append('Si')
        atoms.positions[-1] = mid + [0, 0, s.ADATOM_HEIGHT]
    else:
        raise ValueError(f'unknown structure {name}; choose from {s.STRUCTURES}')
    if name in s.SPIN_POLARISED:
        magmoms = np.zeros(len(atoms))
        magmoms[si_index(atoms)] = s.SPIN_POLARISED[name]
        atoms.set_initial_magnetic_moments(magmoms)
    return atoms


# -------------------------------------------------------------------------------------------------------------
# Functions to describe the Si site the way STEM sees it
# -------------------------------------------------------------------------------------------------------------

def si_index(atoms):
    """Indices of all Si atoms."""
    return [a.index for a in atoms if a.symbol == 'Si']


def geometry(atoms, n_neighbours=None):
    """
    For the first Si: its C neighbours, 3-D Si-C bonds, Si-C seen from above (projected, as in STEM),
    Si height above the graphene plane. Same measures as the MACE validation script (run_mace.py).
    """
    si = si_index(atoms)
    if not si:
        return {}
    i = si[0]
    carbons = [a.index for a in atoms if a.symbol == 'C']
    d = atoms.get_distances(i, carbons, mic=True)
    if n_neighbours is None:                      # count C within 2.15 A (same cut-off as the STEM loader)
        n_neighbours = int((d < 2.15).sum()) or 3
    order = np.argsort(d)
    nn = [carbons[k] for k in order[:n_neighbours]]
    far = [carbons[k] for k in order[-15:]]
    v = atoms.get_distances(i, nn, mic=True, vector=True)
    d_proj = np.linalg.norm(v[:, :2], axis=1)
    z_plane = atoms.positions[far, 2].mean()
    return dict(
        n_C_neighbours=n_neighbours,
        dSiC_3D_A=[float(x) for x in d[order[:n_neighbours]]],
        dSiC_projected_A=[float(x) for x in d_proj],
        dSiC_projected_px=[float(x / s.PIXEL_A) for x in d_proj],
        Si_height_A=float(atoms.positions[i, 2] - z_plane),
        dz_Si_vs_neighbours_A=float(atoms.positions[i, 2] - atoms.positions[nn, 2].mean()),
    )


# -------------------------------------------------------------------------------------------------------------
# Database helpers
# -------------------------------------------------------------------------------------------------------------

def clear_empty_rows(db):
    """Delete rows left by reserve() when a run was killed before write().
    Only safe while no other process is writing to this database."""
    ids = [row.id for row in db.select() if row.natoms == 0]
    if ids:
        db.delete(ids)
    return ids


def finished_row(db, **key):
    """The finished row matching key, or None."""
    for row in db.select(**key):
        if row.natoms > 0:
            return row
    return None


def run_checkpoint(db, keys, compute):
    """
    db - connection from connect(...)
    keys - keys used to find a row in the database, e.g. {'structure': 'SiC3', 'ecut': 500}
    compute - function with no arguments, returns (atoms with calculator, data dict)
    returns (atoms, data) ; data is {} when resumed
    """
    done = finished_row(db, **keys)
    if done is not None:
        parprint(f'{keys}: already done, skipping')
        return done.toatoms(), done.data

    myid = db.reserve(**keys)
    if myid is None:
        raise RuntimeError(f'row {keys} is already reserved')
    try:
        atoms, data = compute()
        db.write(atoms, id=myid, data=data, **keys)
    except BaseException:
        del db[myid]
        raise
    energy = db.get(id=myid).get('energy')
    parprint(f'{keys}: finished, row {myid}, E = {energy} eV')
    return atoms, data


def relax_key(name):
    return {'structure': name, 'ecut': s.ECUT, 'kx': s.KPTS['size'][0], 'force_tol': s.FMAX}


def relaxed_structure(name):
    """The relaxed structure from relax.py, with its energy and forces."""
    path = result_db_path('relax', name)
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run relax.py {name}')
    row = finished_row(connect(path), **relax_key(name))
    if row is None:
        raise LookupError(f'no finished relaxation in {path}: relax.py {name} not finished')
    return row.toatoms()
