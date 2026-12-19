"""
Collect every GPAW energy + forces into .extxyz files for the ML potential.

Usage:  python export.py            all structures that have results
        python export.py SiC3       one structure
Writes export/<structure>_GPAW.extxyz (relaxation steps + rattled snapshots) and
export/all_GPAW.extxyz. Units: energy eV, forces eV/A, positions A. No stress.
"""

import sys
from pathlib import Path

from ase.calculators.singlepoint import SinglePointCalculator
from ase.db import connect
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s  # noqa: E402
import helpers as h  # noqa: E402


def frames(name):
    out = []
    traj = s.TRAJ_DIR / f'relax_{name}_ecut{s.ECUT}.traj'
    if traj.exists():
        for i, at in enumerate(read(traj, index=':')):
            out.append(tagged(at, at.get_potential_energy(), at.get_forces(), name, 'relax', i))
    path = h.result_db_path('rattle', name)
    if path.exists():
        for row in connect(path).select():
            if row.natoms > 0:
                out.append(tagged(row.toatoms(), row.energy, row.forces, name, 'rattle', row.snap))
    return out


def tagged(atoms, energy, forces, name, kind, i):
    at = atoms.copy()
    at.calc = SinglePointCalculator(at, energy=energy, forces=forces)
    at.info.update(structure=name, kind=kind, step=int(i), code='GPAW', xc=s.XC, ecut=s.ECUT)
    return at


def main():
    names = sys.argv[1:] or s.STRUCTURES
    s.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    everything = []
    for name in names:
        fr = frames(name)
        if fr:
            write(s.EXPORT_DIR / f'{name}_GPAW.extxyz', fr, format='extxyz')
            everything += fr
        print(f'{name}: {len(fr)} configurations')
    if everything:
        write(s.EXPORT_DIR / 'all_GPAW.extxyz', everything, format='extxyz')
    print(f'total {len(everything)} configurations -> {s.EXPORT_DIR}')


if __name__ == '__main__':
    main()
