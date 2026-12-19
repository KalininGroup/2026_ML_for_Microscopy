"""
Relax one Si-in-graphene structure with GPAW and store the result in results/relax/.

Usage (inside the folder):
  python relax.py SiC3 --dry-run                     build and describe only, no GPAW
  mpiexec -n 24 gpaw python relax.py SiC3            real run
If the job is killed, run the same command again: it continues from the last step in traj/.
"""

import argparse
import json
import sys
from pathlib import Path

from ase.db import connect
from ase.io import read
from ase.optimize import BFGS
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s  # noqa: E402
import helpers as h  # noqa: E402

REFERENCES = {   # numbers to compare SiC3 with
    'MACE-MP-0': {'dSiC_3D_A': 1.805, 'dSiC_projected_A': 1.581, 'Si_height_A': 1.54},
    'STEM strict SiC3 median': {'dSiC_projected_A': 1.593},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('structure', choices=s.STRUCTURES)
    p.add_argument('--dry-run', action='store_true', help='build and describe the structure, no GPAW')
    return p.parse_args()


def relax(name):
    """Relax from the last saved step if a trajectory exists, else from the built structure."""
    s.TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    traj = s.TRAJ_DIR / f'relax_{name}_ecut{s.ECUT}.traj'
    if traj.exists() and traj.stat().st_size > 0:
        atoms = read(traj, index=-1)
        start = h.build_structure(name)
        atoms.set_initial_magnetic_moments(start.get_initial_magnetic_moments())
        parprint(f'{name}: continuing from {traj}')
    else:
        atoms = h.build_structure(name)
    atoms.calc = h.gpaw_calculator(f'relax_{name}', structure=name)
    BFGS(atoms, trajectory=str(traj), append_trajectory=True,
         logfile=str(s.LOG_DIR / f'bfgs_{name}.log')).run(fmax=s.FMAX, steps=s.OPT_STEPS)
    atoms.get_forces()
    return atoms, h.geometry(atoms)


def main():
    args = parse_args()
    name = args.structure

    if args.dry_run:
        atoms = h.build_structure(name)
        parprint(f'[dry-run] {name}: {len(atoms)} atoms {atoms.get_chemical_formula()}, '
                 f'ecut {s.ECUT} eV, kpts {s.KPTS["size"]}, fmax {s.FMAX}, '
                 f'spin {name in s.SPIN_POLARISED}')
        parprint('[dry-run] starting geometry:', json.dumps(h.geometry(atoms)))
        return

    s.LOG_DIR.mkdir(parents=True, exist_ok=True)
    db = connect(h.result_db_path('relax', name))
    h.clear_empty_rows(db)
    atoms, geo = h.run_checkpoint(db, h.relax_key(name), lambda: relax(name))
    geo = geo or h.geometry(atoms)

    summary = dict(structure=name, energy_eV=float(atoms.get_potential_energy()),
                   natoms=len(atoms), ecut=s.ECUT, kpts=s.KPTS['size'], a0=s.A0, **geo)
    if name == 'SiC3':
        summary['compare'] = REFERENCES
    out = s.RESULTS_DIR / 'relax' / f'summary_{name}.json'
    if out.parent.exists():
        from ase.parallel import world
        if world.rank == 0:
            out.write_text(json.dumps(summary, indent=2))
    parprint(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
