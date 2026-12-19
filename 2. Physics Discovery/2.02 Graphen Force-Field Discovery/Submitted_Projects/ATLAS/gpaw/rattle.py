"""
Extra training data: shake the relaxed structure slightly and compute energy + forces (no relaxation).

Usage (needs a finished relax.py for the same structure):
  python rattle.py SiC3 --dry-run
  mpiexec -n 24 gpaw python rattle.py SiC3
Each snapshot is its own row in results/rattle/, so a killed job continues where it stopped.
"""

import argparse
import sys
from pathlib import Path

from ase.db import connect
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s  # noqa: E402
import helpers as h  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('structure', choices=s.STRUCTURES)
    p.add_argument('--n', type=int, default=s.RATTLE_N, help='number of snapshots')
    p.add_argument('--stdev', type=float, default=s.RATTLE_STDEV, help='displacement, Angstrom')
    p.add_argument('--dry-run', action='store_true', help='check the relaxed structure exists, no GPAW')
    return p.parse_args()


def snapshot(name, i, stdev):
    atoms = h.relaxed_structure(name)
    start = h.build_structure(name)
    atoms.set_initial_magnetic_moments(start.get_initial_magnetic_moments())
    atoms.rattle(stdev=stdev, seed=1000 + i)          # same seed -> same snapshot on every MPI rank
    atoms.calc = h.gpaw_calculator(f'rattle_{name}_{i:02d}', structure=name)
    atoms.get_forces()
    return atoms, {}


def main():
    args = parse_args()
    name = args.structure
    atoms = h.relaxed_structure(name)                  # fails early if relax.py has not finished
    if args.dry_run:
        parprint(f'[dry-run] {name}: relaxed structure found ({len(atoms)} atoms), '
                 f'{args.n} snapshots, stdev {args.stdev} A')
        return

    db = connect(h.result_db_path('rattle', name))
    h.clear_empty_rows(db)
    for i in range(args.n):
        key = {'structure': name, 'snap': i, 'stdev': args.stdev, 'ecut': s.ECUT}
        h.run_checkpoint(db, key, lambda: snapshot(name, i, args.stdev))


if __name__ == '__main__':
    main()
