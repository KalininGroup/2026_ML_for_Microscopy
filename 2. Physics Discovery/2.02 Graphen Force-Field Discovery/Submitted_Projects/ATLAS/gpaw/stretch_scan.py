"""
Si-C bond stretch scan and other large distortions of the relaxed SiC3

The Si is moved along the 3-D direction of ONE Si-C bond, so that this bond has length r.
  frozen     : every other atom stays at the relaxed SiC3 position, one single point per r
  relaxed    : the Si-C distance is held at r (ASE FixBondLength), the C atoms more than
               PIN_RADIUS from the Si are pinned, everything else relaxes to fmax 0.05 eV/A
Extra training data (single points, frozen lattice):
  inplane    : Si slid flat (same height) along the projected direction of the same bond,
               offset x in A, + = away from that C, - = towards it
  outofplane : Si moved straight up/down, offset in A (-0.755 makes the site flat)
  rattle     : the Si and its 3 C shaken by a Gaussian of --stdev A per x/y/z, the rest by 0.05 A,
               frames with C-C < 1.25 A or Si-C < 1.50 A redrawn (--n frames).
               --whole-cell shakes every atom by --stdev instead, with no filter.

Usage (needs a finished `relax.py SiC3` at the production settings, ecut 612):
  python stretch_scan.py frozen  --dry-run                    show the geometry, no GPAW
  mpiexec -n 24 gpaw python stretch_scan.py frozen            all 11 r values
  mpiexec -n 24 gpaw python stretch_scan.py relaxed --points 1.90
  mpiexec -n 24 gpaw python stretch_scan.py inplane          (or outofplane)
  mpiexec -n 24 gpaw python stretch_scan.py rattle --stdev 0.15 --n 10
  ... --fast                                                  cheap test settings (300 eV, k 2x2x1)

Every point is its own row in results/stretch/<mode>_r<r>.db, so a killed job skips
finished points, and relaxed points can run as separate jobs at the same time.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixBondLength
from ase.db import connect
from ase.io import read
from ase.optimize import BFGS
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s  # noqa: E402
import helpers as h  # noqa: E402

FROZEN_GRID = [1.55, 1.62, 1.68, 1.72, 1.766, 1.80, 1.86, 1.95, 2.10, 2.30, 2.60]
RELAXED_GRID = [1.62, 1.70, 1.76, 1.90, 2.10]
INPLANE_GRID = [-0.30, -0.24, -0.16, -0.08, 0.08, 0.16, 0.24, 0.30]   # A; 0 is the frozen r = 1.766 point
OUTOFPLANE_GRID = [-0.75, -0.50, -0.25, 0.25, 0.50]                 # A
GRIDS = {'frozen': FROZEN_GRID, 'relaxed': RELAXED_GRID, 'inplane': INPLANE_GRID, 'outofplane': OUTOFPLANE_GRID}
RELAX_FMAX = 0.05           # eV/A
RELAX_STEPS = 200
PIN_RADIUS = 5.0            # A: C atoms farther than this from the Si are fixed in the relaxed runs
                            # (in the 4x4 cell that is the outer 7 C atoms)

START_KEY = {'structure': 'SiC3', 'ecut': 612, 'kx': 4, 'force_tol': 0.0257}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('mode', choices=['frozen', 'relaxed', 'inplane', 'outofplane', 'rattle'])
    p.add_argument('--points', type=float, nargs='+', help='r values / offsets in A (default: the full grid)')
    p.add_argument('--stdev', type=float, default=0.15, help='rattle: Gaussian width per x/y/z, A')
    p.add_argument('--n', type=int, default=10, help='rattle: number of frames')
    p.add_argument('--whole-cell', action='store_true', help='rattle: shake every atom by --stdev, no filter')
    p.add_argument('--frames', type=int, nargs='+', help='rattle: only these frame numbers (for tests)')
    p.add_argument('--fast', action='store_true', help='cheap test: 300 eV, k 2x2x1, fmax 0.10, 20 steps')
    p.add_argument('--start', help='optional .traj/.xyz/.extxyz with the relaxed SiC3 (default: results/relax db)')
    p.add_argument('--dry-run', action='store_true', help='build and check the geometries, no GPAW')
    return p.parse_args()


def apply_fast():
    """Same cheap settings as settings.FAST, without editing settings.py."""
    s.FAST = True
    s.ECUT = 300
    s.KPTS = {'size': (2, 2, 1), 'gamma': True}


def start_structure(path=None):
    """Relaxed SiC3, shifted so the Si sits in the middle of the cell (no bond crosses the cell edge)."""
    if path:
        atoms = read(path, index=-1)
    else:
        db_path = h.result_db_path('relax', 'SiC3')
        row = h.finished_row(connect(db_path), **START_KEY) if db_path.exists() else None
        if row is None:
            raise LookupError(f'no finished production relaxation {START_KEY} in {db_path}; '
                              'run relax.py SiC3 first or pass --start <file>')
        atoms = row.toatoms()
    atoms.constraints = []
    atoms.calc = None
    si = h.si_index(atoms)[0]
    centre = atoms.cell.sum(axis=0) / 2
    centre[2] = atoms.positions[si, 2]
    atoms.translate(centre - atoms.positions[si])
    atoms.wrap()
    return atoms, si


def bond_partner(atoms, si):
    """The C neighbour whose bond we stretch: the lowest-index of the three nearest C."""
    carbons = [a.index for a in atoms if a.symbol == 'C']
    d = atoms.get_distances(si, carbons, mic=True)
    nn = sorted(carbons[k] for k in np.argsort(d)[:3])
    return nn[0], nn


def stretched(atoms, si, c, r):
    """Copy of atoms with the Si moved along the c->Si direction so that |Si - c| = r."""
    at = atoms.copy()
    v = at.positions[si] - at.positions[c]
    at.positions[si] = at.positions[c] + r * v / np.linalg.norm(v)
    return at


def shifted(atoms, si, c, mode, x):
    """inplane: Si moved by x along the flat c->Si direction; outofplane: Si moved by x along z."""
    at = atoms.copy()
    if mode == 'inplane':
        v = at.positions[si] - at.positions[c]
        v[2] = 0.0
        at.positions[si] += x * v / np.linalg.norm(v)
    else:
        at.positions[si, 2] += x
    return at


RATTLE_BACKGROUND = 0.05    # A; the rest of the sheet, same as the existing rattles
MIN_CC, MIN_SIC = 1.25, 1.50  # A; frames with a C-C or Si-C closer than these distance values are redrawn


def rattled(atoms, stdev, i, site, si=None, nn=None):
    """
    Frame i of a large rattle. 
    site=True: the Si and its 3 C neighbours are shaken by stdev
    (Gaussian, per x/y/z), the other atoms by RATTLE_BACKGROUND, and frames where two atoms come
    unphysically close (C-C < MIN_CC or Si-C < MIN_SIC) are skipped, so frame i is the i-th
    acceptable draw. 
    site=False: every atom shaken by stdev, no filter.
    Deterministic: every MPI rank and every rerun builds the same frame.
    """
    base = int(round(stdev * 10000)) * 1000          
    if not site:
        at = atoms.copy()
        at.rattle(stdev=stdev, seed=base + i)
        return at
    width = np.full(len(atoms), RATTLE_BACKGROUND)
    width[[si] + list(nn)] = stdev
    others = [k for k in range(len(atoms)) if k != si]
    found = -1
    for seed in range(base, base + 20000):
        at = atoms.copy()
        at.positions += np.random.RandomState(seed).normal(size=at.positions.shape) * width[:, None]
        if shortest_cc(at) >= MIN_CC and at.get_distances(si, others, mic=True).min() >= MIN_SIC:
            found += 1
            if found == i:
                at.info['seed'] = seed
                return at
    raise RuntimeError(f'could not find {i + 1} acceptable frames at stdev {stdev}')


def distorted(atoms0, si, c, mode, x, stdev=None, nn=None, site=True):
    if mode in ('frozen', 'relaxed'):
        return stretched(atoms0, si, c, x)
    if mode == 'rattle':
        return rattled(atoms0, stdev, int(x), site, si, nn)
    return shifted(atoms0, si, c, mode, x)


def describe(atoms, si, c, nn):
    """Numbers stored with every point (and printed): the three Si-C bonds and the Si height."""
    d = atoms.get_distances(si, nn)
    others = [n for n in nn if n != c]
    return dict(r_A=float(atoms.get_distance(si, c)),
                other_bonds_A=[float(x) for x in atoms.get_distances(si, others)],
                dz_Si_vs_neighbours_A=float(atoms.positions[si, 2] - atoms.positions[nn, 2].mean()),
                all_bonds_A=[float(x) for x in d])


def single_point(atoms, label):
    atoms.calc = h.gpaw_calculator(label, structure='SiC3')
    atoms.get_forces()
    return atoms


def relaxed_point(atoms0, si, c, r, pinned, fmax, steps):
    s.TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    traj = s.TRAJ_DIR / f'stretch_relaxed_r{r:.3f}_ecut{s.ECUT}.traj'
    if traj.exists() and traj.stat().st_size > 0:
        atoms = read(traj, index=-1)                  # continue a killed run
        atoms.calc = None
        parprint(f'r = {r:.3f}: continuing from {traj}')
    else:
        atoms = stretched(atoms0, si, c, r)           # start from the frozen geometry
    atoms.set_constraint([FixAtoms(indices=pinned), FixBondLength(si, c)])
    atoms.calc = h.gpaw_calculator(f'stretch_relaxed_r{r:.3f}', structure='SiC3')
    opt = BFGS(atoms, maxstep=0.1, trajectory=str(traj), append_trajectory=True,
               logfile=str(s.LOG_DIR / f'bfgs_stretch_r{r:.3f}.log'))
    opt.run(fmax=fmax, steps=steps)
    atoms.get_forces()
    return atoms, opt.nsteps


def for_db(atoms):
    """Copy with no constraints and the RAW forces."""
    raw_f = atoms.get_forces(apply_constraint=False)
    e = atoms.get_potential_energy()
    out = atoms.copy()
    out.constraints = []
    out.calc = SinglePointCalculator(out, energy=e, forces=raw_f)
    return out


def label(mode, x, stdev):
    return f's{stdev:.3f}_f{int(x):02d}' if mode == 'rattle' else f'r{x:.3f}'


def main():
    args = parse_args()
    if args.fast:
        apply_fast()
    fmax = 0.10 if args.fast else RELAX_FMAX
    steps = 20 if args.fast else RELAX_STEPS
    if args.mode == 'rattle':
        grid = args.frames if args.frames is not None else list(range(args.n))
    else:
        grid = args.points or GRIDS[args.mode]

    atoms0, si = start_structure(args.start)
    c, nn = bond_partner(atoms0, si)
    d_si = atoms0.get_distances(si, range(len(atoms0)), mic=True)
    pinned = [i for i in range(len(atoms0)) if i != si and d_si[i] > PIN_RADIUS]
    parprint(f'{args.mode}: Si {si}, bond to C {c}, neighbours {nn}, '
             f'r0 = {atoms0.get_distance(si, c):.4f} A; ecut {s.ECUT}, k {s.KPTS["size"]}'
             + (f', fmax {fmax}, {len(pinned)} pinned C' if args.mode == 'relaxed' else '')
             + (f', stdev {args.stdev} A' if args.mode == 'rattle' else ''))
    for x in grid:
        at = distorted(atoms0, si, c, args.mode, x, args.stdev, nn, not args.whole_cell)
        geo = describe(at, si, c, nn)
        move = np.linalg.norm(at.positions - atoms0.positions, axis=1)
        parprint(f'  {label(args.mode, x, args.stdev)}: Si-C bonds {np.round(geo["all_bonds_A"], 3).tolist()}, '
                 f'dz {geo["dz_Si_vs_neighbours_A"]:.3f} A, mean/max atom move {move.mean():.3f}/{move.max():.3f} A, '
                 f'shortest C-C {shortest_cc(at):.3f} A')
    if args.dry_run:
        return

    s.LOG_DIR.mkdir(parents=True, exist_ok=True)
    for x in grid:
        lab = label(args.mode, x, args.stdev)
        db = connect(h.result_db_path('stretch', args.mode, lab))
        h.clear_empty_rows(db)
        key = {'mode': args.mode, 'r': round(float(args.stdev if args.mode == 'rattle' else x), 3),
               'ecut': s.ECUT, 'kx': s.KPTS['size'][0]}
        if args.mode == 'rattle':
            key['snap'] = int(x)
            key['site'] = not args.whole_cell

        def compute(x=x, lab=lab):
            if args.mode == 'relaxed':
                atoms, n = relaxed_point(atoms0, si, c, x, pinned, fmax, steps)
            else:
                atoms = distorted(atoms0, si, c, args.mode, x, args.stdev, nn, not args.whole_cell)
                atoms, n = single_point(atoms, f'stretch_{args.mode}_{lab}'), 0
            f = atoms.get_forces()                    # with constraints: what the optimiser saw
            data = dict(describe(atoms, si, c, nn), steps=n, fmax_reached=float(np.linalg.norm(f, axis=1).max()),
                        si=si, c=c, neighbours=nn, pinned=pinned if args.mode == 'relaxed' else [])
            return for_db(atoms), data

        h.run_checkpoint(db, key, compute)


def shortest_cc(atoms):
    """Shortest C-C distance: a warning sign if a big rattle squeezes two C together."""
    cs = [a.index for a in atoms if a.symbol == 'C']
    d = atoms.get_all_distances(mic=True)[np.ix_(cs, cs)]
    return float(d[d > 0].min())


if __name__ == '__main__':
    main()
