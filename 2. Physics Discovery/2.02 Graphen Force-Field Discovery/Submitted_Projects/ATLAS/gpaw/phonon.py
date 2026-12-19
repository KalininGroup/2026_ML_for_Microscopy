"""
Local phonons of the Si dopant (finite differences, Gamma point), from the relaxed structure of relax.py.

The Si and its N nearest C move (+/- DELTA along x, y, z); all other atoms stay fixed.
Same idea as the 13-atom fragment of Hage et al., Science 2020 (Si + 12 C; E mode at 52 meV,
full phonons 55 meV, EELS 55 meV). With N = 12 the Si+3C and Si+9C fragments come out of the
same data for free.

Usage (needs a finished relax.py for the same structure):
    sbatch --job-name=phonon_SiC3 job.sh phonon.py SiC3            # default: Si + 12 C, 78 SCF
    sbatch --job-name=phonon_SiC3 job.sh phonon.py SiC3 --n 9      # cheaper: Si + 9 C, 60 SCF

Restartable: each displacement is saved in results/phonon/<structure>/ as soon as it is done;
running the same command again skips the finished ones.
Outputs:
    results/phonon/<structure>/RESULT.txt          modes with the largest Si in-plane weight
    results/phonon/<structure>/hessian.npy          force-constant block (eV/A^2), atom order in RESULT.txt
    export/<structure>_phonon_GPAW.extxyz           every displaced structure with energy and forces
                                                    (extra training data for the MLIP)
"""

import argparse

import numpy as np
from ase.io import read, write
from ase.parallel import parprint, world

import helpers as h
import settings as s

DELTA = 0.01  # Angstrom


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('structure', nargs='?', default='SiC3')
    p.add_argument('--n', type=int, default=12, help='number of nearest C atoms that move with the Si')
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args()


def modes(H, masses, sub, idx, isi):
    """Frequencies (meV) of the block of atoms 'sub' and the Si in-plane weight of each mode."""
    ii = [3 * idx.index(a) + k for a in sub for k in range(3)]
    Hs = H[np.ix_(ii, ii)]
    mm = np.repeat(masses[sub], 3)
    w2, v = np.linalg.eigh(Hs / np.sqrt(np.outer(mm, mm)))
    amu, eV, hbar = 1.66053907e-27, 1.602176634e-19, 1.054571817e-34
    E = np.sign(w2) * hbar * np.sqrt(np.abs(w2) * eV / 1e-20 / amu) / eV * 1000
    j = sub.index(isi)
    w = v[3 * j] ** 2 + v[3 * j + 1] ** 2
    return E, w


def main():
    args = parse_args()
    name = args.structure
    atoms0 = h.relaxed_structure(name)
    isi = h.si_index(atoms0)[0]
    d = atoms0.get_distances(isi, range(len(atoms0)), mic=True)
    order = [int(i) for i in np.argsort(d) if atoms0[int(i)].symbol == 'C']
    idx = [isi] + order[:args.n]
    jobs = [(a, k, sg) for a in idx for k in range(3) for sg in (1, -1)]
    out = s.RESULTS_DIR / 'phonon' / name
    if args.dry_run:
        parprint(f'[dry-run] {name}: {len(atoms0)} atoms, Si {isi} + {args.n} C -> {len(jobs)} SCF; '
                 f'C distances {np.round(d[order[:args.n]], 3).tolist()}')
        return
    if world.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        s.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    world.barrier()

    H = np.zeros((3 * len(idx), 3 * len(idx)))
    p0 = atoms0.get_positions()
    frames = []
    for n, (a, k, sg) in enumerate(jobs, 1):
        tag = f'd{a:02d}_{"xyz"[k]}{"p" if sg > 0 else "m"}'
        f_xyz = out / f'{tag}.extxyz'
        if f_xyz.exists():
            at = read(f_xyz)
        else:
            at = atoms0.copy()
            p = p0.copy()
            p[a, k] += sg * DELTA
            at.set_positions(p)
            at.calc = h.gpaw_calculator(f'phonon_{name}_{tag}', name)
            at.get_potential_energy()
            at.get_forces()
            write(f_xyz, at)            # ase writes on rank 0 only
        world.barrier()
        frames.append(at)
        F = at.get_forces()[idx].ravel()
        H[3 * idx.index(a) + k] += -sg * F / (2 * DELTA)
        parprint(f'[{n}/{len(jobs)}] {tag} done', flush=True)

    H = 0.5 * (H + H.T)
    masses = atoms0.get_masses()
    lines = [f'{name}: Si {isi} + {args.n} nearest C, finite differences +/-{DELTA} A, GPAW settings of settings.py',
             f'Si only (frozen lattice), in-plane k = {np.mean(np.diag(H)[:2]):.2f} eV/A^2']
    for label, n_c in [('Si+3C', 3), ('Si+9C', 9), (f'Si+{args.n}C', args.n)]:
        if n_c > args.n:
            continue
        E, w = modes(H, masses, idx[:1 + n_c], idx, isi)
        top = np.argsort(w)[::-1][:4]
        lines.append(f'{label}: ' + ', '.join(f'{E[j]:.1f} meV (Si in-plane weight {w[j]:.2f})' for j in top)
                     + f' | weighted mean {np.sum(w * E) / np.sum(w):.1f} meV')
    lines.append('Reference: Hage et al. Science 2020: 13-atom fragment E mode 52 meV; full phonons 55 meV; EELS 55 meV.')
    if world.rank == 0:
        np.save(out / 'hessian.npy', H)
        (out / 'RESULT.txt').write_text('\n'.join(lines) + '\n')
        write(s.EXPORT_DIR / f'{name}_phonon_GPAW.extxyz', frames)
    parprint('\n'.join(lines))


if __name__ == '__main__':
    main()
