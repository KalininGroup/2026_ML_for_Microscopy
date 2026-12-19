"""Independent test of an ML potential (NequIP) against the QE SiC3 reference.

The QE data were never used for training (NequIP is trained on GPAW), so this is
an out-of-sample check with a different DFT code.

Three tests, all in the same 4x4 cell as the training data (a = 2.467 A, 16 A height):

1. In-plane vibration scan, frozen lattice (same as src/validation/qe/QE_SiC_scan.csv):
   the Si moves in the plane toward one C neighbour by -0.24 ... +0.24 A, all other
   atoms fixed at Elena's QE-relaxed positions. Compares relative energies, the
   curvature k, hbar*omega for the Si alone, and the asymmetry at +/-0.24 A.
2. Relaxation of SiC3 starting from the QE geometry: projected Si-C, 3D Si-C and
   Delta z (height of the Si above its 3 bonded C).
3. Forces on the undisplaced QE geometry (should be ~0 if the model agrees with QE).

Usage (on the machine where the model was compiled):
    python nequip_vs_qe.py --model path/to/model.nequip.pt2 --device cpu --out nequip_vs_qe
    # several models (ensemble):
    python nequip_vs_qe.py --model m1.pt2 m2.pt2 m3.pt2 --out nequip_vs_qe

Writes <out>/scan.csv, <out>/summary.json and prints a short table.
Needs: ase, numpy, nequip (any version with NequIPCalculator). Run from src/validation/.
"""
import argparse
import json
import os

import numpy as np
from ase.io import read
from ase.optimize import BFGS

HERE = os.path.dirname(os.path.abspath(__file__))
QE_IN = os.path.join(HERE, 'qe', 'scan_p0.00.in')
QE_SCAN = os.path.join(HERE, 'qe', 'QE_SiC_scan.csv')
SHIFTS = np.array([-0.24, -0.16, -0.08, 0.0, 0.08, 0.16, 0.24])
HBAR_EVS = 6.582119569e-16
AMU_KG = 1.66053906660e-27
EV_J = 1.602176634e-19


def hbar_omega_meV(k_eV_A2, mass_amu=28.085):
    """Harmonic energy quantum for a single atom with curvature k (eV/A^2)."""
    k_SI = k_eV_A2 * EV_J / 1e-20
    return 1e3 * HBAR_EVS * np.sqrt(k_SI / (mass_amu * AMU_KG))


def fit_k(shifts, E, npts):
    """Curvature at the minimum from a fit to the central npts points.

    3 points: quadratic. 5 and 7 points: quartic, which absorbs the cubic and quartic
    anharmonicity (on the QE data the 5- and 7-point fits then agree: 38.3 eV/A^2).
    """
    order = np.argsort(np.abs(shifts))[:npts]
    x, y = shifts[order], E[order]
    deg = 2 if npts == 3 else 4
    c = np.polyfit(x, y, deg)
    return 2 * c[-3]


def load_calc(model, device):
    from nequip.ase import NequIPCalculator
    for name in ('from_compiled_model', 'from_deployed_model'):
        f = getattr(NequIPCalculator, name, None)
        if f is not None:
            try:
                return f(model, device=device)
            except TypeError:
                return f(model)
    raise RuntimeError('This nequip version has no from_compiled_model/from_deployed_model')


def base_structure():
    atoms = read(QE_IN, format='espresso-in')
    si = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == 'Si'][0]
    d = atoms.get_distances(si, range(len(atoms)), mic=True, vector=True)
    r = np.linalg.norm(d, axis=1)
    r[si] = np.inf
    nbr = np.argsort(r)[:3]
    target = nbr[0]
    v = d[target].copy()
    v[2] = 0.0
    u = v / np.linalg.norm(v)
    return atoms, si, nbr, target, u


def geometry(atoms, si, nbr):
    d = atoms.get_distances(si, nbr, mic=True, vector=True)
    r3d = np.linalg.norm(d, axis=1)
    rproj = np.linalg.norm(d[:, :2], axis=1)
    dz = atoms.positions[si, 2] - atoms.positions[nbr, 2].mean()
    return float(rproj.mean()), float(r3d.mean()), float(abs(dz))


def run_one(model, device, fmax):
    calc = load_calc(model, device)
    atoms0, si, nbr, target, u = base_structure()

    # 1. frozen-lattice scan
    E = []
    for s in SHIFTS:
        a = atoms0.copy()
        a.positions[si] += s * u
        a.calc = calc
        E.append(a.get_potential_energy())
    E = np.array(E)
    dE = E - E[SHIFTS == 0.0][0]

    # 3. forces at the QE minimum
    a = atoms0.copy()
    a.calc = calc
    f0 = a.get_forces()
    fmax_qe = float(np.linalg.norm(f0, axis=1).max())
    fsi_qe = float(np.linalg.norm(f0[si]))

    # 2. relaxation from the QE geometry
    a = atoms0.copy()
    a.calc = calc
    BFGS(a, logfile=None).run(fmax=fmax, steps=500)
    rproj, r3d, dz = geometry(a, si, nbr)

    k = {n: float(fit_k(SHIFTS, E, n)) for n in (3, 5, 7)}
    return dict(model=model, dE_eV=dE.tolist(),
                k_eV_A2=k, hbar_omega_meV={n: float(hbar_omega_meV(v)) for n, v in k.items()},
                rise_toward_C_eV=float(dE[-1]), rise_away_eV=float(dE[0]),
                relaxed=dict(proj_SiC_A=rproj, SiC_3D_A=r3d, dz_A=dz),
                forces_at_QE_min=dict(fmax_eV_A=fmax_qe, F_Si_eV_A=fsi_qe))


def qe_reference():
    rows = np.genfromtxt(QE_SCAN, delimiter=',', names=True, dtype=None, encoding=None)
    E = np.array([r['E_eV'] for r in rows])
    s = np.array([r['shift_A'] for r in rows])
    E = E[np.argsort(s)]
    dE = E - E[3]
    k = {n: float(fit_k(SHIFTS, E, n)) for n in (3, 5, 7)}
    return dict(dE_eV=dE.tolist(), k_eV_A2=k,
                hbar_omega_meV={n: float(hbar_omega_meV(v)) for n, v in k.items()},
                rise_toward_C_eV=float(dE[-1]), rise_away_eV=float(dE[0]),
                relaxed=dict(proj_SiC_A=1.598, SiC_3D_A=1.758, dz_A=0.73))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', nargs='+', required=True, help='compiled/deployed NequIP model file(s)')
    p.add_argument('--device', default='cpu')
    p.add_argument('--fmax', type=float, default=0.01, help='relaxation threshold, eV/A')
    p.add_argument('--out', default='nequip_vs_qe')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ref = qe_reference()
    res = [run_one(m, args.device, args.fmax) for m in args.model]

    with open(os.path.join(args.out, 'scan.csv'), 'w') as f:
        f.write('shift_A,dE_QE_eV,' + ','.join(f'dE_model{i}_eV' for i in range(len(res))) + '\n')
        for j, s in enumerate(SHIFTS):
            f.write(f'{s:.2f},{ref["dE_eV"][j]:.5f},' + ','.join(f'{r["dE_eV"][j]:.5f}' for r in res) + '\n')
    summary = dict(QE_reference=ref, models=res,
                   reference_values=dict(GPAW_relaxed=dict(proj_SiC_A=1.597, SiC_3D_A=1.766, dz_A=0.755),
                                         EELS_Hage2020_meV=55, GPAW_13atom_phonon_meV=52.4,
                                         MACE_MP0_frozen=dict(k_eV_A2=22.5, hbar_omega_meV=57.8)),
                   notes='Positive shift = Si toward one C neighbour; lattice frozen at the QE-relaxed geometry. '
                         'hbar*omega is for the Si alone (upper bound); compare with GPAW 13-atom phonons separately.')
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)

    print(f'{"":22s}{"QE":>10s}' + ''.join(f'{"model"+str(i):>10s}' for i in range(len(res))))
    rows = [('k (eV/A^2, 7-pt)', ref['k_eV_A2'][7], [r['k_eV_A2'][7] for r in res]),
            ('hbar*w Si (meV)', ref['hbar_omega_meV'][7], [r['hbar_omega_meV'][7] for r in res]),
            ('dE +0.24 toward C', ref['rise_toward_C_eV'], [r['rise_toward_C_eV'] for r in res]),
            ('dE -0.24 away', ref['rise_away_eV'], [r['rise_away_eV'] for r in res]),
            ('proj Si-C (A)', ref['relaxed']['proj_SiC_A'], [r['relaxed']['proj_SiC_A'] for r in res]),
            ('3D Si-C (A)', ref['relaxed']['SiC_3D_A'], [r['relaxed']['SiC_3D_A'] for r in res]),
            ('dz (A)', ref['relaxed']['dz_A'], [r['relaxed']['dz_A'] for r in res])]
    for name, q, ms in rows:
        print(f'{name:22s}{q:10.3f}' + ''.join(f'{m:10.3f}' for m in ms))
    print('forces at QE minimum (eV/A): ' + ', '.join(
        f'max {r["forces_at_QE_min"]["fmax_eV_A"]:.3f} / Si {r["forces_at_QE_min"]["F_Si_eV_A"]:.3f}' for r in res))


if __name__ == '__main__':
    main()
