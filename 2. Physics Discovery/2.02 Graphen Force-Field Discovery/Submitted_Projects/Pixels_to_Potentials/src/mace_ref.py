"""Independent reference: relax a substitutional Si in graphene with MACE-MP-0.

Outputs the 3D Si-C bond length, the Si height (relative to its C neighbours and to the
far-field sheet), and the in-plane (projected) distances of the first three C shells around
Si, which are the same quantities measured in the STEM data.

Usage: python mace_ref.py <out_dir> [nx ny]
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.optimize import BFGS

A_CC = 1.42


def graphene_sheet(nx, ny, a_cc=A_CC, vacuum=20.0):
    """Orthorhombic graphene supercell, 4 atoms per cell (armchair along x)."""
    a = np.sqrt(3) * a_cc
    cell = np.array([3 * a_cc, a, vacuum])
    base = np.array([[0, 0, 0], [a_cc, 0, 0], [1.5 * a_cc, a / 2, 0], [2.5 * a_cc, a / 2, 0]])
    pos = [b + np.array([i * cell[0], j * cell[1], 0]) for i in range(nx) for j in range(ny) for b in base]
    atoms = Atoms("C" * len(pos), positions=pos, cell=[nx * cell[0], ny * cell[1], vacuum], pbc=[True, True, True])
    atoms.positions[:, 2] = vacuum / 2
    return atoms


def shells_projected(atoms, i_si, ideal):
    """Mean in-plane distance of shells 1-3 (by ideal distance) from the Si, with PBC."""
    cell = np.diag(atoms.cell)[:2]
    d = atoms.positions[:, :2] - atoms.positions[i_si, :2]
    d -= cell * np.round(d / cell)
    d0 = ideal[:, :2] - ideal[i_si, :2]
    d0 -= cell * np.round(d0 / cell)
    r, r0 = np.linalg.norm(d, axis=1), np.linalg.norm(d0, axis=1)
    out = {}
    for k, (lo, hi) in {1: (1.3, 1.6), 2: (2.3, 2.6), 3: (2.7, 3.0)}.items():
        m = (r0 > lo) & (r0 < hi)
        out[k] = dict(ideal=float(r0[m].mean()), relaxed=float(r[m].mean()), n=int(m.sum()))
    return out


def main(out_dir, nx=8, ny=14):
    from mace.calculators import mace_mp
    out_dir = Path(out_dir)
    calc = mace_mp(model="medium", default_dtype="float64", device="cpu")

    # MACE's own equilibrium C-C distance, from an energy scan of a small pristine sheet
    scan = np.linspace(1.40, 1.45, 11)
    energies = []
    for a in scan:
        s = graphene_sheet(2, 3, a_cc=a)
        s.calc = calc
        energies.append(s.get_potential_energy() / len(s))
    c2, c1, _ = np.polyfit(scan, energies, 2)
    a_eq = float(-c1 / (2 * c2))

    atoms = graphene_sheet(nx, ny, a_cc=a_eq)
    ideal = atoms.positions.copy()
    centre = np.diag(atoms.cell)[:2] / 2
    i_si = int(np.argmin(np.linalg.norm(atoms.positions[:, :2] - centre, axis=1)))
    atoms[i_si].symbol = "Si"
    atoms.positions[i_si, 2] += 0.3          # break the planar symmetry so Si can buckle
    atoms.calc = calc
    BFGS(atoms, logfile=str(out_dir / "results" / "mace_relax.log")).run(fmax=0.005, steps=400)

    pos = atoms.positions
    cell = np.diag(atoms.cell)
    d = pos - pos[i_si]
    d[:, :2] -= cell[:2] * np.round(d[:, :2] / cell[:2])
    r3 = np.linalg.norm(d, axis=1)
    nn = np.argsort(r3)[1:4]
    far = np.linalg.norm(d[:, :2], axis=1) > 8
    z_far = pos[far, 2].mean()
    res = {
        "n_atoms": len(atoms),
        "Si_C_3D_A": float(r3[nn].mean()),
        "Si_C_projected_A": float(np.linalg.norm(d[nn, :2], axis=1).mean()),
        "Si_height_vs_neighbours_A": float(pos[i_si, 2] - pos[nn, 2].mean()),
        "Si_height_vs_far_sheet_A": float(pos[i_si, 2] - z_far),
        "neighbour_height_vs_far_sheet_A": float(pos[nn, 2].mean() - z_far),
        "shells_projected": shells_projected(atoms, i_si, ideal),
        "C_C_eq_MACE_A": a_eq,
        "shell_displacements_A": {k: v["relaxed"] - v["ideal"] for k, v in shells_projected(atoms, i_si, ideal).items()},
    }
    (out_dir / "results" / "mace_si_graphene.json").write_text(json.dumps(res, indent=2))
    atoms.write(out_dir / "results" / "mace_si_graphene_relaxed.xyz")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], *(int(a) for a in args[1:3]))
