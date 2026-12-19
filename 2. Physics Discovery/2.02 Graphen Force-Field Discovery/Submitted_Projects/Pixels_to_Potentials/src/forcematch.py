"""Distil MACE-MP-0 into an explicit valence force field around Si (force matching).

Simple 'scan' estimates of the Si-C stiffness depend on which neighbouring terms are assumed
to cancel (breathing scan 26.5, single-bond scan 36.5 eV/A^2). Here all local terms are fitted
together. Configurations: the MACE-relaxed Si-graphene sheet with every atom within 6 A of
the Si randomly displaced (3D, s.d. 0.04 A). Model:

    E = sum_bonds k_t/2 (r - L_t)^2 + sum_angles g_t/2 (cos th - c_t)^2,

bond types t: Si-C, C-C; angle types (by centre and members): C-Si-C, Si-C-C, C-C-C.
Both forms are linear in (k, k L) and (g, g c), so the fit is linear least squares on the
MACE forces of the atoms within 3.2 A of the Si (Si, first and second shell), which are
dominated by the fitted terms. A held-out set of configurations tests the fit.

Usage: python forcematch.py <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from ase.io import read

torch.set_default_dtype(torch.float64)
N_TRAIN, N_TEST, SIGMA = 40, 10, 0.04
RNG = np.random.default_rng(11)


def topology(atoms):
    pos, cell = atoms.positions, np.diag(atoms.cell)
    d = pos[None] - pos[:, None]
    d[..., :2] -= cell[:2] * np.round(d[..., :2] / cell[:2])
    r = np.linalg.norm(d, axis=-1)
    sym = np.array(atoms.get_chemical_symbols())
    i, j = np.where((r > 0.1) & (r < 2.1))
    bonds = np.stack([i[i < j], j[i < j]], 1)
    nbr = [j[i == k] for k in range(len(pos))]
    angles = [(n[p], c, n[q]) for c, n in enumerate(nbr) for p in range(len(n)) for q in range(p + 1, len(n))]
    return bonds, np.array(angles), sym


def basis_energies(x, cell, bonds, angles, btype, atype, nb, na):
    """Energies whose linear combination is the model: per type, sum r^2/2, -sum r, cos^2/2, -cos."""
    d = x[bonds[:, 1]] - x[bonds[:, 0]]
    d = torch.cat([d[:, :2] - cell[:2] * torch.round(d[:, :2] / cell[:2]), d[:, 2:]], 1)
    r = d.norm(dim=1)
    v1 = x[angles[:, 0]] - x[angles[:, 1]]; v2 = x[angles[:, 2]] - x[angles[:, 1]]
    v1 = torch.cat([v1[:, :2] - cell[:2] * torch.round(v1[:, :2] / cell[:2]), v1[:, 2:]], 1)
    v2 = torch.cat([v2[:, :2] - cell[:2] * torch.round(v2[:, :2] / cell[:2]), v2[:, 2:]], 1)
    cos = (v1 * v2).sum(1) / (v1.norm(dim=1) * v2.norm(dim=1))
    out = []
    for t in range(nb):
        m = btype == t
        out += [(0.5 * r[m] ** 2).sum(), -(r[m]).sum()]
    for t in range(na):
        m = atype == t
        out += [(0.5 * cos[m] ** 2).sum(), -(cos[m]).sum()]
    return out


def main(out_dir):
    from mace.calculators import mace_mp
    out_dir = Path(out_dir)
    calc = mace_mp(model="medium", default_dtype="float64", device="cpu")
    relaxed = read(out_dir / "results" / "mace_si_graphene_relaxed.xyz")
    i_si = relaxed.get_chemical_symbols().index("Si")
    cell_np = np.diag(relaxed.cell)
    d = relaxed.positions - relaxed.positions[i_si]
    d[:, :2] -= cell_np[:2] * np.round(d[:, :2] / cell_np[:2])
    dist = np.linalg.norm(d, axis=1)
    moved, fit_atoms = np.where(dist < 6.0)[0], np.where(dist < 3.2)[0]

    bonds, angles, sym = topology(relaxed)
    is_si = sym == "Si"
    btype = torch.tensor(np.where(is_si[bonds].any(1), 0, 1))                     # 0 Si-C, 1 C-C
    atype = torch.tensor(np.where(is_si[angles[:, 1]], 0,                          # 0 C-Si-C
                                  np.where(is_si[angles[:, [0, 2]]].any(1), 1, 2)))  # 1 Si-C-C, 2 C-C-C
    # keep only terms that can affect the fitted atoms' forces (both ends within 6 A)
    cell = torch.tensor(cell_np)
    bonds_t, angles_t = torch.tensor(bonds), torch.tensor(angles)

    def design(pos):
        x = torch.tensor(pos, requires_grad=True)
        es = basis_energies(x, cell, bonds_t, angles_t, btype, atype, 2, 3)
        cols = []
        for e in es:
            g, = torch.autograd.grad(e, x, retain_graph=True)
            cols.append(-g[fit_atoms].reshape(-1).numpy())
        return np.stack(cols, 1)

    A, b, At, bt = [], [], [], []
    for n in range(N_TRAIN + N_TEST + 1):
        at = relaxed.copy(); at.calc = calc
        if n > 0:
            at.positions[moved] += RNG.normal(0, SIGMA, (len(moved), 3))
        f = at.get_forces()[fit_atoms].reshape(-1)
        D = design(at.positions)
        (A if n <= N_TRAIN else At).append(D); (b if n <= N_TRAIN else bt).append(f)
    A, b, At, bt = np.vstack(A), np.concatenate(b), np.vstack(At), np.concatenate(bt)
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    rmse = lambda M, y: float(np.sqrt(np.mean((M @ p - y) ** 2)))
    # bootstrap over configurations for parameter errors
    nrow = len(fit_atoms) * 3
    boots = []
    for _ in range(200):
        idx = RNG.integers(0, N_TRAIN + 1, N_TRAIN + 1)
        rows = np.concatenate([np.arange(i * nrow, (i + 1) * nrow) for i in idx])
        boots.append(np.linalg.lstsq(A[rows], b[rows], rcond=None)[0])
    boots = np.array(boots)

    def bond(t):
        k, kl = p[2 * t], p[2 * t + 1]
        kb, klb = boots[:, 2 * t], boots[:, 2 * t + 1]
        return dict(k_eV_A2=float(k), k_err=float(kb.std()), L0_A=float(kl / k), L0_err=float((klb / kb).std()))

    def angle(t):
        g, gc = p[4 + 2 * t], p[4 + 2 * t + 1]
        gb, gcb = boots[:, 4 + 2 * t], boots[:, 4 + 2 * t + 1]
        c0 = gc / g
        th0 = np.degrees(np.arccos(np.clip(c0, -1, 1)))
        # stiffness in eV/rad^2 at the minimum: g sin^2(th0)
        return dict(g_eV=float(g), theta0_deg=float(th0),
                    k_theta_eV_rad2=float(g * (1 - c0 ** 2)),
                    k_theta_err=float((gb * (1 - (gcb / gb) ** 2)).std()))

    res = dict(n_train=N_TRAIN, n_test=N_TEST, sigma_A=SIGMA, n_fit_atoms=int(len(fit_atoms)),
               force_rmse_train_eV_A=rmse(A, b), force_rmse_test_eV_A=rmse(At, bt),
               force_sd_test_eV_A=float(bt.std()),
               Si_C=bond(0), C_C=bond(1), angle_C_Si_C=angle(0), angle_Si_C_C=angle(1), angle_C_C_C=angle(2))
    res["k_ratio_SiC_CC"] = res["Si_C"]["k_eV_A2"] / res["C_C"]["k_eV_A2"]
    (out_dir / "results" / "forcematch.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
