"""Hydrogen-terminated flakes for the TDDFT scan (dft_tddft_flake.py): atoms within R of the 3-fold Si of Si_sub3 (and of
the centre C of pristine graphene), C left with one neighbour removed, every remaining under-coordinated C capped with H
(1.09 Å along the missing bond), then relaxed with MACE-MP-0 (float64), the core around the Si held near its periodic
geometry by relaxing H and the outer ring first. -> models/flake_si.extxyz, models/flake_pristine.extxyz
(info: kicked = index of the C next to Si / the centre C, si = index of Si or -1)"""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from ase import Atoms
from ase.io import read, write
from ase.neighborlist import neighbor_list
from ase.optimize import BFGS
from ase.constraints import FixAtoms
R = 6.6  # 6.6 Å: 70 atoms, 18 H, even electron count (6.2 Å gave 15 H: odd, CP2K RKS refuses)
def cut(path, centre_si):
    a = read(path); sym = np.array(a.get_chemical_symbols())
    c = int(np.where(sym == "Si")[0][0]) if centre_si else int(np.argmin(np.linalg.norm(a.positions[:, :2] - a.cell.diagonal()[:2] / 2, axis=1)))
    d = a.get_distances(c, range(len(a)), mic=True, vector=True); keep = np.where(np.linalg.norm(d[:, :2], axis=1) < R)[0]
    f = Atoms(sym[keep], positions=d[keep] + 15.0); f.info["centre"] = int(np.where(keep == c)[0][0])
    for _ in range(3):  # drop C with a single neighbour
        i, j = neighbor_list("ij", f, 2.0); cn = np.bincount(i, minlength=len(f)); bad = [k for k in range(len(f)) if cn[k] <= 1 and k != f.info["centre"]]
        if not bad: break
        cen = f.positions[f.info["centre"]].copy(); del f[bad]; f.info["centre"] = int(np.argmin(np.linalg.norm(f.positions - cen, axis=1)))
    i, j, D = neighbor_list("ijD", f, 2.0); H = []
    for k in range(len(f)):
        if np.sum(i == k) == 2 and f[k].symbol == "C":
            v = -D[i == k].sum(0); v[2] = 0; H.append(f.positions[k] + 1.09 * v / np.linalg.norm(v))
    g = f + Atoms("H" + str(len(H)), positions=H); g.info.update(f.info); return g
from mace.calculators import mace_mp
calc = mace_mp(model="medium", default_dtype="float64", device="cpu")
for name, path, si in (("flake_si", "models/Si_sub3.extxyz", True), ("flake_pristine", "models/pristine.extxyz", False)):
    g = cut(path, si); c = g.info["centre"]
    if si: k = int(np.argsort([np.linalg.norm(g.positions[j] - g.positions[c]) if g[j].symbol == "C" else 99 for j in range(len(g))])[0])
    else: k = c
    core = [j for j in range(len(g)) if np.linalg.norm(g.positions[j, :2] - g.positions[c, :2]) < 3.5]
    g.calc = calc; g.set_constraint(FixAtoms(core)); BFGS(g, logfile=None).run(fmax=0.03, steps=400)
    g.set_constraint(); BFGS(g, logfile=None).run(fmax=0.03, steps=600)
    g.info = dict(kicked=k, si=c if si else -1); g.calc = None
    s = g.get_chemical_symbols(); print(name, len(g), {e: s.count(e) for e in set(s)}, "kicked", k, "Si-C %.3f" % (g.get_distance(c, k) if si else 0),
          "Si height %.2f" % (g.positions[c, 2] - np.median(g.positions[:, 2])) if si else "")
    write(f"models/{name}.extxyz", g)
