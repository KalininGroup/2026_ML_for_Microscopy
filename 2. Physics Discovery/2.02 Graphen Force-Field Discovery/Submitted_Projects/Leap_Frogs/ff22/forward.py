"""Forward model: relax a Si site with VFF parameters p, return the same observables as data_obs.py."""
import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list
from vff import Topology, relax
BINS = np.array([0, 3.5, 5.0, 6.5, 8.0, 12.0])
_BASE = {}

def base(name, z0=0.3):
    if name not in _BASE:
        s = read(f"models/{name}.extxyz"); k = s.get_chemical_symbols().index("Si")
        if name == "Si_sub3":  # neutral start: Si slightly buckled, neighbours flat
            s.positions[:, 2] = s.positions[:, 2].mean() * 0 + np.median(s.positions[:, 2]); s.positions[k, 2] += z0
        _BASE[name] = (s, Topology(s))
    return _BASE[name]

def geometry(a):
    sym = np.array(a.get_chemical_symbols()); k = int(np.where(sym == "Si")[0][0])
    i, j, D = neighbor_list("ijD", a, 2.2); m = i == k
    proj = np.linalg.norm(D[m][:, :2], axis=1); r3 = np.linalg.norm(D[m], axis=1)
    h = a.positions[k, 2] - a.positions[j[m], 2].mean()
    c = (sym[i] == "C") & (sym[j] == "C") & (i < j)
    L = np.linalg.norm(D[c][:, :2], axis=1); mid = a.positions[i[c]] + 0.5 * D[c]
    cell = a.cell.diagonal()[:2]; dv = ((mid - a.positions[k])[:, :2] + cell / 2) % cell - cell / 2
    nb = j[m]; shell1 = np.isin(i[c], nb) | np.isin(j[c], nb)
    b = np.digitize(np.linalg.norm(dv, axis=1), BINS) - 1
    mean = np.r_[L[shell1].mean(), [L[~shell1 & (b == q)].mean() if (~shell1 & (b == q)).any() else np.nan for q in range(len(BINS) - 1)]]
    obs = np.r_[proj.mean() / mean[-1], (mean[:-1] / mean[-1] - 1) * 100]
    return obs, dict(SiC_3D=r3.mean(), SiC_proj=proj.mean(), height=h, CN=int(m.sum()))

def run(p, name="Si_sub3"):
    s, T = base(name); a = relax(s, p, T); return geometry(a) + (a,)
