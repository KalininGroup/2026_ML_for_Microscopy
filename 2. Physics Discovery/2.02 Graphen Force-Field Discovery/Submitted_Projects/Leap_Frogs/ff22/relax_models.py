"""Relax Si-graphene reference models with MACE-MP-0 (medium) and save them."""
import numpy as np, warnings
warnings.filterwarnings("ignore")
from ase.build import graphene
from ase.build.tools import sort
from ase.optimize import FIRE
from ase.filters import StrainFilter
from ase.io import write
from mace.calculators import mace_mp

calc = mace_mp(model="medium", default_dtype="float64", device="cpu")

# 1. lattice constant of graphene with this model
g = graphene(a=2.46, vacuum=10.0); g.calc = calc
sf = StrainFilter(g, mask=[1, 1, 0, 0, 0, 1]); FIRE(sf, logfile=None).run(fmax=1e-4, steps=500)
a = g.cell.cellpar()[0]; print("MACE graphene a = %.4f Å, C-C = %.4f Å" % (a, a / np.sqrt(3)))

def sheet(nx=8, ny=5):
    from ase.build import make_supercell
    p = graphene(a=a, vacuum=10.0)
    o = make_supercell(p, [[1, 0, 0], [1, 2, 0], [0, 0, 1]])  # orthogonal 4-atom cell
    s = o.repeat((nx, ny, 1)); s.wrap(); return s

def centre_index(s):
    c = s.cell.diagonal()[:2] / 2; return int(np.argmin(np.linalg.norm(s.positions[:, :2] - c, axis=1)))

models = {}
s = sheet(); models["pristine"] = s.copy()
# Si substitution, 3-fold, start buckled
s = sheet(); i = centre_index(s); s[i].symbol = "Si"; s.positions[i, 2] += 0.6; models["Si_sub3"] = s
# Si in divacancy, 4-fold: remove i and one neighbour, Si at midpoint
s = sheet(); i = centre_index(s); d = s.get_distances(i, range(len(s)), mic=True); d[i] = 9
j = int(np.argmin(d)); mid = s.positions[i] + 0.5 * s.get_distance(i, j, mic=True, vector=True)
del s[[max(i, j), min(i, j)]]; from ase import Atom; s.append(Atom("Si", mid)); models["Si_DV4"] = s
# Si at a hole edge: remove atoms within 3.2 Å of centre (a hole), replace one 2-coordinated edge C by Si
s = sheet(10, 6); c = s.cell.diagonal()[:2] / 2
r = np.linalg.norm(s.positions[:, :2] - c, axis=1); del s[np.where(r < 3.2)[0]]
from ase.neighborlist import neighbor_list
ii, jj = neighbor_list("ij", s, 1.7); cn = np.bincount(ii, minlength=len(s))
r = np.linalg.norm(s.positions[:, :2] - c, axis=1); edge = np.where(cn == 2)[0]
k = edge[np.argmin(r[edge])]; s[k].symbol = "Si"; models["Si_edge2"] = s

for name, s in models.items():
    s.calc = calc
    if name != "pristine":
        s.rattle(0.02, seed=1); FIRE(s, logfile=None).run(fmax=0.01, steps=3000)
    s.info["E"] = s.get_potential_energy()
    write(f"models/{name}.extxyz", s)
    si = [k for k, x in enumerate(s.get_chemical_symbols()) if x == "Si"]
    if si:
        k = si[0]; d = s.get_distances(k, range(len(s)), mic=True, vector=True)
        nn = np.where((np.linalg.norm(d, axis=1) > 0) & (np.linalg.norm(d, axis=1) < 2.2))[0]
        dz = s.positions[k, 2] - s.positions[nn, 2].mean()
        print(f"{name:9s} Si CN {len(nn)}  Si-C 3D {np.linalg.norm(d[nn],axis=1).round(3)}  proj {np.linalg.norm(d[nn,:2],axis=1).round(3)}  Si height {dz:.2f} Å")
