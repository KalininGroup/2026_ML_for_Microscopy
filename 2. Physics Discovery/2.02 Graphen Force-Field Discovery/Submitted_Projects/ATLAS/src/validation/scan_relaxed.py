"""Relaxed scans with far atoms anchored (removes rigid-translation zero mode).
Moved atom: xy fixed on the line, z free. Atoms farther than R_ANCHOR (in-plane) fixed in xy."""
import sys, warnings, json
import numpy as np
from ase.io import read
from ase.build import graphene
from ase.optimize import BFGS
from ase.constraints import FixCartesian
from mace.calculators import mace_mp
warnings.filterwarnings("ignore")
calc = mace_mp(model="medium", default_dtype="float64", device="cpu")
R_ANCHOR = 5.0
geo = json.load(open("geometry.json"))

def scan(at0, i, j, tag, ds):
    out = []
    u = at0.get_distances(i, [j], mic=True, vector=True)[0]; u[2] = 0
    r0p = np.linalg.norm(u); u /= r0p
    dxy = at0.get_distances(i, range(len(at0)), mic=True, vector=True)
    far = [k for k in range(len(at0)) if np.linalg.norm(dxy[k, :2]) > R_ANCHOR]
    for d in ds:
        at = at0.copy(); at.calc = calc
        at.positions[i, :2] += d * u[:2]
        at.set_constraint([FixCartesian(i, mask=(True, True, False)),
                           FixCartesian(far, mask=(True, True, False))])
        BFGS(at, logfile=None).run(fmax=0.01, steps=400)
        vv = at.get_distances(i, [j], mic=True, vector=True)[0]
        out.append((d, np.linalg.norm(vv[:2]), np.linalg.norm(vv), at.get_potential_energy()))
        print(tag, d, out[-1][-1]); sys.stdout.flush()
    with open(f"scanrelax_{tag}.csv", "w") as f:
        f.write("shift_A,r_proj_A,r_3D_A,E_eV\n")
        for r in out: f.write(",".join(map(str, r)) + "\n")

ds = np.round(np.arange(-0.40, 0.401, 0.08), 3)
si = read("Si_graphene_5x5_relaxed.xyz"); si.pbc = True
d3 = si.get_distances(0, range(len(si)), mic=True)
scan(si, 0, int(np.argsort(d3)[1]), "SiC", ds)
pr = graphene(formula="C2", a=geo["a0_A"], size=(5, 5, 1), vacuum=8.0); pr.pbc = True
d3 = pr.get_distances(0, range(len(pr)), mic=True)
scan(pr, 0, int(np.argsort(d3)[1]), "CC", ds)
