"""MACE-MP-0 reference for Si-substituted graphene (Challenge 2.2 validation).
Outputs: geometry.json, scan_*.csv
"""
import json, sys, warnings
import numpy as np
from ase.build import graphene
from ase.optimize import BFGS
from ase.constraints import FixCartesian, FixAtoms
from mace.calculators import mace_mp
warnings.filterwarnings("ignore")

calc = mace_mp(model="medium", default_dtype="float64", device="cpu")
N = 5          # 5x5 supercell, 50 atoms
VAC = 16.0

def make(a, n=N):
    at = graphene(formula="C2", a=a, size=(n, n, 1), vacuum=VAC / 2)
    at.pbc = True
    at.calc = calc
    return at

# 1) lattice constant of pristine graphene (primitive cell scan)
def e_prim(a):
    at = graphene(formula="C2", a=a, size=(1, 1, 1), vacuum=VAC / 2); at.pbc = True
    at.calc = calc
    return at.get_potential_energy()
A = np.linspace(2.44, 2.50, 13)
E = [e_prim(a) for a in A]
p = np.polyfit(A, E, 2); a0 = -p[1] / (2 * p[0])
print("a0 =", a0, "C-C =", a0 / np.sqrt(3)); sys.stdout.flush()

# 2) pristine supercell (reference)
pr = make(a0)
E_pr = pr.get_potential_energy()
mu_C = E_pr / len(pr)

# 3) Si substitution
si = make(a0)
isi = 0
si.symbols[isi] = "Si"
si.positions[isi, 2] += 0.3      # break planar symmetry
BFGS(si, logfile=None).run(fmax=0.005, steps=500)
E_si = si.get_potential_energy()
pos = si.positions
d3 = si.get_distances(isi, range(len(si)), mic=True)
nn = np.argsort(d3)[1:4]
v = si.get_distances(isi, nn, mic=True, vector=True)
d_proj = np.linalg.norm(v[:, :2], axis=1)
far = np.argsort(d3)[-15:]
z_plane = pos[far, 2].mean()
h_si = pos[isi, 2] - z_plane
h_nn = pos[nn, 2].mean() - z_plane

# planar (Si constrained to plane) for buckling energy
fl = make(a0); fl.symbols[isi] = "Si"
fl.set_constraint(FixCartesian(isi, mask=(False, False, True)))
BFGS(fl, logfile=None).run(fmax=0.005, steps=500)
E_flat = fl.get_potential_energy()
dfl = fl.get_distances(isi, range(len(fl)), mic=True); dfl = np.sort(dfl)[1:4]

geo = dict(model="MACE-MP-0 medium", supercell=f"{N}x{N}", natoms=len(si),
           a0_A=a0, dCC_pristine_A=a0 / np.sqrt(3),
           dSiC_3D_A=d3[nn].tolist(), dSiC_projected_A=d_proj.tolist(),
           Si_height_above_plane_A=h_si, NN_C_height_A=h_nn,
           E_buckling_eV=E_si - E_flat, dSiC_flat_A=dfl.tolist(),
           pixel_A=0.157,
           dSiC_projected_px=(d_proj / 0.157).tolist(),
           dCC_px=a0 / np.sqrt(3) / 0.157)
json.dump(geo, open("geometry.json", "w"), indent=2)
print(json.dumps(geo, indent=2)); sys.stdout.flush()
si.write("Si_graphene_5x5_relaxed.xyz")

# 4) Scans: move the central atom along the projected bond to one neighbour.
#    rigid: everything else frozen; relaxed: atom's xy fixed on the line, z + rest free.
def scan(at0, i, j, tag, ds):
    out = []
    u = at0.get_distances(i, [j], mic=True, vector=True)[0]
    u2 = u.copy(); u2[2] = 0; r0p = np.linalg.norm(u2); u2 /= r0p
    for d in ds:
        for mode in ("rigid", "relaxed"):
            at = at0.copy(); at.calc = calc
            at.positions[i, :2] += d * u2[:2]
            if mode == "rigid":
                at.set_constraint(FixAtoms(indices=range(len(at))))
            else:
                at.set_constraint(FixCartesian(i, mask=(True, True, False)))
                BFGS(at, logfile=None).run(fmax=0.01, steps=300)
            e = at.get_potential_energy()
            vv = at.get_distances(i, [j], mic=True, vector=True)[0]
            out.append((mode, d, r0p - d, np.linalg.norm(vv[:2]), np.linalg.norm(vv), e))
        print(tag, d, out[-2][-1], out[-1][-1]); sys.stdout.flush()
    with open(f"scan_{tag}.csv", "w") as f:
        f.write("mode,shift_A,r_proj_nominal_A,r_proj_A,r_3D_A,E_eV\n")
        for r in out: f.write(",".join(map(str, r)) + "\n")

ds = np.round(np.arange(-0.40, 0.401, 0.08), 3)  # + = toward neighbour (bond compression)
scan(si, isi, int(nn[0]), "SiC", ds)
pr.positions[0, 2] += 0.0
nC = int(np.argsort(pr.get_distances(0, range(len(pr)), mic=True))[1])
scan(pr, 0, nC, "CC", ds)
print("done")
