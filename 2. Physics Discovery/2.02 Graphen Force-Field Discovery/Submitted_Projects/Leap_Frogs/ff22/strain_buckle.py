"""A7 feasibility: can the in-plane strain field around a 3-fold Si tell a planar Si from a buckled one?
(a) MACE: Si held in the plane (h = 0, coord_study.scan_start) vs the free buckled relax (h ≈ 0.85 Å).
(b) VFF at a MATCHED projected first shell: r0_SiC tuned so that planar and buckled Si both give the measured projected
    Si-C (1.59 / 1.62 Å); then the outer shells are the only difference. Compared with the statistical error of a shell
    radius averaged over the movie (σ ≈ 0.08 Å per atom) and the scale calibration (±0.7 %). -> strain_buckle.json"""
import json, os, numpy as np
from ase.io import read, write
from scipy.optimize import brentq
EDGES = [0.1, 2.0, 2.9, 3.4, 4.0, 4.6, 5.2, 6.0]

def proj(a):
    k = a.get_chemical_symbols().index("Si"); L = a.cell.diagonal()[:2]
    return (a.positions[:, :2] - a.positions[k, :2] + L / 2) % L - L / 2, k

def shells(a, ref):
    p, _ = proj(a); r0 = np.hypot(*proj(ref)[0].T); r = np.hypot(*p.T); out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (r0 > lo) & (r0 < hi)
        if m.any(): out.append((float(r0[m].mean()), int(m.sum()), float(r[m].mean())))
    return out

ref = read("models/Si_sub3.extxyz"); res = {}
# (a) MACE
fp = "models/coord/Si_sub3_planar_mace.extxyz"
if not os.path.exists(fp):
    from ase.optimize import BFGS; from ase.constraints import FixCartesian; from coord_study import scan_start, calculator
    s, fix = scan_start("Si_sub3", 0.0); s.set_constraint(FixCartesian(fix, mask=(0, 0, 1))); s.calc = calculator("mace32")
    s.rattle(0.005, seed=2); BFGS(s, logfile=None, maxstep=0.15).run(fmax=0.02, steps=800); write(fp, s)
P, B = shells(read(fp), ref), shells(read("models/coord/Si_sub3_up_mace.extxyz"), ref)
print("MACE (no matching): shell r, n, planar, buckled, buckled - planar")
for (r, n, a), (_, _, b) in zip(P, B): print(f"  {r:.2f} Å n {n:2d}  {a:.3f}  {b:.3f}  {b - a:+.3f}")
res["mace"] = [dict(r=r, n=n, planar=a, buckled=b) for (r, n, a), (_, _, b) in zip(P, B)]
# (b) VFF at matched projected first shell
from vff import Topology, relax
p0 = json.load(open("params_mace.json"))["mace_vff"]; T = Topology(ref)
k = ref.get_chemical_symbols().index("Si"); L = ref.cell.diagonal()[:2]
far = list(np.where(np.hypot(*((ref.positions[:, :2] - ref.positions[k, :2] + L / 2) % L - L / 2).T) > 7.0)[0])
def run(r0, planar):
    a = ref.copy(); z0 = np.median(a.positions[:, 2]); a.positions[:, 2] = z0
    if not planar: a.positions[k, 2] += 0.8
    a.rattle(0.002, seed=1); a.positions[k, 2] = z0 if planar else a.positions[k, 2]
    return relax(a, dict(p0, r0_SiC=r0), T, fixz=[k] + far if planar else ())
for target in (1.59, 1.62):
    row = {}
    for planar in (True, False):
        r0 = brentq(lambda r0: shells(run(r0, planar), ref)[0][2] - target, 1.3, 2.3, xtol=1e-4)
        a = run(r0, planar); h = a.positions[k, 2] - np.mean(a.positions[[i for i in T.nb[k]] if hasattr(T, "nb") else [], 2]) if False else None
        row["planar" if planar else "buckled"] = dict(r0=r0, shells=shells(a, ref))
    print(f"VFF matched first shell {target:.2f} Å: r0 planar {row['planar']['r0']:.3f}, buckled {row['buckled']['r0']:.3f}")
    for (r, n, a), (_, _, b) in zip(row["planar"]["shells"], row["buckled"]["shells"]):
        print(f"  {r:.2f} Å n {n:2d}  planar {a:.3f}  buckled {b:.3f}  diff {b - a:+.3f}  (scale ±0.7 % = ±{0.007 * r:.3f})")
    res[f"vff_matched_{target}"] = row
json.dump(res, open("strain_buckle.json", "w"), indent=1)
