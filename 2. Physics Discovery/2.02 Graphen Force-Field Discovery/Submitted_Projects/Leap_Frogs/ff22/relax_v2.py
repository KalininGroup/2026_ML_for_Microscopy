"""Geometry test of the fine-tuned MACE v2 (trained on kick trajectories only, no relaxed-geometry target): relax
graphene (lattice constant), 3-fold Si, 4-fold Si and edge Si with v2 and compare the projected Si-C with the image fit
(1.62 +- 0.05 A, fit_exp.py) and with MACE-MP-0. The experiment's length scale is set on graphene (C-C = 1.42 A), so
the comparable number is the projected Si-C scaled by 1.42 / (model C-C). -> relax_v2.json"""
import json, sys, numpy as np, warnings
warnings.filterwarnings("ignore")
from ase.build import graphene
from ase.io import read
from ase.optimize import FIRE
from ase.filters import StrainFilter
from mace.calculators import MACECalculator, mace_mp

CC_EXP = 1.42
def calc_of(name):
    if name == "mp0": return mace_mp(model="medium", default_dtype="float64", device="cpu")
    return MACECalculator(model_paths=f"handoff_models/{name}.model", device="cpu", default_dtype="float64")

def cc_of(calc):
    g = graphene(a=2.46, vacuum=10.0); g.calc = calc
    FIRE(StrainFilter(g, mask=[1, 1, 0, 0, 0, 1]), logfile=None).run(fmax=1e-4, steps=500)
    return g.cell.cellpar()[0] / np.sqrt(3)

out = {}
for name in sys.argv[1:] or ["mp0", "mh3_ft_v2"]:
    calc = calc_of(name); cc = cc_of(calc); cc0 = None; res = dict(cc=float(cc))
    for m in ("pristine", "Si_sub3", "Si_DV4", "Si_edge2"):
        s = read(f"models/{m}.extxyz")
        if m == "pristine":  # C-C of the stored (MACE-MP-0) cells, to rescale them to this model's lattice constant
            d = s.get_all_distances(mic=True); cc0 = float(np.sort(d[0])[1:4].mean()); continue
        c = s.cell.array.copy(); c[:2] *= cc / cc0; s.set_cell(c, scale_atoms=True); s.calc = calc
        FIRE(s, logfile=None).run(fmax=0.01, steps=3000)
        k = [i for i, x in enumerate(s.get_chemical_symbols()) if x == "Si"][0]
        d = s.get_distances(k, range(len(s)), mic=True, vector=True); r = np.linalg.norm(d, axis=1)
        nn = np.where((r > 0) & (r < 2.2))[0]; proj = np.linalg.norm(d[nn, :2], axis=1)
        res[m] = dict(cn=len(nn), sic_3d=float(r[nn].mean()), sic_proj=float(proj.mean()),
                      sic_proj_scaled=float(proj.mean() * CC_EXP / cc), ratio=float(proj.mean() / cc),
                      height=float(s.positions[k, 2] - s.positions[nn, 2].mean()))
        print(name, m, {a: round(b, 3) for a, b in res[m].items()}, flush=True)
    print(name, "C-C %.4f" % cc, flush=True); out[name] = res
json.dump(out, open("relax_v2.json", "w"), indent=1)
