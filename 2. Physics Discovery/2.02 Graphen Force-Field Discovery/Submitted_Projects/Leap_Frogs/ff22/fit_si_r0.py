"""Data-informed Si-C term: r0_SiC from the image-space projected Si-C length (other Si terms from the MACE-VFF fit).
Then transferability checks against MACE on structures not used in any fit (DV4, edge) and flat-vs-buckled energetics."""
import json, numpy as np
from ase.io import read
from imgmodel import family, Patch
from vff import relax, Topology, forces
from forward import geometry
pm = json.load(open("params_mace.json"))["mace_vff"]
r0s = np.arange(1.50, 2.21, 0.05); fam = family(r0s)
ds = np.array([Patch(a).dproj for a in fam])
D = {"d": 1.622, "lo": 1.567, "hi": 1.685}  # image-space fit, strict+loose sets, r_fit 3.0-4.5 Å, bootstrap 68 %
r0 = {k: float(np.interp(v, ds, r0s)) for k, v in D.items()}
print("projected Si-C (image fit) %.3f (%.3f-%.3f) -> r0_SiC %.3f (%.3f-%.3f) Å" % (D["d"], D["lo"], D["hi"], r0["d"], r0["lo"], r0["hi"]))
out = {}
for tag in ["lo", "d", "hi"]:
    p = dict(pm, r0_SiC=r0[tag]); res = {}
    for name in ["Si_sub3", "Si_DV4", "Si_edge2"]:
        s = read(f"models/{name}.extxyz"); T = Topology(s); a = relax(s, p, T); g = geometry(a)[1]
        res[name] = {k: round(float(v), 3) for k, v in g.items()}
    # buckled vs flat energy (Si_sub3)
    s = read("models/Si_sub3.extxyz"); T = Topology(s); flat = s.copy(); flat.positions[:, 2] = np.median(s.positions[:, 2])
    Eb = relax(s, p, T).info["E_vff"]; Ef = relax(flat, p, T).info["E_vff"]; res["E_flat_minus_buckled_eV"] = round(Ef - Eb, 3)
    out[tag] = dict(r0_SiC=r0[tag], **res)
# MACE references
from mace.calculators import mace_mp
import warnings; warnings.filterwarnings("ignore")
calc = mace_mp(model="medium", default_dtype="float64", device="cpu")
mace = {n: {k: round(float(v), 3) for k, v in geometry(read(f"models/{n}.extxyz"))[1].items()} for n in ["Si_sub3", "Si_DV4", "Si_edge2"]}
from ase.optimize import FIRE
from ase.constraints import FixedPlane
s = read("models/Si_sub3.extxyz"); s.calc = calc; Eb = s.get_potential_energy()
f = s.copy(); f.positions[:, 2] = np.median(s.positions[:, 2]); f.calc = calc
f.set_constraint([FixedPlane(i, [0, 0, 1]) for i in range(len(f))]); FIRE(f, logfile=None).run(fmax=0.01, steps=2000)
mace["E_flat_minus_buckled_eV"] = round(f.get_potential_energy() - Eb, 3); mace["Si_sub3_flat"] = {k: round(float(v), 3) for k, v in geometry(f)[1].items()}
out["mace"] = mace
json.dump(out, open("fit_si_r0.json", "w"), indent=1)
for k, v in out.items(): print(k, json.dumps(v))
