"""MACE-MP-0 reference set: rattled and strained configurations of the relaxed models (forces + energies)."""
import numpy as np, warnings, sys
warnings.filterwarnings("ignore")
from ase.io import read, write
from mace.calculators import mace_mp
calc = mace_mp(model="medium", default_dtype="float64", device="cpu")
rng = np.random.default_rng(0); out = []
for name in ["pristine", "Si_sub3", "Si_DV4", "Si_edge2"]:
    base = read(f"models/{name}.extxyz"); base.calc = calc; E0 = base.get_potential_energy()
    confs = []
    for sig in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]:
        a = base.copy(); a.positions += rng.normal(0, sig, a.positions.shape); a.info["kind"] = f"rattle{sig}"; confs.append(a)
    if name == "pristine":
        for e in [-0.03, -0.015, 0.015, 0.03]:
            for eps, tag in [((e, e), "biax"), ((e, 0), "uniax_x"), ((0, e), "uniax_y")]:
                a = base.copy(); M = np.diag([1 + eps[0], 1 + eps[1], 1]); a.set_cell(a.cell @ M, scale_atoms=True); a.info["kind"] = f"{tag}{e}"; confs.append(a)
    for a in confs:
        a.calc = calc; a.info["model"] = name; a.info["dE"] = a.get_potential_energy() - E0
        a.arrays["F_mace"] = a.get_forces(); a.calc = None; out.append(a)
    print(name, len(confs), flush=True)
write("mace_set.extxyz", out)
