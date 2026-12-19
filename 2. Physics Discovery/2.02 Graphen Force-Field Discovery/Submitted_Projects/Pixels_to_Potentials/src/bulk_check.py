"""External validation of MACE's Si-C and C-C bond stiffness on bulk crystals with measured data.

3C-SiC (zincblende) and diamond: MACE lattice constant, bulk modulus B and elastic constants
C11, C12, C44 (C44 with internal relaxation), compared with experiment. For a crystal of
tetrahedral bonds, hydrostatic strain changes only bond lengths, so B gives the bond-stretch
constant directly: k = 12 r B / sqrt(3) (r = bond length). This turns the measured B into an
experimental Si-C (and C-C) bond stiffness that MACE must reproduce.

Experimental references: 3C-SiC a = 4.3596 A, C11 = 386, C12 = 136, C44 = 254 GPa (bulk
literature values quoted by Pestka et al. 2008, PubMed 18352387); diamond a = 3.567 A,
C11 = 1079, C12 = 124, C44 = 578 GPa (McSkimin & Andreatch 1972).

Usage: python bulk_check.py <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.optimize import BFGS

EV_A3_TO_GPA = 160.21766
EXP = {"SiC": dict(a=4.3596, C11=386.0, C12=136.0, C44=254.0),
       "diamond": dict(a=3.567, C11=1079.0, C12=124.0, C44=578.0)}


def elastic(atoms0, calc, eps=0.005):
    """C11, C12 from +-eps strain along x (stress response); C44 from shear with relaxed atoms."""
    def stress(strain, relax=False):
        at = atoms0.copy(); at.calc = calc
        cell = atoms0.cell.array @ (np.eye(3) + strain)
        at.set_cell(cell, scale_atoms=True)
        if relax:
            BFGS(at, logfile=None).run(fmax=1e-4, steps=200)
        return at.get_stress(voigt=True) * EV_A3_TO_GPA   # ASE: stress = dE/dstrain / V, positive = tensile
    e = np.zeros((3, 3)); e[0, 0] = eps
    sp, sm = stress(e), stress(-e)
    C11 = (sp[0] - sm[0]) / (2 * eps); C12 = (sp[1] - sm[1]) / (2 * eps)
    g = np.zeros((3, 3)); g[1, 2] = g[2, 1] = eps / 2
    sp, sm = stress(g, relax=True), stress(-g, relax=True)
    C44 = (sp[3] - sm[3]) / (2 * eps)
    return float(C11), float(C12), float(C44)


def main(out_dir):
    from mace.calculators import mace_mp
    out_dir = Path(out_dir)
    calc = mace_mp(model="medium", default_dtype="float64", device="cpu")
    res = {}
    for name, sym, a_guess in (("SiC", "SiC", 4.36), ("diamond", "C", 3.567)):
        proto = bulk(sym, "zincblende" if name == "SiC" else "diamond", a=a_guess, cubic=True)
        scan = np.linspace(0.97, 1.03, 13) * a_guess
        E = []
        for a in scan:
            at = proto.copy(); at.set_cell(np.eye(3) * a, scale_atoms=True); at.calc = calc
            E.append(at.get_potential_energy())
        V = scan ** 3
        c = np.polyfit(V, E, 3)
        Vfine = np.linspace(V.min(), V.max(), 2001)
        V0 = Vfine[np.argmin(np.polyval(c, Vfine))]
        a0 = V0 ** (1 / 3)
        B = V0 * np.polyval(np.polyder(c, 2), V0) * EV_A3_TO_GPA
        at0 = proto.copy(); at0.set_cell(np.eye(3) * a0, scale_atoms=True)
        C11, C12, C44 = elastic(at0, calc)
        r = np.sqrt(3) * a0 / 4
        ex = EXP[name]
        B_exp = (ex["C11"] + 2 * ex["C12"]) / 3
        r_exp = np.sqrt(3) * ex["a"] / 4
        k_mace = 12 * r * (B / EV_A3_TO_GPA) / np.sqrt(3)
        k_exp = 12 * r_exp * (B_exp / EV_A3_TO_GPA) / np.sqrt(3)
        res[name] = dict(a_MACE=float(a0), a_exp=ex["a"], bond_MACE_A=float(r), bond_exp_A=float(r_exp),
                         B_MACE_GPa=float(B), B_exp_GPa=float(B_exp),
                         C11_MACE=C11, C12_MACE=C12, C44_MACE=C44,
                         C11_exp=ex["C11"], C12_exp=ex["C12"], C44_exp=ex["C44"],
                         k_bond_MACE_eV_A2=float(k_mace), k_bond_exp_eV_A2=float(k_exp),
                         k_ratio_MACE_over_exp=float(k_mace / k_exp))
        print(name, json.dumps(res[name], indent=1), flush=True)
    res["note"] = ("k from B assumes bond stretching only under hydrostatic strain (exact for "
                   "tetrahedral crystals with nearest-neighbour bonds).")
    (out_dir / "results" / "bulk_check.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
