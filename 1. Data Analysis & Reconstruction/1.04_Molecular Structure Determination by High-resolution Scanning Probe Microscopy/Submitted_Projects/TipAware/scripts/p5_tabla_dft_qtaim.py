"""Summary table of DFT and QTAIM for the variants computed with scripts/p5_orca_qtaim.py.

Usage: python scripts/p5_tabla_dft_qtaim.py
Per variant: energies; height of the substituent above the mean plane of the skeleton heavy atoms; and, from the
QTAIM analysis (Multiwfn, `CPprop.txt`), the bond critical point closest to the midpoint of the ring–R bond, with ρ,
∇²ρ and ellipticity; count of critical points by type and of bond critical points that match no covalent bond
(non-covalent contacts, e.g. hydrogen bonds or H···H contacts).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
VAL = yaml.safe_load(open(ROOT / "configs/validacion.yaml"))
V = cfg["variantes"]
REF = sim.substitute(V["smiles_con_R"], V["sitio"], "[H]")
COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}


def cps(path):
    out = []
    for b in re.split(r"-{5,}\s+CP\s+\d+,\s+Type ", path.read_text(errors="ignore"))[1:]:
        g = lambda k: float(re.search(re.escape(k) + r":\s*(\S+)", b).group(1))  # noqa: E731
        pos = np.array(re.search(r"Position \(Angstrom\):\s+(\S+)\s+(\S+)\s+(\S+)", b).groups(), float)
        out.append({"tipo": b[:6], "pos": pos, "rho": g("Density of all electrons"),
                    "lap": g("Laplacian of electron density"), "elip": g("Ellipticity of electron density")})
    return out


rows = []
for g in cfg["orca"]["grupos_N6"]:
    wd = ROOT / "sims/paquete3/orca" / g
    r = {"grupo": g}
    for name in ("opt", "sp"):
        f = wd / f"{name}.out"
        t = f.read_text(errors="ignore") if f.exists() else ""
        e = re.findall(r"FINAL SINGLE POINT ENERGY\s+(\S+)", t)
        r[f"{name}_termino"] = "ORCA TERMINATED NORMALLY" in t
        r[f"E_{name}_Eh"] = float(e[-1]) if e else np.nan
    r["ciclos_opt"] = len(re.findall("GEOMETRY OPTIMIZATION CYCLE", (wd / "opt.out").read_text(errors="ignore"))) if (wd / "opt.out").exists() else 0
    if (wd / "opt.xyz").exists():
        s, x = sim.read_xyz(wd / "opt.xyz")
        smi = sim.substitute(V["smiles_con_R"], V["sitio"], VAL["smiles_R"][g])
        match = np.array(Chem.MolFromSmiles(smi).GetSubstructMatch(Chem.MolFromSmiles(REF)))
        if len(match) == 0:                                   # variante con estereocentro explícito: mismo esqueleto
            match = np.arange(Chem.MolFromSmiles(REF).GetNumAtoms())
        heavy = np.array([a != "H" for a in s])
        core = x[match]; c = core.mean(0)
        _, sv, vt = np.linalg.svd(core - c)
        h = (x - c) @ vt[2]
        new = np.setdiff1d(np.where(heavy)[0], match)
        r["planaridad_esqueleto_rms_A"] = float(np.sqrt((h[match] ** 2).mean()))
        r["altura_max_sustituyente_A"] = float(np.abs(h[new]).max()) if len(new) else np.nan
        _, x0 = sim.read_xyz(wd / "inicio.xyz")
        r["rmsd_frente_a_xtb_A"] = float(np.sqrt(((x - x0) ** 2).sum(1).mean()))
        if (wd / "CPprop.txt").exists():
            cp = cps(wd / "CPprop.txt")
            for k, lab in (("(3,-3)", "n_nucleares"), ("(3,-1)", "n_enlace"), ("(3,+1)", "n_anillo"), ("(3,+3)", "n_caja")):
                r[lab] = sum(c_["tipo"] == k for c_ in cp)
            r["poincare_hopf"] = r["n_nucleares"] - r["n_enlace"] + r["n_anillo"] - r["n_caja"]
            d = np.linalg.norm(x[:, None] - x[None], axis=2)
            bonded = [(i, j) for i in range(len(s)) for j in range(i + 1, len(s)) if d[i, j] < 1.25 * (COV[s[i]] + COV[s[j]])]
            r["n_enlaces_covalentes"] = len(bonded)
            bcp = [c_ for c_ in cp if c_["tipo"] == "(3,-1)"]
            mids = np.array([(x[i] + x[j]) / 2 for i, j in bonded])
            extra = [c_ for c_ in bcp if np.linalg.norm(mids - c_["pos"], axis=1).min() > 0.45]
            r["n_enlace_no_covalentes"] = len(extra)
            pairs = []
            for c_ in extra:
                i, j = np.argsort(np.linalg.norm(x - c_["pos"], axis=1))[:2]
                pairs.append(f"{s[i]}{i + 1}···{s[j]}{j + 1} (d={d[i, j]:.2f} Å, ρ={c_['rho']:.4f})")
            r["contactos_no_covalentes"] = "; ".join(pairs)
            if len(new):
                dn = np.linalg.norm(x[new][:, None] - x[match][None], axis=2)
                a, b = np.unravel_index(np.argmin(dn), dn.shape)
                i, j = new[a], match[b]
            else:                                              # R = H: el hidrógeno unido al carbono del sitio
                du = Chem.MolFromSmiles(V["smiles_con_R"]); anchor = [q for q in du.GetAtoms() if q.GetAtomicNum() == 0][V["sitio"]].GetNeighbors()[0].GetIdx()
                dref = Chem.MolFromSmiles(REF)
                j = None
            if len(new):
                m = (x[i] + x[j]) / 2
                k = int(np.argmin([np.linalg.norm(c_["pos"] - m) for c_ in bcp]))
                r.update({"enlace_anillo_R": f"{s[j]}{j + 1}–{s[i]}{i + 1}", "d_anillo_R_A": float(d[i, j]), "rho_bcp": bcp[k]["rho"],
                          "laplaciano_bcp": bcp[k]["lap"], "elipticidad_bcp": bcp[k]["elip"],
                          "dist_bcp_a_punto_medio_A": float(np.linalg.norm(bcp[k]["pos"] - m))})
    rows.append(r)
t = pd.DataFrame(rows)
if t.E_sp_Eh.notna().any():
    t["nota"] = "las energías de variantes con distinta fórmula no son comparables entre sí"
t.to_csv(ROOT / "results/tables/p5_dft_qtaim.csv", index=False, float_format="%.6g")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(t.drop(columns=[c for c in ("nota",) if c in t]).T.to_string())
