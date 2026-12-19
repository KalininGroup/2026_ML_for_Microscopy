"""Analysis of the simulations with the DFT potential and a dz² tip (scripts/p17_elec_dft.py).

Usage: python -u scripts/p18_elec_dft_analisis.py
(0) Sign: Pearson between FFel_z (DFT potential, dz² tip) and FFel_z (xTB charges, s tip, v3) 3 Å above the plane.
(a) NH2–OH and other pair separations at the site, with the detectability metric (normalised contrast per slice),
    nuisance spread = the two tip stiffnesses; with −0.1 e against 0 e.
(b) Measured stack of molecule 4: the site method (`p4_aplicacion_sitio.py`) with these simulations, A = 1.25 Å.
Criterion fixed before running.
"""
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ppafm import io as pio  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
OUT = ROOT / "sims/paquete3/elec_dft"
V3 = ROOT / cfg["variantes"]["salida"]
GROUPS = ["H", "NH2", "OH", "SH"]
AMP = 1.25
TAB = "p18"   # prefijo de las tablas; p20_fdbm.py lo cambia para el FDBM
Z0S = np.round(np.arange(3.0, 3.81, 0.2), 2)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def signo():
    """Prueba de signo (C2-0, versión corregida): el potencial DFT con punta s frente a las cargas de xTB con punta s
    (v3), a 3, 4 y 5 Å del plano. Antes comparaba dz² con s, que tienen otra forma aunque el signo sea correcto."""
    import shutil, subprocess
    rows = []
    for g in GROUPS:
        for f in cfg["registro"]["caras"]:
            d = OUT / "diag_s" / g / f; d.mkdir(parents=True, exist_ok=True)
            for n in ("hartree.xsf", "params.ini", "mol.xyz"):
                shutil.copy(OUT / g / f / n, d / n)
            with open(d / "elff.log", "w") as fh:
                subprocess.run(["ppafm-generate-elff", "-i", "hartree.xsf", "--tip", "s"], cwd=d, stdout=fh, stderr=subprocess.STDOUT, check=True)
            a, la, _, _ = pio.loadXSFData(str(d / "FFel_z.xsf"))
            b, _, _, _ = pio.loadXSFData(str(V3 / g / f"{f}_desajuste" / "FFel_z.xsf"))
            for zA in (3.0, 4.0, 5.0):
                k = int(round((zA - la[0][2]) / (la[3][2] / a.shape[2])))
                x, y = a[:, :, k].ravel(), b[:, :, k].ravel()
                rows.append({"grupo": g, "cara": f, "z_A": zA, "pearson_dft_s_frente_xtb_s": float(np.corrcoef(x, y)[0, 1]),
                             "cociente_rms": float(np.sqrt((x ** 2).mean() / (y ** 2).mean()))})
    t = pd.DataFrame(rows); print(t.round(3).to_string(index=False), flush=True)
    t.to_csv(ROOT / f"results/tables/{TAB}_signo_ffel.csv", index=False, float_format="%.4g")
    return t


def separacion():
    p3 = load_module("p3", ROOT / "scripts/p3_recuperacion_sintetica.py")
    p3.SITE = {f: p3.site_px(f) for f in p3.FACES}

    def crop(g, f, k, q, z0):
        d = np.load(OUT / g / f / f"df_k{k}_q{q}_A{AMP:.2f}.npz")
        cx, cy = p3.SITE[f]
        st = d["df"][:, cy - p3.RAD:cy + p3.RAD + 1, cx - p3.RAD:cx + p3.RAD + 1]
        x = p3.at_heights(st, d["z"], z0)
        x = x - x.mean(axis=(1, 2), keepdims=True)
        return x / np.maximum(x.std(axis=(1, 2), keepdims=True), 1e-12)

    rows = []
    for q in (0.0, -0.1):
        for f in p3.FACES:
            for z0 in Z0S:
                X = {(g, k): crop(g, f, k, q, z0) for g in GROUPS for k in (0.25, 0.5)}
                within = {g: np.linalg.norm(X[(g, 0.25)] - X[(g, 0.5)]) for g in GROUPS}
                for A, B in itertools.combinations(GROUPS, 2):
                    dab = np.median([np.linalg.norm(X[(A, k)] - X[(B, k)]) for k in (0.25, 0.5)])
                    rows.append({"carga_e": q, "cara": f, "z0_A": z0, "A": A, "B": B, "D_AB": dab, "d": dab / max(within[A], within[B])})
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / f"results/tables/{TAB}_separacion_detalle.csv", index=False, float_format="%.4g")
    s = t.groupby(["A", "B", "carga_e"]).d.agg(["median", "min", "max"]).unstack("carga_e").round(2)
    print(s.to_string(), flush=True)
    s.to_csv(ROOT / f"results/tables/{TAB}_separacion.csv")
    return t


def sitio_real():
    p4 = load_module("p4", ROOT / "scripts/p4_aplicacion_sitio.py")
    site_v3 = {f: p4.site_px(f) for f in p4.FACES}               # con las geometrías v3 (mismo marco)
    p4.site_px = lambda face: site_v3[face]
    p4.OUT, p4.GROUPS = OUT, GROUPS
    rows = []
    for q in (0.0, -0.1):
        p4.TIP = (0.5, q)
        for f in p4.FACES:
            _, _, reg = p4.pose((f, AMP, slice(None)))
            ls = p4.local_scores(f, AMP, reg, p4.EXP.z_A)
            pv = pd.DataFrame(ls["por_corte"])
            best = pv.mean().idxmax()
            for g in GROUPS:
                d = pv[best] - pv[g]
                rows.append({"carga_e": q, "cara": f, "zncc_global": reg.score, "grupo": g, "zncc_sitio": float(pv[g].mean()),
                             "mejor": best, "mejor_menos_grupo": float(d.mean()), "sd": float(d.std(ddof=1)), "cortes_a_favor_mejor": int((d > 0).sum())})
            print(f"q {q} cara {f}: ZNCC global {reg.score:.4f}; sitio", pv.mean().round(4).to_dict(), flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / f"results/tables/{TAB}_sitio_M4.csv", index=False, float_format="%.4g")
    return t


if __name__ == "__main__":
    s = signo()
    if (s.pearson_dft_s_frente_xtb_s <= 0).any():
        sys.exit("signo: correlación no positiva con punta s; se para (criterio C2-0 corregido)")
    separacion()
    sitio_real()
    print("FIN")
