"""Detectability bound at the site of molecule 4, and DFT check of the electrostatics ppafm uses.

Usage: python -u scripts/p14_detectabilidad.py [--solo-dft]
Criterion fixed before computing.

Part 1 (existing simulations): for each pair of groups R, in the site crop, at the instrument's amplitude
(1.25 Å peak to peak in ppafm), slices at the spacings of the molecule-4 stack and height z0 in 3.0–3.8 Å:
  D_AB  = median over nuisance settings ν of ‖x_A,ν − x_B,ν‖ (Δf in Hz, each slice's mean removed);
  D_A   = median over pairs ν ≠ ν' of ‖x_A,ν − x_A,ν'‖ (how much the SAME group moves with tip or conformer);
  noise = σ·√N_eff, σ = 0.25 Hz, N_eff = pixels × slices / (2·1.5) (noise correlated along the scan line);
  d_ruido = D_AB / noise, d_molesto = D_AB / max(D_A, D_B).
Nuisance settings ν: v3 conformer with tips (0.5; 0), (0.5; −0.1 e), (0.25; 0); conformers indep-43, c44, c45, c46
with the method's tip (those that exist).

Part 2 (DFT layer): ESP 3 Å from the local plane of the site with the xTB charges (those ppafm uses with a charged
tip) against the ωB97X-D4/def2-TZVP ESP (cubes from `scripts/p14_esp_sitio.sh`), for H, NH2, OH and SH.
"""
import functools
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage as ndi
from scipy.stats import spearmanr

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402
from afmstruct.cube import read_cube  # noqa: E402

spec = importlib.util.spec_from_file_location("p3", ROOT / "scripts/p3_recuperacion_sintetica.py")
p3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p3)

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
V = cfg["variantes"]
AMP = 1.25
SIGMA, CORR = cfg["recuperacion"]["ruido_Hz"], cfg["recuperacion"]["ruido_correlacion_px"]
Z0S = np.round(np.arange(3.0, 3.81, 0.2), 2)
BOHR = 0.529177210903


def nuisances():
    out = [("v3_k0.5_q0", (0.5, 0.0)), ("v3_k0.5_q-0.1", (0.5, -0.1)), ("v3_k0.25_q0", (0.25, 0.0))]
    for name, folder in [("indep43", V["independiente"]["salida"])] + [(f"c{s}", f"{V['salida']}_c{s}") for s in (44, 45, 46)]:
        if all((ROOT / folder / g / f / f"df_A{AMP:.2f}.npz").exists() for g in p3.GROUPS for f in p3.FACES):
            out.append((name, (0.5, 0.0, folder)))
    return out


@functools.lru_cache(maxsize=None)
def _load(g, face, combo):
    return p3.load(g, face, AMP, combo)


def crop(g, face, combo, z0):
    st, z = _load(g, face, combo)
    c = st[:, p3.PAD:-p3.PAD, p3.PAD:-p3.PAD]
    x = p3.at_heights(c, z, z0)
    return x - x.mean(axis=(1, 2), keepdims=True)


def part1():
    p3.SITE = {f: p3.site_px(f) for f in p3.FACES}
    NU = nuisances()
    print("ajustes molestos:", [n for n, _ in NU], flush=True)
    rows = []
    for face in p3.FACES:
        for z0 in Z0S:
            X = {(g, n): crop(g, face, c, z0) for g in p3.GROUPS for n, c in NU}
            neff = X[(p3.GROUPS[0], NU[0][0])].size / (2 * CORR)
            noise = SIGMA * np.sqrt(neff)
            within = {g: float(np.median([np.linalg.norm(X[(g, a)] - X[(g, b)]) for (a, _), (b, _) in itertools.combinations(NU, 2)]))
                      for g in p3.GROUPS}
            for A, B in itertools.combinations(p3.GROUPS, 2):
                dab = float(np.median([np.linalg.norm(X[(A, n)] - X[(B, n)]) for n, _ in NU]))
                rows.append({"cara": face, "z0_A": z0, "A": A, "B": B, "D_AB_Hz": dab, "D_A_Hz": within[A], "D_B_Hz": within[B],
                             "ruido_Hz": noise, "d_ruido": dab / noise, "d_molesto": dab / max(within[A], within[B])})
        print("cara", face, "hecha", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results/tables/p14_detectabilidad_detalle.csv", index=False, float_format="%.4g")
    t["d_min"] = t[["d_ruido", "d_molesto"]].min(1)
    s = t.groupby(["A", "B"]).agg(d_ruido=("d_ruido", "median"), d_molesto=("d_molesto", "median"), d_min_mediana=("d_min", "median"),
                                  d_min_min=("d_min", "min"), d_min_max=("d_min", "max")).reset_index()
    s["veredicto"] = np.where(s.d_min_mediana >= 2, "distinguible", np.where(s.d_min_mediana >= 1, "marginal", "indistinguible"))
    s.to_csv(ROOT / "results/tables/p14_detectabilidad.csv", index=False, float_format="%.3g")
    pd.set_option("display.width", 200)
    print(s.round(2).sort_values("d_min_mediana").to_string(index=False))
    print(s.veredicto.value_counts().to_string())
    return s


ELEM_SITIO = {"H": "H", "NH2": "N", "OH": "O", "SH": "S"}


def site_index(g):
    """Índice del átomo del sustituyente en el sitio R. Corrección del 16-12 (revisión de B1): antes se usaba el
    átomo 0, que en H, OH y SH es el O del COOH. Se localiza por posición en las geometrías v3 (mismo marco y mismo
    orden atómico que sims/paquete3/orca/<g>/opt.xyz): el átomo del elemento esperado más cercano al N de R = NH2."""
    sn, xn = sim.read_xyz(ROOT / V["salida"] / "NH2" / "geometria_abajo.xyz")
    assert sn[0] == "N"
    s, x = sim.read_xyz(ROOT / V["salida"] / g / "geometria_abajo.xyz")
    idx = [i for i, e in enumerate(s) if e == ELEM_SITIO[g]]
    d = np.linalg.norm(x[idx] - xn[0], axis=1)
    assert d.min() < 0.6, f"{g}: no se encuentra el átomo del sitio"
    return idx[int(np.argmin(d))]


def esp_points(g):
    s, x = sim.read_xyz(ROOT / "sims/paquete3/orca" / g / "opt.xyz")
    site = x[site_index(g)]
    heavy = np.array([e != "H" for e in s])
    near = heavy & (np.linalg.norm(x - site, axis=1) < 3.5)
    c = x[near].mean(0); n = np.linalg.svd(x[near] - c)[2][2]
    u = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u); v = np.cross(n, u)
    g1 = np.arange(-4.5, 4.51, 0.25)
    pts = []
    for side in (1, -1):
        for a in g1:
            for b in g1:
                if a * a + b * b <= 4.5 ** 2:
                    pts.append((side, site + side * 3.0 * n + a * u + b * v))
    return s, x, pts


def part2():
    rows, per = [], []
    for g in ("H", "NH2", "OH", "SH"):
        cub = ROOT / "sims/paquete3/esp_sitio" / f"esp_{g}.cub"
        if not cub.exists():
            print(g, "sin cubo de ESP todavía"); continue
        c = read_cube(cub)
        s, x, pts = esp_points(g)
        q = sim.xtb_charges(ROOT / V["salida"] / g / "xtb")
        ax = c.axes_A()
        for side in (1, -1):
            P = np.array([p for sd, p in pts if sd == side])
            inside = np.all([(P[:, i] >= ax[i][0]) & (P[:, i] <= ax[i][-1]) for i in range(3)], axis=0)
            P = P[inside]
            idx = [np.interp(P[:, i], ax[i], np.arange(len(ax[i]))) for i in range(3)]
            dft = ndi.map_coordinates(c.data, idx, order=1)
            r = np.linalg.norm(P[:, None] - x[None], axis=2) / BOHR
            xtb = (q[None] / r).sum(1)
            rho, _ = spearmanr(xtb, dft)
            slope = float(np.polyfit(dft, xtb, 1)[0])
            ok = rho >= 0.9 and 0.7 <= slope <= 1.3
            rows.append({"grupo": g, "cara_del_plano": "+n" if side == 1 else "-n", "n_puntos": len(P), "spearman": rho, "pendiente_xtb_sobre_dft": slope,
                         "esp_dft_rango_mEh": f"{1e3 * dft.min():.1f} a {1e3 * dft.max():.1f}", "esp_xtb_rango_mEh": f"{1e3 * xtb.min():.1f} a {1e3 * xtb.max():.1f}",
                         "rms_dif_mEh": float(1e3 * np.sqrt(((xtb - dft) ** 2).mean())), "fiable": ok})
            per.append(pd.DataFrame({"grupo": g, "lado": side, "esp_dft": dft, "esp_xtb": xtb}))
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv(ROOT / "results/tables/p14_esp_xtb_frente_dft.csv", index=False, float_format="%.4g")
        pd.concat(per).to_csv(ROOT / "results/tables/p14_esp_puntos.csv", index=False, float_format="%.5g")
        print(t.round(3).to_string(index=False))
    return t


# ---- v2 (corrección del 16-12 tras la revisión): por pliegue del núcleo y sin imágenes repetidas ----
SETS = [("v3", "", None), ("indep43", "_indep", V["independiente"]["salida"])] + [(f"c{k}", f"_c{k}", f"{V['salida']}_c{k}") for k in (44, 45, 46)]
TIPS_V3 = [(0.5, 0.0), (0.5, -0.1), (0.25, 0.0)]
TIPS_C46 = [(0.5, -0.1), (0.25, 0.0)]
PLIEGUE_RMSD_A = 0.2          # RMSD del esqueleto frente a v3/H por debajo del cual el pliegue es el de v3
REPETIDA_HZ = 0.5             # dos imágenes con máx |dif| menor que esto cuentan como una


REPETIDA_NORMA_HZ = 1.0       # v3: dos imágenes son la misma si la NORMA de su diferencia es < 1 Hz (repetidas reales: 0,05–0,3)


def standardize_cuts(x):
    """Cada corte con media 0 y desviación 1: lo que ve la ZNCC del método (insensible a la escala del contraste)."""
    return x / np.maximum(x.std(axis=(1, 2), keepdims=True), 1e-12)


def images(face, z0, v3=False):
    """{grupo: [(pliegue, punta, imagen)]} sin repetidas. v3: repetidas por norma e imágenes estandarizadas por corte."""
    out = {}
    for g in p3.GROUPS:
        lst = []
        for name, suf, folder in SETS:
            t = pd.read_csv(ROOT / V["tabla_geometria"].replace(".csv", suf + ".csv"))
            fold = "A" if float(t[(t.grupo == g) & (t.cara == face)].rmsd_esqueleto_A.iloc[0]) < PLIEGUE_RMSD_A else "B"
            tips = TIPS_V3 if name == "v3" else ([(0.5, 0.0)] + (TIPS_C46 if name == "c46" else []))
            for tip in tips:
                combo = tip if folder is None else (tip[0], tip[1], folder)
                x = crop(g, face, combo, z0)
                same = (lambda a, b: np.linalg.norm(a - b) < REPETIDA_NORMA_HZ) if v3 else (lambda a, b: np.abs(a - b).max() < REPETIDA_HZ)
                if not any(f == fold and tt == tip and same(x, y) for f, tt, y, _ in lst):
                    lst.append((fold, tip, x, standardize_cuts(x) if v3 else x))
        out[g] = [(f, tt, z) for f, tt, _, z in lst]
    return out


def part1_v2(v3=False):
    """v3 (corrección tras la 2.ª revisión): métrica en imágenes estandarizadas por corte (la de la ZNCC) y repetidas
    por norma. d_ruido no se calcula en v3 (unidades adimensionales); en v2 ya era ≥ 1,6 y no decidía."""
    p3.SITE = {f: p3.site_px(f) for f in p3.FACES}
    tag = "v3" if v3 else "v2"
    rows = []
    for face in p3.FACES:
        for z0 in Z0S:
            I = images(face, z0, v3)
            neff = next(iter(I.values()))[0][2].size / (2 * CORR)
            noise = SIGMA * np.sqrt(neff)
            for fold in ("A", "B"):
                within = {}
                for g in p3.GROUPS:
                    xs = [x for f, _, x in I[g] if f == fold]
                    within[g] = float(np.median([np.linalg.norm(a - b) for a, b in itertools.combinations(xs, 2)])) if len(xs) > 1 else np.nan
                for A, B in itertools.combinations(p3.GROUPS, 2):
                    d = [np.linalg.norm(a - b) for fa, ta, a in I[A] if fa == fold for fb, tb, b in I[B] if fb == fold and tb == ta]
                    if not d:
                        continue
                    den = np.nanmax([within[A], within[B]])
                    rows.append({"cara": face, "z0_A": z0, "pliegue": fold, "A": A, "B": B, "D_AB_Hz": float(np.median(d)), "n_pares": len(d),
                                 "D_A_Hz": within[A], "D_B_Hz": within[B], "ruido_Hz": noise, "d_ruido": np.nan if v3 else float(np.median(d)) / noise,
                                 "d_molesto": float(np.median(d)) / den if np.isfinite(den) else np.nan})
        print("cara", face, "hecha", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / f"results/tables/p14_detectabilidad_{tag}_detalle.csv", index=False, float_format="%.4g")
    u = t.dropna(subset=["d_molesto"])
    s = u.groupby(["A", "B"]).agg(d_ruido=("d_ruido", "median"), d_molesto=("d_molesto", "median"), d_molesto_min=("d_molesto", "min"),
                                  d_molesto_max=("d_molesto", "max"), n_celdas=("d_molesto", "size")).reset_index()
    s["d_min"] = s.d_molesto if v3 else s[["d_ruido", "d_molesto"]].min(axis=1)
    s["veredicto"] = np.where(s.d_min >= 2, "distinguible", np.where(s.d_min >= 1, "marginal", "indistinguible"))
    s.to_csv(ROOT / f"results/tables/p14_detectabilidad_{tag}.csv", index=False, float_format="%.3g")
    pd.set_option("display.width", 200)
    print(s.round(2).sort_values("d_min").to_string(index=False))
    print(s.veredicto.value_counts().to_string())


if __name__ == "__main__":
    if "--indices" in sys.argv:                 # para scripts/p14_esp_sitio.sh
        for g in ELEM_SITIO:
            print(g, site_index(g))
        sys.exit()
    if "--v1" in sys.argv:                      # versión retirada, se conserva para reproducir sus tablas
        part1()
    elif "--v2" in sys.argv:
        part1_v2()
    elif "--solo-dft" not in sys.argv:
        part1_v2(v3=True)
    part2()
    print("FIN")
