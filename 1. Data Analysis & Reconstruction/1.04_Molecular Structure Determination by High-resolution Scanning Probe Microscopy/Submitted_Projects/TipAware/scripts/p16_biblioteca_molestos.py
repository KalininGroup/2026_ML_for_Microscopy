"""Template library over nuisance parameters, validated on conformers it has not seen.

Usage: python -u scripts/p16_biblioteca_molestos.py
Criterion fixed before running.

Same case generator and method as the synthetic test (`p3_recuperacion_sintetica.py`), with two libraries:
- base: v3 conformer with the method's tip (as in the synthetic test);
- enriched: v3 with the three tips (0.5; 0), (0.5; −0.1 e), (0.25; 0) + conformers indep-43 and c44 with the method's.
Each group's score is the maximum ZNCC over its templates (face, amplitude, height, tip, conformer).
Temperature fitted on cases of conformer c45; evaluation on cases of c46, which is used for nothing else.
"""
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("p3", ROOT / "scripts/p3_recuperacion_sintetica.py")
p3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p3)

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
V = cfg["variantes"]
C = lambda s: f"{V['salida']}_c{s}"  # noqa: E731
LIBS = {
    "base": [(0.5, 0.0)],
    "enriquecida": [(0.5, 0.0), (0.5, -0.1), (0.25, 0.0), (0.5, 0.0, V["independiente"]["salida"]), (0.5, 0.0, C(44))],
}
CONDS = {"calibracion_c45": (0.5, 0.0, C(45)), "evaluacion_c46": (0.5, 0.0, C(46)), "evaluacion_c46_punta_cargada": (0.5, -0.1, C(46))}
N = cfg["recuperacion"]["casos_por_grupo"]
SEED0 = 3003


def build(lib):
    T, meta = [], []
    for gi, g in enumerate(p3.GROUPS):
        for combo in LIBS[lib]:
            for f in p3.FACES:
                for a in p3.AMPS:
                    st, z = p3.load(g, f, a, combo)
                    c = st[:, p3.PAD:-p3.PAD, p3.PAD:-p3.PAD]
                    for z0 in p3.Z0_GRID:
                        T.append(p3.standardize(p3.at_heights(c, z, z0)).ravel()); meta.append(gi)
    return np.stack(T).astype(np.float32), np.array(meta)


def _init(site, tb, mb, te, me):
    global TB, MB, TE, ME
    p3.SITE = site
    TB, MB, TE, ME = tb, mb, te, me


def analyse(args):
    seed, gi, cond = args
    obs, f, a = p3.make_case(seed, p3.GROUPS[gi], CONDS[cond])
    m, n = p3.R["busqueda_desplazamiento_px"], 2 * p3.RAD + 1
    out = {"condicion": cond, "semilla": seed, "verdad": p3.GROUPS[gi], "cara": f, "amplitud_A": a}
    best = {"base": np.full(len(p3.GROUPS), -np.inf), "enriquecida": np.full(len(p3.GROUPS), -np.inf)}
    for dy in range(2 * m + 1):
        for dx in range(2 * m + 1):
            o = p3.standardize(obs[:, dy:dy + n, dx:dx + n]).ravel() / len(p3.REL)
            np.maximum.at(best["base"], MB, TB @ o)
            np.maximum.at(best["enriquecida"], ME, TE @ o)
    for lib, b in best.items():
        out.update({f"{lib}_s_{g}": float(v) for g, v in zip(p3.GROUPS, b)})
    return out


def main():
    missing = [c for c in [C(44), C(45), C(46)] if not (ROOT / c / "H" / "abajo" / "df_A1.25.npz").exists()]
    if missing or not (ROOT / C(46) / "H" / "abajo" / "df_k0.5_q-0.1_A1.25.npz").exists():
        sys.exit(f"faltan simulaciones: {missing or 'punta cargada de c46'}")
    site = {f: p3.site_px(f) for f in p3.FACES}
    p3.SITE = site
    tb, mb = build("base"); te, me = build("enriquecida")
    print("plantillas: base", tb.shape, "enriquecida", te.shape, flush=True)
    jobs = [(SEED0 * 100000 + ci * 10000 + gi * 100 + k, gi, cond) for ci, cond in enumerate(CONDS) for gi in range(len(p3.GROUPS)) for k in range(N)]
    with Pool(cfg["n_procesos"] // 2, initializer=_init, initargs=(site, tb, mb, te, me)) as p:
        rows = p.map(analyse, jobs, chunksize=4)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results/tables/p16_casos.csv", index=False, float_format="%.5g")
    rng = np.random.default_rng(cfg["semilla"])
    res, hits = [], {}
    for lib in LIBS:
        cols = [f"{lib}_s_{g}" for g in p3.GROUPS]
        cal = t[t.condicion == "calibracion_c45"]
        T = p3.fit_temperature(cal[cols].to_numpy(), cal.verdad.map(p3.GROUPS.index).to_numpy())
        for cond in [c for c in CONDS if c.startswith("evaluacion")]:
            ev = t[t.condicion == cond]
            y = ev.verdad.map(p3.GROUPS.index).to_numpy()
            mtr, pred = p3.metrics(ev[cols].to_numpy(), y, T, rng)
            res.append({"biblioteca": lib, "condicion": cond, **mtr})
            hits[(lib, cond)] = (pred == y, y)
    r = pd.DataFrame(res)
    r.to_csv(ROOT / "results/tables/p16_resumen.csv", index=False, float_format="%.4g")
    keep = ["biblioteca", "condicion", "top1", "top1_ic_inf", "top1_ic_sup", "top3", "atomo_unido", "atomo_unido_ic_inf", "atomo_unido_ic_sup",
            "grupos_gruesos", "H_vs_resto", "brier", "ece", "temperatura"]
    pd.set_option("display.width", 250)
    print(r[keep].round(3).to_string(index=False))
    # Diferencia pareada enriquecida − base, bootstrap por grupo (los casos de un grupo comparten geometría)
    B = 2000
    for cond in [c for c in CONDS if c.startswith("evaluacion")]:
        (he, y), (hb, _) = hits[("enriquecida", cond)], hits[("base", cond)]
        pg = np.array([he[y == g].mean() - hb[y == g].mean() for g in range(len(p3.GROUPS))])
        bs = pg[rng.integers(0, len(pg), (B, len(pg)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ece = r[(r.biblioteca == "enriquecida") & (r.condicion == cond)].ece.iloc[0]
        print(f"{cond}: top-1 enriquecida − base = {pg.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]; ECE enriquecida {ece:.3f}")
        if cond == "evaluacion_c46":
            ok = pg.mean() >= 0.10 and lo > 0 and ece <= 0.15
            print("  criterio B2 (≥ +0,10, IC inferior > 0, ECE ≤ 0,15):", "MEJORA" if ok else "NO CUMPLE")
    print("FIN")


if __name__ == "__main__":
    main()
