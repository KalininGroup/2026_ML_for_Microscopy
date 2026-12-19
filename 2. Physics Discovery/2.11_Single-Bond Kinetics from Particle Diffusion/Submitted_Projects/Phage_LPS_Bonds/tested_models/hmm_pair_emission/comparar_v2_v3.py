# -*- coding: utf-8 -*-
"""Compara v3 con v2 en los 3 ejemplos con bonds verdaderos (solo lee; la verdad solo puntua).

  python3 -I v3_hmm/comparar_v2_v3.py [--v2 salidas/v2] [--v3 salidas/v3] [--boot 500]

Imprime: bonds exacto y MAE por pelicula y global con IC95 bootstrap por trazas, diferencia PAREADA v3 - v2,
acierto por k, y la tabla de parametros y log-verosimilitud de los 6 ejemplos (v2 frente a v3).
Regla de aceptacion (notas/contexto_etapa1.md, sec. 8): mejora fuera del IC, sin empeorar en dt = 5 s ni en la
prueba sintetica, y sube la verosimilitud (la LL de v3 no es comparable con la de v2: otro modelo de emision;
lo que cuenta es bonds y kon_c / off frente al oraculo).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "data" / "Phage_tracking_kinetics_hackaton" / "public")))
CLAVES = ("kon_c", "koff_kdig", "D_anchor", "off", "sigma_D")


def leer(dir_, mid):
    v = pd.read_parquet(DATOS / "examples_bonds" / "tracks" / f"{mid}.parquet").sort_values(
        ["track_id", "frame"], kind="stable").reset_index(drop=True)
    b = pd.read_parquet(dir_ / "examples_bonds" / "bonds" / f"{mid}.parquet")
    assert (b.frame.values == v.frame.values).all()
    return v.track_id.values, v.bonds.values, b.mediana.values.astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", type=Path, default=BASE / "salidas" / "v2")
    ap.add_argument("--v3", type=Path, default=BASE / "salidas" / "v3")
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    mids = pd.read_csv(DATOS / "examples_bonds" / "movies.csv").movie_id.tolist()
    parts = []
    for mid in mids:
        tid, k, p2 = leer(a.v2, mid)
        _, _, p3 = leer(a.v3, mid)
        parts.append(pd.DataFrame(dict(mid=mid, tid=tid, k=k, v2=p2, v3=p3)))
        print(f"{mid}: exacto v2 {np.mean(p2 == k):.4f} -> v3 {np.mean(p3 == k):.4f}   "
              f"MAE v2 {np.abs(p2 - k).mean():.4f} -> v3 {np.abs(p3 - k).mean():.4f}")
    D = pd.concat(parts, ignore_index=True)
    D["tr"] = D.mid + "/" + D.tid.astype(str)
    ex2, ex3 = (D.v2 == D.k).astype(float), (D.v3 == D.k).astype(float)
    ma2, ma3 = np.abs(D.v2 - D.k).astype(float), np.abs(D.v3 - D.k).astype(float)
    g = pd.DataFrame(dict(tr=D.tr, e2=ex2, e3=ex3, m2=ma2, m3=ma3)).groupby("tr").agg(["sum", "count"])
    n = g[("e2", "count")].to_numpy(float)
    S = {c: g[(c, "sum")].to_numpy(float) for c in ("e2", "e3", "m2", "m3")}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(n), (a.boot, len(n)))
    tot = n[idx].sum(1)
    B = {c: S[c][idx].sum(1) / tot for c in S}
    pt = {c: S[c].sum() / n.sum() for c in S}
    ci = lambda x: f"[{np.percentile(x, 2.5):.4f}, {np.percentile(x, 97.5):.4f}]"          # noqa: E731
    print("\nGLOBAL (IC95 bootstrap por trazas)")
    print(f"  exacto  v2 {pt['e2']:.4f} {ci(B['e2'])}   v3 {pt['e3']:.4f} {ci(B['e3'])}")
    print(f"  MAE     v2 {pt['m2']:.4f} {ci(B['m2'])}   v3 {pt['m3']:.4f} {ci(B['m3'])}")
    d = B["e3"] - B["e2"]
    print(f"  diferencia pareada exacto v3 - v2: {pt['e3'] - pt['e2']:+.4f}  IC95 {ci(d)}  "
          f"{'FUERA del IC (mejora real)' if np.percentile(d, 2.5) > 0 else 'dentro del IC (no concluyente)'}")
    d = B["m2"] - B["m3"]
    print(f"  diferencia pareada MAE   v2 - v3: {pt['m2'] - pt['m3']:+.4f}  IC95 {ci(d)}")
    print("\nacierto por k:")
    print(pd.DataFrame({"v2": (D.v2 == D.k).groupby(D.k).mean(), "v3": (D.v3 == D.k).groupby(D.k).mean(),
                        "sesgo_v2": (D.v2 - D.k).groupby(D.k).mean(), "sesgo_v3": (D.v3 - D.k).groupby(D.k).mean(),
                        "filas": D.groupby("k").size()}).round(3).to_string())
    print("\nparametros de los 6 ejemplos (v2 -> v3):")
    filas = []
    for conj in ("examples_bonds", "examples_kinetics"):
        for mid in pd.read_csv(DATOS / conj / "movies.csv").movie_id:
            f2, f3 = (x / conj / "params" / f"{mid}.json" for x in (a.v2, a.v3))
            if not (f2.exists() and f3.exists()):
                continue
            p2, p3 = json.loads(f2.read_text()), json.loads(f3.read_text())
            filas.append(dict(pelicula=mid, **{c: f"{p2[c]:.4g} -> {p3[c]:.4g}" for c in CLAVES},
                              vueltas=f"{p2['vueltas']} -> {p3['vueltas']}",
                              seg=f"{p2['segundos']:.0f} -> {p3['segundos']:.0f}", conv=p3["convergio"]))
    print(pd.DataFrame(filas).to_string(index=False))


if __name__ == "__main__":
    main()
