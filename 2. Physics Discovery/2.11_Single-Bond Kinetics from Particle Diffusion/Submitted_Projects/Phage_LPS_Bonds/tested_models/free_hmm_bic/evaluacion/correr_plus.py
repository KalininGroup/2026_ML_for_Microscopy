# -*- coding: utf-8 -*-
"""Ablación del HMM libre mejorado (hmm_libre_plus.py) en gemelos dt = 1 s y películas reales dt = 5 s.

Variantes (todas con K = N, transiciones vecinas, decodificación por marginales):
  V1  huecos sin cortar + salida + estado por posición
  V2  V1 + escala de D por traza
  V3  V2 + escalera semi-libre v_j = c/(j + delta)            (estrategia completa)
  V4  V1 + escalera semi-libre (sin escala por traza)

    python correr_plus.py --pelis gemelo_8PXAOX,gemelo_BWPU3Z,gemelo_9HV39E --var V1,V2,V3,V4 --procs 3
    python correr_plus.py --pelis 8PXAOX,BWPU3Z,9HV39E,SAUJ7P,FZKVZK,X6BIQ3 --var V1,V2,V3,V4

Reanudable: cada (película, variante) guarda <tmp>/<peli>_<var>.pkl y una fila en resultados/plus/.
"""
import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import hmm_libre_eval as H  # noqa: E402
import hmm_libre_plus as P  # noqa: E402
from correr_simulaciones import ESC  # noqa: E402
from simular_peliculas import simular_pelicula  # noqa: E402
from parquet_min import read_parquet  # noqa: E402

VAR = {"V1": dict(escala=False, ley=False), "V2": dict(escala=True, ley=False),
       "V3": dict(escala=True, ley=True), "V4": dict(escala=False, ley=True),
       "V3b2": dict(escala=True, ley=True, banda=2),
       "V3d": dict(escala=True, ley=True, aprender_delta=False),          # delta fijo 0,24
       "V3t": dict(escala=True, ley=True, tol=1e-8, n_iter=400),          # convergencia estricta
       "V3db2": dict(escala=True, ley=True, aprender_delta=False, banda=2),
       "V4d": dict(escala=False, ley=True, aprender_delta=False),
       "V5": dict(escala=True, par=True),                                 # emisión por par de estados
       "V5b2": dict(escala=True, par=True, banda=2)}
VERDAD_K = {"SAUJ7P": (0.01689, 0.02048, 0.66756), "FZKVZK": (0.00648, 0.00381, 0.60753),
            "X6BIQ3": (0.00822, 0.01058, 0.40126)}


def cargar(peli, datos):
    if peli.startswith("gemelo_") or peli in ESC:
        p = dict(ESC[peli]); df, v = simular_pelicula(movie_id=peli, dt=1.0, T=3600.0, **p)
        return df, 1.0, 3600, p["N"], dict(kon=v["kon"], koff_kdig=v["koff_kdig"], D_anchor=v["D_anchor"])
    st = "examples_kinetics" if peli in VERDAD_K else "examples_bonds"
    d = read_parquet(f"{datos}/{st}/{peli}.parquet")
    ver = dict(zip(("kon", "koff_kdig", "D_anchor"), VERDAD_K[peli])) if peli in VERDAD_K else {}
    return d, 5.0, 720, 6, ver


def tarea(a):
    peli, var, datos, tmp = a
    f = Path(tmp) / f"{peli}_{var}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))["fila"]
    d, dt, nf, N, ver = cargar(peli, datos)
    log = open(Path(tmp) / f"log_{peli}_{var}.txt", "w")
    m = P.HMMPlus(N, dt, log=lambda s: print(s, file=log, flush=True), **VAR[var]).ajustar(d, nf)
    Pm, esc = m.marginales()
    moda, med = P.decodificar(Pm)
    est = m.est_final
    kon_c, mu = H.cinetica_desde_libre(est["XI"], est["EX"], N, dt) if N <= 8 else (np.nan, np.nan)
    fila = dict(pelicula=peli, variante=var, N=N, dt=dt, ll=m.ll, iter=m.iters, seg=round(m.segundos, 1),
                delta=m.delta, D_anchor=m.D_anchor(), kon_c=kon_c, koff_kdig=mu,
                v=json.dumps(np.round(m.v, 4).tolist()), w=json.dumps(np.round(m.w, 3).tolist()),
                x=json.dumps(np.round(m.x, 4).tolist()))
    for k, val in ver.items():
        fila[f"{k}_verdad"] = val
    if "bonds" in m.d:
        y = m.d.bonds.to_numpy()
        for nom, pr in (("moda", moda), ("mediana", med)):
            e = pr - y
            fila[f"exacto_{nom}"] = float(np.mean(e == 0)); fila[f"pm1_{nom}"] = float(np.mean(np.abs(e) <= 1))
            fila[f"mae_{nom}"] = float(np.mean(np.abs(e)))
    pickle.dump(dict(fila=fila, moda=moda, mediana=med, escala=esc, track_id=m.d.track_id.to_numpy(),
                     frame=m.d.frame.to_numpy()), open(f, "wb"))
    return fila


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pelis", default="gemelo_8PXAOX,gemelo_BWPU3Z,gemelo_9HV39E")
    ap.add_argument("--var", default="V1,V2,V3,V4")
    ap.add_argument("--datos", default="/tmp/reto211_sub5")
    ap.add_argument("--tmp", default="/tmp/plus")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--salida", default=str(AQUI / "resultados" / "plus"))
    a = ap.parse_args()
    Path(a.tmp).mkdir(parents=True, exist_ok=True); out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    tareas = [(p, v, a.datos, a.tmp) for v in a.var.split(",") for p in a.pelis.split(",")]
    filas = []
    with ProcessPoolExecutor(a.procs) as ex:
        for fila in ex.map(tarea, tareas):
            filas.append(fila); print(fila["pelicula"], fila["variante"], {k: round(v, 3) for k, v in fila.items()
                                                                          if k.startswith("exacto")}, flush=True)
    # acumular con lo ya escrito
    nuevo = pd.DataFrame(filas)
    f = out / "ablacion.csv"
    if f.exists():
        viejo = pd.read_csv(f)
        nuevo = pd.concat([viejo, nuevo]).drop_duplicates(["pelicula", "variante"], keep="last")
    nuevo.to_csv(f, index=False)


if __name__ == "__main__":
    main()
