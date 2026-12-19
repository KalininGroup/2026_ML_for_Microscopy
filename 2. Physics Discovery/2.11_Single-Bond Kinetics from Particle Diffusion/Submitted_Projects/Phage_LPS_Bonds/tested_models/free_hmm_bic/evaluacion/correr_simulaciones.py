# -*- coding: utf-8 -*-
"""HMM libre + BIC sobre películas simuladas con verdad conocida (dt = 1 s y su versión a dt = 5 s).

Escenarios (parámetros medidos en los ejemplos reales, ver INFORME):
  gemelo_8PXAOX / gemelo_BWPU3Z / gemelo_9HV39E : réplicas de las 3 películas con bonds reales
  ideal          : se cumplen TODOS los supuestos del HMM libre (sin variación por partícula,
                   D(k) = D_a/k, sin huecos, c constante)
  ideal_hetD     : ideal + escala de D por partícula (sigma 0,17)  -> efecto aislado en BIC
  N18            : como C01/C03 (N = 18)
  pocos_datos    : como C14 (P22, trazas cortas, ~50 mil pasos)

    python correr_simulaciones.py [--esc gemelo_8PXAOX,ideal] [--trans bd,full] [--dt5] [--procs 4]

Reanudable: cada (escenario, transición, dt) escribe sus CSV en resultados/sim/por_tarea/.
"""
import argparse
import json
import os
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
from simular_peliculas import simular_pelicula  # noqa: E402

REAL = dict(sig_tasas=0.2, sig_D=0.17, sig_loc=0.03, sig_wob=0.0, tau_wob=1.0)
ESC = {
    "gemelo_8PXAOX": dict(N=6, kon=0.01575, koff_kdig=0.01308, D_anchor=0.578, delta=0.273, n_trazas=529,
                          c_fin=0.85, p_hueco=0.03, seed=11, **REAL),
    "gemelo_BWPU3Z": dict(N=6, kon=0.00713, koff_kdig=0.00265, D_anchor=0.490, delta=0.243, n_trazas=220,
                          c_fin=1.0, p_hueco=0.009, seed=12, **REAL),
    "gemelo_9HV39E": dict(N=6, kon=0.00957, koff_kdig=0.01019, D_anchor=0.675, delta=0.189, n_trazas=663,
                          c_fin=0.9, p_hueco=0.03, seed=13, **REAL),
    "ideal": dict(N=6, kon=0.01575, koff_kdig=0.01308, D_anchor=0.578, delta=0.0, n_trazas=529, c_fin=1.0,
                  p_hueco=0.0, seed=14, sig_tasas=0.0, sig_D=0.0, sig_loc=0.03, sig_wob=0.0),
    "ideal_hetD": dict(N=6, kon=0.01575, koff_kdig=0.01308, D_anchor=0.578, delta=0.0, n_trazas=529, c_fin=1.0,
                       p_hueco=0.0, seed=14, sig_tasas=0.0, sig_D=0.17, sig_loc=0.03, sig_wob=0.0),
    "N18": dict(N=18, kon=0.0045, koff_kdig=0.012, D_anchor=0.60, delta=0.24, n_trazas=500, c_fin=0.85,
                p_hueco=0.03, seed=15, **REAL),
    "pocos_datos": dict(N=6, kon=0.010, koff_kdig=0.020, D_anchor=0.70, delta=0.24, n_trazas=330, c_fin=1.0,
                        p_hueco=0.03, seed=16, **REAL),
}


def submuestrear(df, cada=5):
    """Como salidas/sub5 del repositorio: un fotograma de cada `cada`, renumerado."""
    s = df[df.frame % cada == 0].copy()
    s["frame"] = s.frame // cada
    return s


def tarea(args):
    esc, tr, dt5, n_init, salida = args
    tag = f"{esc}_{tr}_{'dt5' if dt5 else 'dt1'}"
    parc = [salida / "por_tarea" / f"{x}_{tag}.csv" for x in ("bic", "eval", "cin", "verdad")]
    if parc[0].exists():
        return tag
    p = dict(ESC[esc])
    df, verdad = simular_pelicula(movie_id=esc, dt=1.0, T=3600.0, **p)
    dt, nf = 1.0, 3600
    if dt5:
        df = submuestrear(df); dt, nf = 5.0, 720
    verdad.update(dt_ajuste=dt, posiciones_ajuste=len(df), trazas_ajuste=int(df.track_id.nunique()))
    Ks = range(1, 9)
    log = open(salida / f"log_{tag}.txt", "a")
    b, e, c = H.procesar(df, dt, p["N"], Ks=Ks, transs=(tr,), n_init=n_init, delta=0.24, n_frames=nf,
                         movie_id=esc, log=lambda s: print(s, file=log, flush=True),
                         cache=str(salida / "cache" / tag), batch=256)
    parc[0].parent.mkdir(exist_ok=True)
    for t, q in zip((b, e, c), parc):
        if len(t):
            t.insert(1, "dt_ajuste", dt)
        t.to_csv(q, index=False)
    pd.DataFrame([verdad]).to_csv(parc[3], index=False)
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esc", default=",".join(ESC))
    ap.add_argument("--trans", default="bd")
    ap.add_argument("--dt5", action="store_true", help="ajustar la versión submuestreada a dt = 5 s")
    ap.add_argument("--n-init", type=int, default=3)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--salida", default=str(AQUI / "resultados" / "sim"))
    a = ap.parse_args()
    salida = Path(a.salida); salida.mkdir(parents=True, exist_ok=True)
    tareas = [(e, t, a.dt5, a.n_init, salida) for e in a.esc.split(",") for t in a.trans.split(",")]
    with ProcessPoolExecutor(a.procs) as ex:
        for tag in ex.map(tarea, tareas):
            print(tag, "listo", flush=True)


if __name__ == "__main__":
    main()
