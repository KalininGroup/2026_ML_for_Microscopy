# -*- coding: utf-8 -*-
"""Casos difíciles del etiquetado: dónde se equivoca el HMM libre y cuánto pesa cada caso.

Para cada posición se calculan, con la verdad (`bonds`), rasgos que pueden explicar el error:
  k verdadero, escala de D de la traza (verdadera en simulación, estimada con los bonds en datos
  reales), distancia a la transición verdadera más cercana, duración del nivel verdadero, largo de
  la traza, edad desde el aterrizaje y tiempo hasta el final, largo del tramo sin huecos.

    python casos_dificiles.py [--cache-sim /tmp/sim/cache] [--salida resultados/casos_dificiles]

Base: HMM libre del repositorio (transiciones vecinas, K = 6, marginales, estado j = j enlaces).
"""
import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import hmm_libre_eval as H  # noqa: E402
import bdhmm  # noqa: E402
from correr_simulaciones import ESC  # noqa: E402
from simular_peliculas import simular_pelicula  # noqa: E402
from parquet_min import read_parquet  # noqa: E402

BINS = {
    "k_verdadero": None,
    "escala_D": [0, 0.8, 0.9, 1.1, 1.25, 9],
    "dist_transicion": [-1, 0, 1, 3, 7, 15, 1e9],
    "duracion_nivel": [0, 2, 5, 10, 20, 50, 1e9],
    "largo_traza": [0, 30, 100, 300, 1000, 1e9],
    "edad": [-1, 2, 10, 30, 100, 1e9],
    "hasta_fin": [-1, 2, 10, 30, 100, 1e9],
    "largo_tramo": [-1, 5, 15, 40, 100, 1e9],
}


def rasgos(d, dt):
    """d ordenado por traza y fotograma, con columna bonds. Distancias en posiciones."""
    d = d.sort_values(["track_id", "frame"]).reset_index(drop=True)
    tid = d.track_id.to_numpy(); b = d.bonds.to_numpy()
    nueva_traza = np.r_[True, tid[1:] != tid[:-1]]
    nuevo_run = nueva_traza | np.r_[True, b[1:] != b[:-1]]
    run = np.cumsum(nuevo_run)
    rl = pd.Series(run).map(pd.Series(run).value_counts()).to_numpy()
    idx_run = pd.Series(np.ones(len(d))).groupby(run).cumsum().to_numpy() - 1
    # ¿el run empieza / termina por un cambio de k (no por inicio / fin de traza)?
    run_ini_traza = pd.Series(nueva_traza).groupby(run).transform("first").to_numpy()
    fin_traza = np.r_[tid[1:] != tid[:-1], True]
    run_fin_traza = pd.Series(fin_traza).groupby(run).transform("max").to_numpy()
    d_prev = np.where(run_ini_traza, np.inf, idx_run)
    d_next = np.where(run_fin_traza, np.inf, rl - 1 - idx_run)
    dist = np.minimum(d_prev, d_next)
    g = d.groupby("track_id")
    d["k_verdadero"] = b
    d["dist_transicion"] = np.where(np.isinf(dist), 1e8, dist)
    d["duracion_nivel"] = rl
    d["largo_traza"] = g.frame.transform("size")
    d["edad"] = g.cumcount()
    d["hasta_fin"] = d.largo_traza - 1 - d.edad
    seg = (g.frame.diff() != 1).cumsum()
    d["largo_tramo"] = seg.map(seg.value_counts())
    if "escala_D" not in d:                                   # datos reales: estimar con los bonds
        dx = g.x_um.diff(); dy = g.y_um.diff(); r2 = dx ** 2 + dy ** 2
        ok = (g.frame.diff() == 1) & (g.bonds.shift(1) == d.bonds)
        Dk = (r2[ok].groupby(d.bonds[ok]).mean() / (4 * dt))
        ratio = (r2 / (4 * dt * d.bonds.map(Dk))).where(ok)
        esc = ratio.groupby(d.track_id).agg(["mean", "count"])
        d["escala_D"] = d.track_id.map(esc["mean"].where(esc["count"] >= 10))
    return d


def tabla_casos(d, pred, nombre="modelo"):
    e = np.asarray(pred) - d.k_verdadero.to_numpy()
    ok = e == 0; tot_err = max((~ok).sum(), 1); big = np.abs(e) >= 2
    filas = []
    for col, bins in BINS.items():
        x = d[col]
        cat = x if bins is None else pd.cut(x, bins, right=True)
        for c, idx in pd.Series(np.arange(len(d))).groupby(cat.to_numpy() if bins is None else cat.astype(str).to_numpy()):
            i = idx.to_numpy()
            filas.append(dict(modelo=nombre, rasgo=col, categoria=str(c), n=len(i), frac_pos=len(i) / len(d),
                              exacto=ok[i].mean(), pm1=(np.abs(e[i]) <= 1).mean(), sesgo=e[i].mean(),
                              frac_errores=(~ok[i]).sum() / tot_err, frac_err_grandes=big[i].sum() / max(big.sum(), 1)))
    return pd.DataFrame(filas)


def base_twin(esc, cache):
    p = dict(ESC[esc])
    df, _ = simular_pelicula(movie_id=esc, dt=1.0, T=3600.0, **p)
    d, s, r2, lens = H.tramos(df)
    batches = bdhmm.make_batches(r2, lens, size=256)
    z = np.load(os.path.join(cache, f"{esc}_bd_dt1", "bd_K6.npz"))
    fr = dict(s2=z["s2"], A=z["A"], pi=z["pi"], batches=batches)
    post = H.posterior(fr, r2)
    pred = np.minimum(H.a_posiciones(d, s, post, conv="avg"), p["N"])
    return d, pred, 1.0


def base_real(m, ruta, cache):
    d0 = read_parquet(ruta)
    d, s, r2, lens = H.tramos(d0)
    batches = bdhmm.make_batches(r2, lens, size=256)
    fr = H.ajustar_con_cache(os.path.join(cache, m), "bd", 6, r2, lens, batches, 4, None)
    pred = np.minimum(H.a_posiciones(d, s, fr["post"], conv="avg"), 6)
    return d, pred, 5.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-sim", default="/tmp/sim/cache")
    ap.add_argument("--cache-real", default="/tmp/casos_cache")
    ap.add_argument("--datos", default="/tmp/reto211_sub5")
    ap.add_argument("--tmp", default="/tmp/casos")
    ap.add_argument("--salida", default=str(AQUI / "resultados" / "casos_dificiles"))
    a = ap.parse_args()
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True); Path(a.tmp).mkdir(exist_ok=True)
    tablas, conf = [], []
    trabajos = [("gemelo_" + m, lambda m=m: base_twin("gemelo_" + m, a.cache_sim)) for m in ("8PXAOX", "BWPU3Z", "9HV39E")]
    trabajos += [(m + "_dt5", lambda m=m: base_real(m, f"{a.datos}/examples_bonds/{m}.parquet", a.cache_real))
                 for m in ("8PXAOX", "BWPU3Z", "9HV39E")]
    for nombre, fn in trabajos:
        d, pred, dt = fn()
        d = rasgos(d, dt)
        d["pred_base"] = pred
        d.to_pickle(f"{a.tmp}/{nombre}.pkl")
        t = tabla_casos(d, pred, "base"); t.insert(0, "pelicula", nombre); tablas.append(t)
        cm = pd.crosstab(d.k_verdadero, pd.Series(pred, name="pred"), normalize="index").round(3)
        cm.insert(0, "pelicula", nombre); conf.append(cm.reset_index())
        print(nombre, "exacto", round(float((pred == d.k_verdadero).mean()), 3), flush=True)
    pd.concat(tablas).to_csv(out / "tabla_casos_base.csv", index=False)
    pd.concat(conf).to_csv(out / "confusion_base.csv", index=False)


if __name__ == "__main__":
    main()
