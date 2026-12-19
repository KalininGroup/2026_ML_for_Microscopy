# -*- coding: utf-8 -*-
"""v4: calcula los resumenes (entrada del NPE) de las peliculas reales y de las simuladas.

  python3 -I v4_hmm/correr.py reales [--procs 5]              -> salidas/npe/reales/<movie_id>.json
  python3 -I v4_hmm/correr.py sims --n 6000 [--procs 5] [--desde 0]   -> salidas/npe/sims/<semilla>.json

Reanudable (salta lo ya hecho). Una pelicula o simulacion por proceso.
reales: arranca del ajuste v2 (salidas/v2/.../params/<id>.json si existe; si no,
        v2_hmm/resultados/estimaciones_crudas_v2.csv). N de test: salidas/v1/clasificacion_test.csv.
sims:   prior centrado en las estimaciones v2 de una pelicula de data/ elegida al azar (plantilla: condicion,
        N, dt, label_fraction, numero de particulas), ver `muestrear`.
Las peliculas con dt < 0,5 s se adelgazan a un fotograma por segundo (igual en reales y simuladas).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
import resumen as R  # noqa: E402
import simulador as S  # noqa: E402

H = R.H
DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "data" / "Phage_tracking_kinetics_hackaton" / "public")))
SAL = BASE / "salidas" / "npe"
FACT = dict(kon=1.18, suma=1.11, D=1.22)          # verdad / estimacion v2 (v2_hmm/resultados/resumen_v2.json)
K_EM = 3                                          # max_pasos del EM corto


def adelgazar(df, dt, n_frames):
    if dt >= 0.5:
        return df, dt, n_frames
    paso = int(round(1 / dt))
    df = df[df.frame % paso == 0].copy()
    df["frame"] = df.frame // paso
    df = df[df.groupby("track_id").frame.transform("size") >= 2].reset_index(drop=True)
    return df, dt * paso, n_frames // paso


def guardar(ruta, d):
    tmp = ruta.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    tmp.rename(ruta)


# ---------------------------------------------------------------- reales
def tabla_reales():
    cond = pd.read_csv(DATOS / "conditions.csv").set_index("condition_id")
    cru = pd.read_csv(BASE / "v2_hmm" / "resultados" / "estimaciones_crudas_v2.csv").set_index("movie_id")
    n_test = pd.read_csv(BASE / "salidas" / "v1" / "clasificacion_test.csv").set_index("movie_id").N
    filas = []
    for conj in ("examples_bonds", "examples_kinetics", "data", "test"):
        mv = pd.read_csv(DATOS / conj / "movies.csv")
        for m in mv.itertuples():
            c = getattr(m, "condition_id", None)
            N = int(cond.max_multivalency[c]) if c is not None else int(n_test[m.movie_id])
            fj = BASE / "salidas" / "v2" / conj / "params" / f"{m.movie_id}.json"
            if fj.exists():
                p = json.loads(fj.read_text()); th = {k: p[k] for k in ("kon_c", "koff_kdig", "D_anchor", "off")}
                pi = p["pi"]
            else:
                th = {k: float(cru.loc[m.movie_id, k]) for k in ("kon_c", "koff_kdig", "D_anchor", "off")}; pi = None
            filas.append(dict(movie_id=m.movie_id, conjunto=conj, condition_id=c, N=N, dt=float(m.dt_s),
                              n_frames=int(m.n_frames), label_fraction=float(m.label_fraction),
                              n_tracks=int(m.n_tracks), rel_lps=float(cond.rel_lps_conc[c]) if c else np.nan,
                              rel_part=float(cond.rel_particle_conc[c]) if c else np.nan,
                              ruido=cond.noise[c] if c else None, th=th, pi=pi))
    return filas


def una_real(f):
    ruta = SAL / "reales" / f"{f['movie_id']}.json"
    if ruta.exists():
        return f["movie_id"], 0.0
    t0 = time.time()
    df = H.cargar(DATOS / f["conjunto"] / "tracks" / f"{f['movie_id']}.parquet")
    df, dt, nf = adelgazar(df, f["dt"], f["n_frames"])
    r = R.resumir(df, f["N"], dt, nf, f["th"], f["pi"] if dt == f["dt"] else None, max_pasos=K_EM)
    r.update({k: f[k] for k in ("movie_id", "conjunto", "condition_id", "label_fraction", "n_tracks", "rel_lps",
                                "rel_part", "ruido")}, dt_original=f["dt"])
    guardar(ruta, r)
    return f["movie_id"], time.time() - t0


# ---------------------------------------------------------------- simuladas
def plantillas():
    return [f for f in tabla_reales() if f["conjunto"] == "data"]


def muestrear(g, pl):
    """Un juego de parametros del prior. Devuelve (parametros del simulador, plantilla)."""
    f = pl[int(g.integers(len(pl)))]
    th = f["th"]
    kon = th["kon_c"] * FACT["kon"] * np.exp(0.35 * g.normal())
    suma = th["koff_kdig"] * FACT["suma"] * np.exp(0.30 * g.normal())
    frac = 0.0 if g.random() < 0.3 else float(g.uniform(0.03, 1.0))
    L_ref = float(np.exp(g.uniform(np.log(1.0e5), np.log(5.0e5))))
    p = dict(N=f["N"], dt=f["dt"], n_frames=f["n_frames"], kon=float(kon), koff=float((1 - frac) * suma),
             kdig=float(frac * suma), D_anchor=float(th["D_anchor"] * FACT["D"] * np.exp(0.12 * g.normal())),
             delta=float(g.uniform(0.12, 0.32)), tau=float(g.uniform(0.12, 0.26)),
             sigma_D=float(g.uniform(0.12, 0.27)),
             sig2=float(np.exp(g.uniform(np.log(1e-4), np.log(8e-3))) * (3.0 if f["ruido"] == "high" else 1.0)),
             beta=float(np.clip(0.03 + 0.07 * g.normal(), -0.1, 0.25)),
             early=float(g.uniform(0.0, 0.25)), tau_e=float(np.exp(g.uniform(np.log(200.0), np.log(1200.0)))), gamma=float(g.uniform(-0.6, 0.2)),
             L0=L_ref * f["rel_lps"], L_ref=L_ref, frac=frac,
             aterrizajes=float(f["n_tracks"] / f["label_fraction"] * 1.07 * np.exp(0.15 * g.normal())),
             label_fraction=f["label_fraction"], p_gap=float(g.uniform(0.025, 0.045)), campo=100.0)
    return p, f


def una_sim(args):
    semilla, pl = args
    ruta = SAL / "sims" / f"{semilla:06d}.json"
    if ruta.exists():
        return semilla, 0.0
    t0 = time.time()
    g = np.random.default_rng([2611, semilla])
    p, f = muestrear(g, pl)
    df, info = S.simular(p, int(g.integers(2 ** 31)))
    if info.get("trazas", 0) < 20:
        guardar(ruta, dict(semilla=semilla, vacia=True, p=p, info=info))
        return semilla, time.time() - t0
    df, dt, nf = adelgazar(df[["track_id", "frame", "x_um", "y_um"]], p["dt"], p["n_frames"])
    c_med = 0.5 * (1 + info["c_final"])
    th0 = dict(kon_c=p["kon"] * c_med / FACT["kon"], koff_kdig=(p["koff"] + p["kdig"]) / FACT["suma"],
               D_anchor=p["D_anchor"] / FACT["D"], off=f["th"]["off"])
    r = R.resumir(df, p["N"], dt, nf, th0, None, max_pasos=K_EM)
    r.update(semilla=semilla, p=p, info=info, plantilla=f["movie_id"], condition_id=f["condition_id"],
             label_fraction=p["label_fraction"], rel_lps=f["rel_lps"], rel_part=f["rel_part"], dt_original=p["dt"],
             n_tracks=info["trazas"], segundos=round(time.time() - t0, 1))
    guardar(ruta, r)
    return semilla, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("que", choices=["reales", "sims"])
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--desde", type=int, default=0)
    a = ap.parse_args()
    (SAL / a.que).mkdir(parents=True, exist_ok=True)
    if a.que == "reales":
        tareas = tabla_reales(); fn = una_real
        tareas.sort(key=lambda f: -(f["n_tracks"] * (3 if f["N"] == 18 else 1)))
    else:
        pl = plantillas(); fn = una_sim
        tareas = [(s, pl) for s in range(a.desde, a.desde + a.n)]
    print(f"{a.que}: {len(tareas)} tareas, {a.procs} procesos -> {SAL / a.que}", flush=True)
    t0, fallos = time.time(), 0
    with ProcessPoolExecutor(a.procs) as ex:
        fut = [ex.submit(fn, t) for t in tareas]
        for k, f in enumerate(as_completed(fut), 1):
            try:
                quien, seg = f.result()
                if seg and (k % 20 == 0 or a.que == "reales"):
                    print(f"[{k}/{len(tareas)}] {quien} {seg:.0f} s  (total {time.time() - t0:.0f} s)", flush=True)
            except Exception as e:                               # noqa: BLE001
                fallos += 1
                print(f"[{k}/{len(tareas)}] FALLO: {e!r}", flush=True)
    print(f"total {time.time() - t0:.0f} s, {fallos} fallos", flush=True)


if __name__ == "__main__":
    main()
