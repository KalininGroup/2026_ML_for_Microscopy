# -*- coding: utf-8 -*-
"""Etiqueta enlaces y estima D_anchor con la configuración recomendada del HMM libre mejorado.

Configuración (la que mejor resultó en la ablación, ver INFORME_estrategia_casos_dificiles.md):
  K = N (de conditions.csv; 6 si no se conoce), escalera v_j = c/(j + 0,24), escala de D por traza
  (rejilla de 5 valores), huecos con M^s, estado de salida; saltos de ±2 si dt >= 5 s.

    python etiquetar_plus.py <public> <salida> [--sets examples_bonds,data] [--movies ID1,ID2] [--procs 4]

Escribe <salida>/bonds/<movie_id>.csv (track_id, frame, bonds) y <salida>/parametros.csv. Si la
película trae `bonds`, añade el acierto al CSV de parámetros. Reanudable.
"""
import argparse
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
import hmm_libre_plus as P  # noqa: E402
from correr_reales import leer_tracks  # noqa: E402

DELTA = 0.24


def una(a):
    ruta, mid, N, dt, salida = a
    fb = salida / "bonds" / f"{mid}.csv"; fp = salida / "por_pelicula" / f"{mid}.csv"
    if fp.exists():
        return pd.read_csv(fp).iloc[0].to_dict()
    d = leer_tracks(ruta)
    if dt is None:
        q = d.sort_values(["track_id", "frame"]).groupby("track_id")
        dt = float((q.t_s.diff() / q.frame.diff()).median())
    nf = int(d.frame.max()) + 1
    m = P.HMMPlus(N, dt, escala=True, ley=True, aprender_delta=False, delta0=DELTA,
                  banda=2 if dt >= 5 else 1).ajustar(d, nf)
    Pm, esc = m.marginales()
    moda, mediana = P.decodificar(Pm)
    out = pd.DataFrame(dict(track_id=m.d.track_id, frame=m.d.frame, bonds=mediana))
    fb.parent.mkdir(parents=True, exist_ok=True); out.to_csv(fb, index=False)
    est = m.est_final
    kon_c, mu = H.cinetica_desde_libre(est["XI"], est["EX"], N, dt) if N <= 8 else (np.nan, np.nan)
    fila = dict(movie_id=mid, N=N, dt_s=dt, D_anchor=m.D_anchor(), kon_c_libre=kon_c, koff_kdig_libre=mu,
                iter=m.iters, segundos=round(m.segundos, 1), logL=m.ll)
    if "bonds" in m.d:
        e = mediana - m.d.bonds.to_numpy()
        fila.update(exacto=float(np.mean(e == 0)), pm1=float(np.mean(np.abs(e) <= 1)), mae=float(np.mean(np.abs(e))))
    fp.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame([fila]).to_csv(fp, index=False)
    return fila


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("public"); ap.add_argument("salida")
    ap.add_argument("--sets", default="examples_bonds")
    ap.add_argument("--movies", default="")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    pub = Path(a.public); sal = Path(a.salida); sal.mkdir(parents=True, exist_ok=True)
    cond = pd.read_csv(pub / "conditions.csv") if (pub / "conditions.csv").exists() else None
    solo = set(a.movies.split(",")) if a.movies else None
    tareas = []
    for st in a.sets.split(","):
        meta = pd.read_csv(pub / st / "movies.csv")
        for _, mm in meta.iterrows():
            if solo and mm.movie_id not in solo:
                continue
            N = 6; cid = mm.get("condition_id", "")
            if cond is not None and isinstance(cid, str) and cid and "max_multivalency" in cond:
                N = int(cond.set_index("condition_id").loc[cid, "max_multivalency"])
            dt = float(mm["dt_s"]) if "dt_s" in mm else None
            tareas.append((pub / st / "tracks" / f"{mm.movie_id}.parquet", mm.movie_id, N, dt, sal))
    filas = []
    with ProcessPoolExecutor(a.procs) as ex:
        for f in ex.map(una, tareas):
            filas.append(f); print(f["movie_id"], {k: round(v, 3) for k, v in f.items() if k in ("exacto", "pm1", "D_anchor")},
                                   flush=True)
    pd.DataFrame(filas).to_csv(sal / "parametros.csv", index=False)


if __name__ == "__main__":
    main()
