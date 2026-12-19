# -*- coding: utf-8 -*-
"""HMM libre + BIC sobre las 6 películas de ejemplo reales disponibles en el repositorio.

Los datos crudos del reto (`public/`) no están en la carpeta. Lo único real que hay son las 6
películas de ejemplo submuestreadas cada 5 fotogramas (dt = 5 s), guardadas en el historial de
git de Single_bond_kinetics (commit 9e03cfd, `salidas/sub5/datos/...`). Este script las extrae
(si hace falta), ajusta el HMM libre con K = 1..8 (vecinas y libres) y escribe:

    resultados/real_dt5/bic.csv        logL, BIC, AIC, D y ocupación por película, transición y K
    resultados/real_dt5/eval.csv       exactitud contra `bonds` (solo examples_bonds)
    resultados/real_dt5/cinetica.csv   kon·c, koff+kdig y D_anchor desde el HMM libre con K = 6

    python correr_reales.py [--repo <repository root>] [--n-init 4] [--procs 4]

Con los datos completos del reto (dt real, todas las películas):

    python correr_reales.py --public C:/ruta/public --sets examples_bonds --salida resultados/real_dt1
    python correr_reales.py --public C:/ruta/public --sets data --movies JIJHW7,HD3IF3 --salida resultados/data
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import hmm_libre_eval as H  # noqa: E402
from parquet_min import read_parquet  # noqa: E402

COMMIT = "9e03cfdb88c5cefbb4ed3e931666b9f65577f0c1"
PELIS = {"examples_bonds": ["8PXAOX", "BWPU3Z", "9HV39E"], "examples_kinetics": ["SAUJ7P", "FZKVZK", "X6BIQ3"]}
COND = {"8PXAOX": "C09", "BWPU3Z": "C12", "9HV39E": "C06", "SAUJ7P": "C09", "FZKVZK": "C12", "X6BIQ3": "C06"}


def extraer(repo, destino):
    for st, ms in PELIS.items():
        for m in ms:
            out = destino / st / f"{m}.parquet"
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            blob = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), "show",
                                   f"{COMMIT}:salidas/sub5/datos/{st}/tracks/{m}.parquet"],
                                  check=True, capture_output=True).stdout
            out.write_bytes(blob)


def leer_tracks(ruta):
    try:
        return pd.read_parquet(ruta)                       # con pyarrow instalado
    except Exception:
        return read_parquet(ruta)                          # lector mínimo de este repositorio


def una(args):
    ruta, m, n_init, salida, N, n_frames, cond, dt = args
    parc = [salida / "por_pelicula" / f"{x}_{m}.csv" for x in ("bic", "eval", "cin")]
    if parc[0].exists():                                   # reanudable
        def leer(p):
            try:
                return pd.read_csv(p)
            except pd.errors.EmptyDataError:
                return pd.DataFrame()
        return tuple(leer(p) for p in parc)
    d = leer_tracks(ruta)
    if dt is None:
        q = d.sort_values(["track_id", "frame"]).groupby("track_id")
        dt = float((q.t_s.diff() / q.frame.diff()).median())
    n_frames = n_frames or int(d.frame.max()) + 1
    log = open(salida / f"log_{m}.txt", "w")
    b, e, c = H.procesar(d, dt, N, Ks=range(1, 9), transs=("bd", "full"), n_init=n_init, delta=0.24,
                         n_frames=n_frames, movie_id=m, log=lambda s: (print(s, file=log, flush=True)))
    parc[0].parent.mkdir(exist_ok=True)
    for t, p in zip((b, e, c), parc):
        if len(t):
            t.insert(1, "condition_id", cond)
        t.to_csv(p, index=False)
    return b, e, c


def tareas_public(public, sets, n_init, salida, solo=None):
    """Modo carpeta `public` del reto (datos completos): N desde conditions.csv si se conoce."""
    public = Path(public)
    cond = pd.read_csv(public / "conditions.csv") if (public / "conditions.csv").exists() else None
    out = []
    for st in sets.split(","):
        meta = pd.read_csv(public / st / "movies.csv")
        for _, mm in meta.iterrows():
            if solo and mm.movie_id not in solo:
                continue
            N = 6
            cid = mm.get("condition_id", "")
            if cond is not None and isinstance(cid, str) and cid and "max_multivalency" in cond:
                N = int(cond.set_index("condition_id").loc[cid, "max_multivalency"])
            dt = float(mm["dt_s"]) if "dt_s" in mm else None
            out.append((public / st / "tracks" / f"{mm.movie_id}.parquet", mm.movie_id, n_init, salida, N, None,
                        cid, dt))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(AQUI.parents[2]))
    ap.add_argument("--datos", default="/tmp/reto211_sub5")
    ap.add_argument("--n-init", type=int, default=4)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--salida", default=str(AQUI / "resultados" / "real_dt5"))
    ap.add_argument("--public", default="", help="carpeta public/ del reto (datos completos, dt real)")
    ap.add_argument("--sets", default="examples_bonds,examples_kinetics")
    ap.add_argument("--movies", default="", help="lista separada por comas (opcional)")
    a = ap.parse_args()
    salida = Path(a.salida); salida.mkdir(parents=True, exist_ok=True)
    if a.public:
        tareas = tareas_public(a.public, a.sets, a.n_init, salida, set(a.movies.split(",")) if a.movies else None)
    else:
        datos = Path(a.datos)
        extraer(Path(a.repo), datos)
        tareas = [(datos / st / f"{m}.parquet", m, a.n_init, salida, 6, 720, COND[m], None)
                  for st, ms in PELIS.items() for m in ms]
    B, E, C = [], [], []
    with ProcessPoolExecutor(a.procs) as ex:
        for b, e, c in ex.map(una, tareas):
            B.append(b); E.append(e); C.append(c)
            print(b.movie_id.iloc[0], "listo", flush=True)
    pd.concat(B).to_csv(salida / "bic.csv", index=False)
    pd.concat(E).to_csv(salida / "eval.csv", index=False)
    pd.concat(C).to_csv(salida / "cinetica.csv", index=False)


if __name__ == "__main__":
    main()
