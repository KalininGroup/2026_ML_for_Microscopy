# -*- coding: utf-8 -*-
"""Compara la emision de la v2 (D_anchor/k + off) con la de la v5 (1/D = k/D_anchor + c).

  python3 -I v5/probar_emision.py [--procs 12] [--salida salidas/v5]

Ajusta las 6 peliculas de ejemplo con las dos emisiones y las compara en tres cosas:
  1. log-verosimilitud  -- comparable sin mas, porque las dos tienen los mismos 5 parametros;
  2. D_anchor SIN calibrar frente a la verdad (las 3 de examples_kinetics);
  3. acierto exacto del numero de enlaces (las 3 de examples_bonds).

No toca la entrega. Escribe <salida>/comparacion.csv y lo imprime.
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
BASE = AQUI.parent
sys.path.insert(0, str(AQUI))
import hmm_v5 as V5  # noqa: E402

DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "datos")))
CONJ = ("examples_bonds", "examples_kinetics")
EPS = 1e-4


def tareas(salida, modo):
    cond = pd.read_csv(DATOS / "conditions.csv").set_index("condition_id").max_multivalency
    out = []
    for conj in CONJ:
        mv = pd.read_csv(DATOS / conj / "movies.csv")
        for m in mv.itertuples():
            N = int(cond[m.condition_id])
            previo = BASE / "salidas" / "v0" / conj / "params" / f"{m.movie_id}.json"
            out.append(dict(ruta=str(DATOS / conj / "tracks" / f"{m.movie_id}.parquet"), N=N,
                            dt=float(m.dt_s), n_frames=int(m.n_frames),
                            salida=str(salida / modo / conj), previo=str(previo),
                            movie_id=m.movie_id, modo=modo))
    return out


def correr(t):
    t = dict(t)
    return V5.procesar(t.pop("ruta"), t.pop("N"), t.pop("dt"), t.pop("n_frames"),
                       t.pop("salida"), previo=t.pop("previo"), movie_id=t["movie_id"],
                       modo=t["modo"])


def acierto(conj, movie_id, carpeta):
    """Fraccion de posiciones con el numero de enlaces exactamente bien."""
    f = Path(carpeta) / "bonds" / f"{movie_id}.parquet"
    if not f.exists():
        return np.nan
    pred = pd.read_parquet(f)
    ver = pd.read_parquet(DATOS / conj / "tracks" / f"{movie_id}.parquet",
                          columns=["track_id", "frame", "bonds"])
    j = ver.merge(pred, on=["track_id", "frame"], how="inner")
    return float((j.mediana == j.bonds).mean()) if len(j) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=min(12, os.cpu_count()))
    ap.add_argument("--salida", default=str(BASE / "salidas" / "v5"))
    a = ap.parse_args()
    salida = Path(a.salida)

    ts = [t for modo in ("v2", "serie") for t in tareas(salida, modo)]
    print(f"{len(ts)} ajustes ({len(ts)//2} peliculas x 2 emisiones), {a.procs} procesos", flush=True)
    t0, fallos = time.time(), 0
    with ProcessPoolExecutor(a.procs) as ex:
        fut = {ex.submit(correr, t): t for t in ts}
        for k, f in enumerate(as_completed(fut), 1):
            t = fut[f]
            try:
                r = f.result()
                print(f"[{k}/{len(ts)}] {t['modo']:5s} {r['movie_id']} N={r['N']} "
                      f"vueltas={r['vueltas']} conv={r['convergio']} {r['segundos']} s  "
                      f"LL={r['loglik']:.1f} D_anchor={r['D_anchor']:.4f} off/c={r['off']:.4f}",
                      flush=True)
            except Exception as e:                            # noqa: BLE001
                fallos += 1
                print(f"[{k}/{len(ts)}] FALLO {t['modo']} {t['movie_id']}: {e}", flush=True)
    print(f"\n{time.time()-t0:.0f} s, {fallos} fallos\n", flush=True)

    # ---------------- comparacion ----------------
    ver = pd.read_csv(DATOS / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    filas = []
    for conj in CONJ:
        for mid in pd.read_csv(DATOS / conj / "movies.csv").movie_id:
            fila = dict(pelicula=mid, conjunto=conj)
            for modo in ("v2", "serie"):
                carp = salida / modo / conj
                fj = carp / "params" / f"{mid}.json"
                if not fj.exists():
                    continue
                p = json.loads(fj.read_text())
                fila[f"LL_{modo}"] = p["loglik"]
                fila[f"D_{modo}"] = p["D_anchor"]
                fila[f"c_{modo}"] = p["off"]
                fila[f"kon_{modo}"] = p["kon_c"]
                fila[f"suma_{modo}"] = p["koff_kdig"]
                if conj == "examples_bonds":
                    fila[f"acierto_{modo}"] = acierto(conj, mid, carp)
                if mid in ver.index:
                    fila["D_verdad"] = ver.D_anchor[mid]
                    fila[f"errD_{modo}"] = abs(np.log10((p["D_anchor"] + EPS) /
                                                        (ver.D_anchor[mid] + EPS)))
                    fila[f"razonD_{modo}"] = ver.D_anchor[mid] / p["D_anchor"]
            filas.append(fila)
    df = pd.DataFrame(filas)
    salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida / "comparacion.csv", index=False)

    def muestra(cols, titulo):
        c = [x for x in cols if x in df.columns]
        sub = df[["pelicula"] + c].dropna(how="all", subset=c)
        if len(sub):
            print(titulo); print(sub.to_string(index=False, float_format=lambda v: f"{v:.4f}")); print()

    print("=" * 78)
    muestra(["LL_v2", "LL_serie"], "LOG-VEROSIMILITUD (mas alta = mejor; mismos 5 parametros)")
    if {"LL_v2", "LL_serie"} <= set(df.columns):
        g = (df.LL_serie - df.LL_v2).dropna()
        print(f"  la serie gana en {int((g > 0).sum())}/{len(g)} peliculas; "
              f"mediana de la ganancia {g.median():.1f}\n")
    muestra(["acierto_v2", "acierto_serie"], "ACIERTO EXACTO DE ENLACES")
    muestra(["D_verdad", "D_v2", "D_serie", "razonD_v2", "razonD_serie"],
            "D_anchor SIN CALIBRAR  (razonD = verdad/estimacion; 1,00 seria perfecto)")
    muestra(["errD_v2", "errD_serie"], "error |log10| de D_anchor sin calibrar")
    muestra(["c_serie"], "c ajustado (la medida directa da 0,36 a 0,46)")
    print(f"escrito {salida / 'comparacion.csv'}")


if __name__ == "__main__":
    main()
