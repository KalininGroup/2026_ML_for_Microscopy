# -*- coding: utf-8 -*-
"""Corre la v3 (hmm_v3.py: v2 + emision por par de estados) sobre uno o varios conjuntos, una pelicula por proceso.

  python3 -I v3_hmm/correr_v3.py [conjuntos...] [--procs 76] [--salida salidas/v3] [--previo salidas/v2] [--mezcla 0.5]
  conjuntos: examples_bonds examples_kinetics data test   (por defecto, los cuatro)

N: data/ y ejemplos, de conditions.csv; test/, de la v1 (salidas/v1/clasificacion_test.csv).
Arranque: con --previo DIR usa los ajustes DIR/<conjunto>/params/<id>.json (p. ej. los de la v2: converge en menos
vueltas); si no existe, el ajuste v0 de salidas/v0 (como la v2); si tampoco, arranque en frio.
Reanudable: salta las peliculas ya terminadas.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
import hmm_v3 as M  # noqa: E402

DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "datos")))
TODOS = ["examples_bonds", "examples_kinetics", "data", "test"]


def tareas(conj, salida, previo_dir=None, mezcla=M.MEZCLA):
    cond = pd.read_csv(DATOS / "conditions.csv").set_index("condition_id").max_multivalency
    mv = pd.read_csv(DATOS / conj / "movies.csv")
    if conj == "test":
        N = mv.movie_id.map(pd.read_csv(BASE / "salidas/v1/clasificacion_test.csv").set_index("movie_id").N)
    else:
        N = mv.condition_id.map(cond)
    assert N.notna().all(), f"{conj}: peliculas sin N"
    out = []
    for m, n in zip(mv.itertuples(), N.astype(int)):
        previo = BASE / "salidas" / ("v1_N18" if conj == "test" and n == 18 else "v0") / conj / "params" / f"{m.movie_id}.json"
        if previo_dir is not None and (previo_dir / conj / "params" / f"{m.movie_id}.json").exists():
            previo = previo_dir / conj / "params" / f"{m.movie_id}.json"
        ruta = DATOS / conj / "tracks" / f"{m.movie_id}.parquet"
        out.append((str(ruta), n, float(m.dt_s), int(m.n_frames), str(salida / conj), str(previo), m.movie_id, mezcla))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conjuntos", nargs="*", default=TODOS)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--salida", default=str(BASE / "salidas" / "v3"))
    ap.add_argument("--previo", type=Path, default=None, help="carpeta con ajustes previos (p. ej. salidas/v2)")
    ap.add_argument("--mezcla", type=float, default=M.MEZCLA, help="0 = v2; 0,5 = mezcla 50/50")
    ap.add_argument("--solo", nargs="*", help="solo estos movie_id (pruebas)")
    a = ap.parse_args()
    ts = [t for c in a.conjuntos for t in tareas(c, Path(a.salida), a.previo, a.mezcla)]
    if a.solo:
        ts = [t for t in ts if Path(t[0]).stem in a.solo]
    ts.sort(key=lambda t: -os.path.getsize(t[0]))             # las mas largas primero
    sin = [Path(t[0]).stem for t in ts if not Path(t[5]).exists()]
    print(f"{len(ts)} peliculas, {a.procs} procesos, mezcla {a.mezcla} -> {a.salida}", flush=True)
    if sin:
        print(f"AVISO: {len(sin)} sin ajuste v0 para arrancar (arranque en frio), p. ej. {sin[:3]}", flush=True)
    t0, fallos = time.time(), 0
    with ProcessPoolExecutor(a.procs) as ex:
        fut = {ex.submit(M.procesar, *t): t[0] for t in ts}
        for k, f in enumerate(as_completed(fut), 1):
            try:
                r = f.result()
                print(f"[{k}/{len(ts)}] {r['movie_id']} N={r['N']} dt={r['dt']} vueltas={r['vueltas']} "
                      f"conv={r['convergio']} {r['segundos']} s  D={r['D_anchor']:.3f} kon_c={r['kon_c']:.5f} "
                      f"koff+kdig={r['koff_kdig']:.5f} off={r['off']:.4f} sigma_D={r['sigma_D']:.3f}", flush=True)
            except Exception as e:                            # noqa: BLE001
                fallos += 1
                print(f"[{k}/{len(ts)}] FALLO {fut[f]}: {e!r}", flush=True)
    print(f"total {time.time() - t0:.0f} s, {fallos} fallos", flush=True)
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
