# -*- coding: utf-8 -*-
"""Lanza hmm_pelicula sobre un conjunto de peliculas en paralelo.

  python3 correr.py <conjunto> [--procs 14] [--N-test 6] [--salida salidas/v0]
  conjunto: data | test | examples_bonds | examples_kinetics

N: en data/ y ejemplos sale de conditions.csv; en test/ (sin condicion) se usa
--N-test (v0: 6 para todas). Reanudable: salta peliculas ya terminadas.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import hmm_pelicula as H  # noqa: E402

# carpeta public/ del problema: variable P1_DATOS o ./datos junto a este script
DATOS = Path(os.environ.get("P1_DATOS", str(AQUI / "datos")))


def tareas(conjunto, N_test, N_forzado=None):
    cond = pd.read_csv(DATOS / "conditions.csv").set_index("condition_id")
    mv = pd.read_csv(DATOS / conjunto / "movies.csv")
    out = []
    for _, m in mv.iterrows():
        if "condition_id" in mv and isinstance(m.get("condition_id"), str):
            N = int(cond.loc[m.condition_id, "max_multivalency"])
        else:
            N = N_test
        if N_forzado:
            N = N_forzado
        ruta = DATOS / conjunto / "tracks" / f"{m.movie_id}.parquet"
        out.append((str(ruta), N, float(m.dt_s), int(m.n_frames)))
    # las mas grandes primero: reparte mejor la carga
    return sorted(out, key=lambda t: -os.path.getsize(t[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conjunto")
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--N-test", type=int, default=6)
    ap.add_argument("--N-forzado", type=int, default=None,
                    help="usa este N en todas las peliculas (p. ej. 18 para comparar verosimilitudes)")
    ap.add_argument("--salida", default=str(AQUI / "salidas" / "v0"))
    a = ap.parse_args()
    sal = Path(a.salida) / a.conjunto
    ts = tareas(a.conjunto, a.N_test, a.N_forzado)
    t0 = time.time()
    print(f"{a.conjunto}: {len(ts)} peliculas, {a.procs} procesos -> {sal}", flush=True)
    with ProcessPoolExecutor(a.procs) as ex:
        fut = {ex.submit(H.procesar, r, N, dt, nf, sal): r for r, N, dt, nf in ts}
        for k, f in enumerate(as_completed(fut), 1):
            try:
                r = f.result()
                print(f"[{k}/{len(ts)}] {r['movie_id']} N={r['N']} dt={r['dt']} "
                      f"vueltas={r['vueltas']} {r['segundos']} s  "
                      f"D={r['D_anchor']:.3f} kon_c={r['kon_c']:.5f} "
                      f"koff+kdig={r['koff_kdig']:.5f}", flush=True)
            except Exception as e:                      # noqa: BLE001
                print(f"[{k}/{len(ts)}] FALLO {fut[f]}: {e!r}", flush=True)
    print(f"total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
