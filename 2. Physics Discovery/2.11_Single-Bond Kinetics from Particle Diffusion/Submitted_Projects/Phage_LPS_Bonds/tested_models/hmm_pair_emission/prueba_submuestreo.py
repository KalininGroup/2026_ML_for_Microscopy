# -*- coding: utf-8 -*-
"""Validacion de la v3 con dt mayor, usando los ejemplos con verdad submuestreados.

  python3 -I v3_hmm/prueba_submuestreo.py [--paso 5] [--procs 6] [--salida salidas/sub5]

Toma 1 de cada `paso` fotogramas de los 6 ejemplos (dt = 1 s -> dt = paso s), ajusta la v3
con N = 6 y compara con la verdad: bonds (examples_bonds) y kon, koff + kdig, D_anchor
(examples_kinetics). Las constantes se calibran con los factores de dt = 1 s
(salidas/v3/resumen_v2.json, o el de v2 si no existe), como haria la entrega. No modifica nada fuera de --salida.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
import hmm_v3 as M  # noqa: E402

DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "data" / "Phage_tracking_kinetics_hackaton" / "public")))
CONJ = ("examples_bonds", "examples_kinetics")


def submuestrear(conj, mid, paso, sal):
    t = pd.read_parquet(DATOS / conj / "tracks" / f"{mid}.parquet")
    t = t[t.frame % paso == 0].copy()
    t["frame"] = (t.frame // paso).astype(np.int32)
    t = t[t.groupby("track_id").frame.transform("size") >= 2]          # trazas con al menos un paso
    ruta = sal / conj / "tracks" / f"{mid}.parquet"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(ruta, index=False)
    return ruta


def ajustar(args):
    ruta, dt, nf, sal = args
    return M.procesar(ruta, 6, dt, nf, sal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paso", type=int, default=5)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--salida", type=Path, default=None)
    a = ap.parse_args()
    sal = a.salida or BASE / "salidas" / f"sub{a.paso}"
    tareas = []
    for conj in CONJ:
        mv = pd.read_csv(DATOS / conj / "movies.csv")
        for r in mv.itertuples():
            ruta = submuestrear(conj, r.movie_id, a.paso, sal / "datos")
            tareas.append((ruta, float(r.dt_s) * a.paso, int(r.n_frames) // a.paso, sal / "ajuste" / conj))
    with ProcessPoolExecutor(a.procs) as ex:
        res = list(ex.map(ajustar, tareas))
    for r in res:
        print(f"{r['movie_id']}: vueltas {r['vueltas']} conv={r['convergio']} {r['segundos']} s  "
              + "  ".join(f"{x}={r[x]:.4g}" for x in M.CLAVES))

    print(f"\n=== BONDS con dt = {a.paso} s (verdad submuestreada) ===")
    tot = []
    for mid in pd.read_csv(DATOS / "examples_bonds" / "movies.csv").movie_id:
        v = pd.read_parquet(sal / "datos" / "examples_bonds" / "tracks" / f"{mid}.parquet").sort_values(
            ["track_id", "frame"], kind="stable")
        p = pd.read_parquet(sal / "ajuste" / "examples_bonds" / "bonds" / f"{mid}.parquet")
        assert (p.frame.values == v.frame.values).all()
        ok = (p.mediana.values == v.bonds.values)
        mae = np.abs(p.mediana.values - v.bonds.values)
        print(f"{mid}: exacto {ok.mean():.4f}  MAE {mae.mean():.4f}  ({len(v)} filas)")
        tot.append((ok.sum(), mae.sum(), len(v)))
    s = np.array(tot).sum(0)
    print(f"GLOBAL: exacto {s[0] / s[2]:.4f}  MAE {s[1] / s[2]:.4f}")

    print(f"\n=== CONSTANTES con dt = {a.paso} s (factores de calibracion de dt = 1 s) ===")
    rf = BASE / "salidas" / "v3" / "resumen_v2.json"                 # factores de la v3 (armar_v3.py --solo-evaluar)
    if not rf.exists():
        rf = BASE / "salidas" / "v2" / "resumen_v2.json"
    print("factores de", rf)
    f = json.loads(rf.read_text())["factores"]
    ver = pd.read_csv(DATOS / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    filas = []
    for mid in ver.index:
        r = json.loads((sal / "ajuste" / "examples_kinetics" / "params" / f"{mid}.json").read_text())
        v = ver.loc[mid]
        for nombre, crudo, fac, verdad in (("kon", r["kon_c"], f["kon"], v.kon),
                                           ("koff+kdig", r["koff_kdig"], f["suma"], v.koff + v.kdig),
                                           ("D_anchor", r["D_anchor"], f["D"], v.D_anchor)):
            eps = 1e-3 if nombre == "D_anchor" else 1e-4
            filas.append(dict(pelicula=mid, parametro=nombre, verdad=verdad, crudo=crudo, calibrado=crudo * fac,
                              err_crudo=abs(np.log10((crudo + eps) / (verdad + eps))),
                              err_calibrado=abs(np.log10((crudo * fac + eps) / (verdad + eps)))))
    T = pd.DataFrame(filas)
    print(T.round(4).to_string(index=False))
    print("\nerror medio |log10| por parametro:")
    print(T.groupby("parametro")[["err_crudo", "err_calibrado"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
