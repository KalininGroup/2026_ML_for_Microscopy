# -*- coding: utf-8 -*-
"""Prueba de no regresion de la v3: con mezcla = 0 debe reproducir la v2 (verosimilitud, estadisticos y bonds).

  python3 -I v3_hmm/prueba_noregresion.py [--pelicula examples_bonds/8PXAOX] [--trazas 60]

Usa las primeras `trazas` trazas de una pelicula (N = 6) con parametros fijos; no ajusta nada.
Tambien imprime la LL con mezcla = 0,5 (solo informativo). Termina con codigo 1 si falla.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
import hmm_v3 as M3  # noqa: E402

M2, H = M3.M2, M3.H
DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "data" / "Phage_tracking_kinetics_hackaton" / "public")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pelicula", default="examples_bonds/8PXAOX")
    ap.add_argument("--trazas", type=int, default=60)
    a = ap.parse_args()
    conj, mid = a.pelicula.split("/")
    N, dt, nf = 6, 1.0, 3600
    df = H.cargar(DATOS / conj / "tracks" / f"{mid}.parquet")
    df = df[df.track_id.isin(df.track_id.unique()[:a.trazas])].reset_index(drop=True)
    d = H.preparar(df, nf)
    saltos = np.unique(d["s"])
    th = dict(kon_c=0.012, koff_kdig=0.014, D_anchor=0.45, off=0.03, sigma_D=0.16)
    pi = np.array([0.5, 0.2, 0.12, 0.08, 0.06, 0.04])
    print(f"{mid}: {len(df)} filas, {len(d['tramos'])} trazas, saltos {saltos.tolist()}")
    t = time.time(); e2 = M2.paso_e(d, N, th, pi, dt, saltos); t2 = time.time() - t
    t = time.time(); e3 = M3.paso_e(d, N, th, pi, dt, saltos, mezcla=0.0); t3 = time.time() - t
    ok = True

    def cmp(nombre, x, y, tol=1e-6):
        nonlocal ok
        err = float(np.max(np.abs(np.asarray(x) - np.asarray(y)) / (1 + np.abs(y))))
        bien = err < tol
        ok &= bien
        print(f"  {nombre:6s} error relativo max {err:.2e}  {'OK' if bien else 'FALLA'}")

    print(f"LL v2 {e2['LL']:.6f}  v3(mezcla=0) {e3['LL']:.6f}   tiempo v2 {t2:.1f} s, v3 {t3:.1f} s")
    cmp("LL", e3["LL"], e2["LL"], 1e-9)
    cmp("X", e3["X"], e2["X"]); cmp("E", e3["E"], e2["E"]); cmp("P0", e3["P0"], e2["P0"]); cmp("We", e3["We"], e2["We"])
    cmp("W", e3["W"].sum(3), e2["W"]); cmp("R", e3["R"].sum(3), e2["R"])      # marginal en j = estadistico v2
    f2 = M2.paso_e(d, N, th, pi, dt, saltos, final=True)
    f3 = M3.paso_e(d, N, th, pi, dt, saltos, final=True, mezcla=0.0)
    ig = float(np.mean(f2["mediana"] == f3["mediana"]))
    print(f"  bonds (mediana) iguales: {ig:.6f}")
    ok &= ig > 0.9999
    em = M3.paso_e(d, N, th, pi, dt, saltos, mezcla=0.5)
    print(f"LL con mezcla 0,5 (mismos parametros): {em['LL']:.2f}  (v2: {e2['LL']:.2f})")
    print("RESULTADO:", "OK, la v3 con mezcla=0 reproduce la v2" if ok else "FALLA")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
