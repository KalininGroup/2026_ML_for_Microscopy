# -*- coding: utf-8 -*-
"""v4: comprueba que las peliculas reales caen dentro de la nube de simulaciones (control del simulador).

  python3 -I v4_hmm/comprobar.py

Para cada componente de x: fraccion de peliculas reales fuera del intervalo 0,5 % - 99,5 % de las simulaciones
de su misma condicion (data/ y ejemplos) y posicion media (en desviaciones de las simulaciones). Una componente
con muchas reales fuera esta mal simulada: hay que quitarla de la entrada (entrenar.QUITAR) o corregir el simulador.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
import resumen as R  # noqa: E402

SAL = BASE / "salidas" / "npe"


def leer(carpeta):
    filas = []
    for fj in sorted(Path(carpeta).glob("*.json")):
        r = json.loads(fj.read_text())
        if r.get("vacia") or r.get("rel_lps") is None or not np.isfinite(r["rel_lps"]):
            continue
        x = R.vector(r, r["label_fraction"], r["rel_lps"])
        filas.append(dict(id=r.get("movie_id", r.get("semilla")), cond=r["condition_id"], **dict(zip(R.NOMBRES, x))))
    return pd.DataFrame(filas)


def main():
    S, Re = leer(SAL / "sims"), leer(SAL / "reales")
    print(f"{len(S)} simulaciones, {len(Re)} peliculas reales con condicion conocida")
    filas = []
    for n in R.NOMBRES:
        fuera, zs = [], []
        for c, g in Re.groupby("cond"):
            s = S[S.cond == c][n]
            if len(s) < 15:
                continue
            lo, hi = s.quantile(0.005), s.quantile(0.995)
            fuera += list((g[n] < lo) | (g[n] > hi))
            zs += list((g[n] - s.mean()) / (s.std() + 1e-9))
        filas.append(dict(componente=n, fuera=np.mean(fuera), z_medio=np.mean(zs), z_sd=np.std(zs)))
    T = pd.DataFrame(filas).round(3)
    print(T.to_string(index=False))
    print("\ncomponentes con mas del 10 % de reales fuera:", T[T.fuera > 0.10].componente.tolist())
    print("componentes con |z medio| > 1:", T[T.z_medio.abs() > 1].componente.tolist())


if __name__ == "__main__":
    main()
