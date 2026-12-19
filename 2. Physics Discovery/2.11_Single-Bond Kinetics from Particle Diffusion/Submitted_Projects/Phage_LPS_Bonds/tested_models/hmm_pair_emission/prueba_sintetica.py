# -*- coding: utf-8 -*-
"""Comprueba hmm_v3 con peliculas simuladas de verdad conocida (N = 18, dt = 0,2 y 5 s).

Simula el MISMO modelo que ajusta el HMM: prueba que el codigo es correcto en esos
regimenes, no que el modelo sea fiel a los datos reales.
    python3 -I v3_hmm/prueba_sintetica.py <carpeta_temporal>
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hmm_v3 as M  # noqa: E402

CASOS = [  # nombre, N, dt, kon, suma, D, off, sigma_D, trazas
    ("N6_dt1", 6, 1.0, 0.012, 0.014, 0.50, 0.035, 0.15, 500),
    ("N6_dt02", 6, 0.2, 0.012, 0.014, 0.50, 0.010, 0.15, 150),
    ("N6_dt5", 6, 5.0, 0.012, 0.014, 0.50, 0.100, 0.15, 500),
    ("N18_dt1", 18, 1.0, 0.0045, 0.012, 0.60, 0.035, 0.15, 500),
]


def simular(N, dt, kon, suma, D, off, sD, ntr, T=3600.0, seed=1):
    g = np.random.default_rng(seed)
    nf = int(T / dt)
    filas = []
    for tr in range(ntr):
        f = int(g.integers(0, nf - 20)); k = 1; e = np.exp(sD * g.normal()); t = 0.0
        ks, fr = [], []
        sig = g.exponential(1 / (kon * (N - k) + suma * k))
        while f < nf and k > 0:
            ks.append(k); fr.append(f); f += 1; t += dt
            while k > 0 and sig < t:
                k += 1 if g.random() < kon * (N - k) / (kon * (N - k) + suma * k) else -1
                if k:
                    sig += g.exponential(1 / (kon * (N - k) + suma * k))
        ks = np.array(ks)
        # paso que sale de cada fila: varianza 2 D e dt / k + off (modelo del HMM)
        s = np.sqrt(2 * D * e * dt / ks + off)
        xy = np.cumsum(np.r_[[[0, 0]], s[:-1, None] * g.normal(size=(len(ks) - 1, 2))], 0)
        ok = g.random(len(ks)) > 0.0                # sin huecos: el off por paso no es aditivo
        filas.append(pd.DataFrame(dict(track_id=tr, frame=np.array(fr), x_um=xy[:, 0], y_um=xy[:, 1], bonds=ks))[ok])
    return pd.concat(filas, ignore_index=True), nf


def caso(a):
    c, tmp = a
    nom, N, dt, *par, ntr = c
    df, nf = simular(N, dt, *par, ntr)
    ruta = Path(tmp) / f"{nom}.parquet"
    df.to_parquet(ruta, index=False)
    r = M.procesar(ruta, N, dt, nf, Path(tmp) / "out")
    b = pd.read_parquet(Path(tmp) / "out/bonds" / f"{nom}.parquet")
    e = np.abs(b.mediana.to_numpy().astype(int) - df.bonds.to_numpy())
    ll = np.array([h["loglik"] for h in r["hist"]])
    return (f"{nom:8s} filas {len(df):7d} vueltas {r['vueltas']:3d} conv {r['convergio']} {r['segundos']:.0f} s | "
            + " ".join(f"{k} {r[kk]:.4f}/{v:.4f}" for k, kk, v in
                       zip(("kon", "suma", "D", "off", "sD"), M.CLAVES, par))
            + f" | exacto {np.mean(e == 0):.3f} MAE {e.mean():.3f} | LL final-inicial {ll[-1] - ll[0]:.0f}")


if __name__ == "__main__":
    tmp = Path(sys.argv[1]); tmp.mkdir(parents=True, exist_ok=True)
    print("ajustado/verdadero")
    with ProcessPoolExecutor(4) as ex:
        for x in ex.map(caso, [(c, str(tmp)) for c in CASOS]):
            print(x, flush=True)
