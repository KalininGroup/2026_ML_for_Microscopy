# -*- coding: utf-8 -*-
"""Checks the diffusion law D = D_anchor / k with the TRUE bonds (examples_bonds).

For each lag L = 1..4 it takes pairs of rows of the same track exactly L frames apart
and with constant `bonds` over the whole stretch; it averages the squared displacement per k and fits
MSD(L) = 4 * D(k) * L * dt + intercept.

If the D_anchor/k law held, k * D(k) would be constant.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATOS = Path(os.environ.get("P1_DATOS", "")) / "examples_bonds"
LAGS = (1, 2, 3, 4)
KMAX = 6


def pares(tr, fr, bo, x, y, L):
    """Returns (k, dr2) of the valid pairs at distance L."""
    n = len(tr)
    if n <= L:
        return np.array([]), np.array([])
    ok = (tr[L:] == tr[:-L]) & (fr[L:] - fr[:-L] == L)
    for j in range(1, L + 1):                      # bonds constant over the whole stretch
        ok &= bo[j:n - L + j] == bo[:-L]
    i = np.flatnonzero(ok)
    dr2 = (x[i + L] - x[i]) ** 2 + (y[i + L] - y[i]) ** 2
    return bo[i], dr2


def main():
    mv = pd.read_csv(DATOS / "movies.csv")
    filas, resumen = [], []
    for _, m in mv.iterrows():
        d = pd.read_parquet(DATOS / "tracks" / f"{m.movie_id}.parquet")
        d = d.sort_values(["track_id", "frame"], kind="stable")
        tr = d.track_id.to_numpy(); fr = d.frame.to_numpy()
        bo = d.bonds.to_numpy(); x = d.x_um.to_numpy(np.float64); y = d.y_um.to_numpy(np.float64)
        msd = {k: {} for k in range(1, KMAX + 1)}
        for L in LAGS:
            kk, dr2 = pares(tr, fr, bo, x, y, L)
            for k in range(1, KMAX + 1):
                s = dr2[kk == k]
                if len(s) >= 200:
                    msd[k][L] = (s.mean(), len(s))
        fila = {"pelicula": m.movie_id, "cond": m.condition_id}
        for k in range(1, KMAX + 1):
            pts = msd[k]
            if len(pts) < 3:
                continue
            L = np.array(sorted(pts)); yv = np.array([pts[i][0] for i in L])
            A = np.c_[L * m.dt_s, np.ones(len(L))]
            (pend, inter), *_ = np.linalg.lstsq(A, yv, rcond=None)
            D = pend / 4
            fila[f"D{k}"] = D
            fila[f"kD{k}"] = k * D
            fila[f"int{k}"] = inter
            fila[f"n{k}"] = pts[1][1] if 1 in pts else 0
            filas.append(dict(pelicula=m.movie_id, k=k, D=D, kD=k * D, intercepto=inter,
                              n_pares_lag1=pts[1][1] if 1 in pts else 0))
        resumen.append(fila)

    df = pd.DataFrame(filas)
    print("k * D(k) with the true bonds   (constant <=> the D_anchor/k law holds)")
    print(df.pivot(index="pelicula", columns="k", values="kD").round(3).to_string())
    print("\nD(k)")
    print(df.pivot(index="pelicula", columns="k", values="D").round(4).to_string())
    print("\nMSD intercept (um^2): the 'noise floor' absorbed by `off`")
    print(df.pivot(index="pelicula", columns="k", values="intercepto").round(5).to_string())

    print("\nrise of k*D from k=1 to k=6 (fold):")
    for p, g in df.groupby("pelicula"):
        g = g.set_index("k")
        if 1 in g.index and 6 in g.index:
            print(f"  {p}: {g.kD[6] / g.kD[1]:.3f}")

    # ---- hypothesis: 1/D(k) = k/D_anchor + c  ----
    print("\nfit 1/D(k) = k/D_anchor + c   (constant friction in series)")
    for p, g in df.groupby("pelicula"):
        g = g[g.k <= 5]
        A = np.c_[g.k.to_numpy(float), np.ones(len(g))]
        (a, c), *_ = np.linalg.lstsq(A, 1 / g.D.to_numpy(), rcond=None)
        pred = 1 / (a * g.k.to_numpy() + c)
        r = np.abs(pred / g.D.to_numpy() - 1).max()
        print(f"  {p}: D_anchor = 1/a = {1/a:.4f}   c = {c:.4f}   worst deviation {100*r:.1f} %")

    df.to_csv(Path(__file__).resolve().parent / "verificar_difusion.csv", index=False)


if __name__ == "__main__":
    if not DATOS.is_dir():
        sys.exit("set P1_DATOS to the public/ folder of the challenge")
    main()
