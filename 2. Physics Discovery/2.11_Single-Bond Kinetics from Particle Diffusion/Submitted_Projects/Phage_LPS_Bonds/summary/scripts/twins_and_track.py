# -*- coding: utf-8 -*-
"""Two things for the notebook:

1. CEILING with the parameters of EACH example movie. Simulates movies with the challenge
   model using the v2 fit of 8PXAOX, 9HV39E and BWPU3Z (same N, dt, number and length
   of tracks) and fits them exactly like the real data. It is the best reachable hit rate
   when the model is exact by construction: the ceiling to compare the 55 % with.

2. An example TRACK: true bonds versus inferred bonds, with the step size.

    python3 -I analisis/techo_y_traza.py <output_folder>
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DATOS = Path(os.environ["P1_DATOS"])
sys.path.insert(0, str(BASE / "v2"))
import hmm_v2 as M  # noqa: E402


def simular(N, dt, kon, suma, D, off, sD, ntr, nf, dur, seed):
    """Same dynamics as the problem statement: birth-death + diffusion D*e/k."""
    g = np.random.default_rng(seed)
    filas = []
    for tr in range(ntr):
        f = int(g.integers(0, max(nf - 20, 1)))
        k = 1
        e = np.exp(sD * g.normal())
        t = 0.0
        ks, fr = [], []
        sig = g.exponential(1 / (kon * (N - k) + suma * k))
        while f < nf and k > 0:
            ks.append(k); fr.append(f); f += 1; t += dt
            while k > 0 and sig < t:
                sube = g.random() < kon * (N - k) / (kon * (N - k) + suma * k)
                k += 1 if sube else -1
                if k:
                    sig += g.exponential(1 / (kon * (N - k) + suma * k))
        if len(ks) < 3:
            continue
        ks = np.array(ks)
        s = np.sqrt(2 * D * e * dt / ks + off)
        xy = np.cumsum(np.r_[[[0, 0]], s[:-1, None] * g.normal(size=(len(ks) - 1, 2))], 0)
        filas.append(pd.DataFrame(dict(track_id=tr, frame=np.array(fr),
                                       x_um=xy[:, 0], y_um=xy[:, 1], bonds=ks)))
    return pd.concat(filas, ignore_index=True)


def techo_una(a):
    mid, tmp = a
    p = json.loads((BASE / f"salidas/v2/examples_bonds/params/{mid}.json").read_text())
    mv = pd.read_csv(DATOS / "examples_bonds" / "movies.csv").set_index("movie_id").loc[mid]
    real = pd.read_parquet(DATOS / f"examples_bonds/tracks/{mid}.parquet", columns=["track_id"])
    ntr = real.track_id.nunique()
    df = simular(p["N"], p["dt"], p["kon_c"], p["koff_kdig"], p["D_anchor"], p["off"],
                 p["sigma_D"], ntr, int(mv.n_frames), None, seed=abs(hash(mid)) % 2**31)
    ruta = Path(tmp) / f"{mid}_sim.parquet"
    df.to_parquet(ruta, index=False)
    r = M.procesar(ruta, p["N"], p["dt"], int(mv.n_frames), Path(tmp) / "out", movie_id=mid + "_sim")
    b = pd.read_parquet(Path(tmp) / "out/bonds" / f"{mid}_sim.parquet")
    e = np.abs(b.mediana.to_numpy().astype(int) - df.bonds.to_numpy())
    return dict(movie_id=mid, trazas=ntr, posiciones=len(df),
                exacto=float((e == 0).mean()), dentro_1=float((e <= 1).mean()),
                mae=float(e.mean()),
                kon_rel=p["kon_c"] / r["kon_c"], D_rel=p["D_anchor"] / r["D_anchor"])


def traza_ejemplo(mid="9HV39E", minimo=400):
    """One long track: true bonds, inferred bonds and the step size."""
    a = pd.read_parquet(DATOS / f"examples_bonds/tracks/{mid}.parquet",
                        columns=["track_id", "frame", "x_um", "y_um", "bonds"])
    v = pd.read_parquet(BASE / f"salidas/v2/examples_bonds/bonds/{mid}.parquet")
    d = a.merge(v, on=["track_id", "frame"], validate="1:1")
    n = d.groupby("track_id").size()
    cam = d[d.track_id.isin(n[n > minimo].index)]
    # the most illustrative: the one that visits the most distinct states
    var = cam.groupby("track_id").bonds.nunique().sort_values(ascending=False)
    tid = var.index[0]
    t = cam[cam.track_id == tid].sort_values("frame").reset_index(drop=True)
    paso = np.r_[np.nan, np.hypot(t.x_um.diff(), t.y_um.diff())[1:]]
    t = t.assign(paso=paso)
    return t[["frame", "x_um", "y_um", "bonds", "mediana", "paso"]].assign(movie_id=mid,
                                                                           track_id=tid)


if __name__ == "__main__":
    SAL = Path(sys.argv[1])
    SAL.mkdir(parents=True, exist_ok=True)
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "p1_techo"
    tmp.mkdir(parents=True, exist_ok=True)
    ids = list(pd.read_csv(DATOS / "examples_bonds" / "movies.csv").movie_id)
    with ProcessPoolExecutor(3) as ex:
        r = list(ex.map(techo_una, [(m, str(tmp)) for m in ids]))
    t = pd.DataFrame(r)
    t.to_csv(SAL / "twins.csv", index=False)
    print(t.round(4).to_string(index=False))
    print("Weighted CEILING: exact %.4f  within_1 %.4f  MAE %.4f" % (
        np.average(t.exacto, weights=t.posiciones),
        np.average(t.dentro_1, weights=t.posiciones),
        np.average(t.mae, weights=t.posiciones)))
    tz = traza_ejemplo()
    tz.to_csv(SAL / "example_track.csv", index=False)
    print("track:", tz.movie_id.iat[0], tz.track_id.iat[0], len(tz), "positions,",
          "hit rate %.3f" % (tz.bonds == tz.mediana).mean())
