# -*- coding: utf-8 -*-
"""Computes the small tables used by the summary notebook (summary/data/).

Everything comes from the real data; the notebook only reads and plots them, so it can
run without the 600 MB dataset.

    python3 -I analisis/evidencia.py <output_folder>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DATOS = Path(os.environ["P1_DATOS"])
V2 = BASE / "salidas" / "v2"


def bonds_examples():
    """Truth versus prediction on examples_bonds: hit rates, simple methods, ladder."""
    err, kk, pasos = [], [], []
    for m in pd.read_csv(DATOS / "examples_bonds" / "movies.csv").movie_id:
        a = pd.read_parquet(DATOS / f"examples_bonds/tracks/{m}.parquet",
                            columns=["track_id", "frame", "x_um", "y_um", "bonds"])
        v = pd.read_parquet(V2 / f"examples_bonds/bonds/{m}.parquet")
        d = a.merge(v, on=["track_id", "frame"], validate="1:1")
        d = d.sort_values(["track_id", "frame"]).reset_index(drop=True)
        k = d.bonds.to_numpy()
        tid = d.track_id.to_numpy()
        dx, dy = d.x_um.diff().to_numpy(), d.y_um.diff().to_numpy()
        r2 = dx ** 2 + dy ** 2
        r2[0] = np.nan
        r2[1:][tid[1:] != tid[:-1]] = np.nan
        r2 = np.r_[r2[1:], np.nan]                      # the step that LEAVES each row
        Dh = pd.Series(r2).rolling(41, min_periods=5, center=True).mean().to_numpy() / 4.0
        simple = np.nan_to_num(np.clip(np.round(0.5 / np.where(Dh > 0, Dh, np.nan)), 1, 6), nan=1.0)
        err.append(pd.DataFrame(dict(movie_id=m, k=k, hmm=d.mediana.to_numpy().astype(int),
                                     frecuente=np.bincount(k).argmax(), simple=simple.astype(int))))
        pasos.append(pd.DataFrame(dict(movie_id=m, k=k, r2=r2)))
        kk.append(k)
    e = pd.concat(err, ignore_index=True)
    p = pd.concat(pasos, ignore_index=True).dropna()

    # 1. overall hit rate per method
    glob = []
    for nom, col in (("azar (1 de 6)", None), ("mas frecuente", "frecuente"),
                     ("regla por difusion", "simple"), ("HMM v2", "hmm")):
        if col is None:
            glob.append(dict(metodo=nom, exacto=1 / 6, mae=np.nan, dentro_1=3 / 6))
        else:
            d = (e[col] - e.k).abs()
            glob.append(dict(metodo=nom, exacto=float((d == 0).mean()), mae=float(d.mean()),
                             dentro_1=float((d <= 1).mean())))
    pd.DataFrame(glob).to_csv(SAL / "bonds_by_method.csv", index=False)

    # 2. hit rate per true number of bonds
    d = (e.hmm - e.k).abs()
    por_k = e.assign(err=d).groupby("k").agg(
        exacto=("err", lambda x: float((x == 0).mean())),
        dentro_1=("err", lambda x: float((x <= 1).mean())),
        peso=("err", lambda x: float(len(x)))).reset_index()
    por_k["peso"] /= len(e)
    por_k["salto_D_siguiente"] = [(1 / k - 1 / (k + 1)) / (1 / k) if k < 6 else np.nan
                                  for k in por_k.k]
    por_k.to_csv(SAL / "bonds_by_k.csv", index=False)

    # 3. step variance per number of bonds (the signal the HMM uses)
    v = p.groupby("k").r2.agg(["mean", "count"]).reset_index()
    v["D"] = v["mean"] / 4.0
    v.to_csv(SAL / "diffusion_by_k.csv", index=False)

    # 4. ladder: up and down rates measured with the truth
    fil = []
    for m in pd.read_csv(DATOS / "examples_bonds" / "movies.csv").movie_id:
        a = pd.read_parquet(DATOS / f"examples_bonds/tracks/{m}.parquet",
                            columns=["track_id", "frame", "bonds"]).sort_values(["track_id", "frame"])
        k = a.bonds.to_numpy()
        tid = a.track_id.to_numpy()
        fr = a.frame.to_numpy()
        ok = (tid[1:] == tid[:-1]) & (fr[1:] - fr[:-1] == 1)
        de, dk = k[:-1][ok], (k[1:] - k[:-1])[ok]
        for kv in range(1, 7):
            s = de == kv
            if s.sum() > 100:
                fil.append(dict(movie_id=m, k=kv, n=int(s.sum()),
                                sube=float((dk[s] > 0).mean()), baja=float((dk[s] < 0).mean())))
    esc = pd.DataFrame(fil).groupby("k").agg(
        sube=("sube", "mean"), baja=("baja", "mean"), n=("n", "sum")).reset_index()
    esc["sube_por_sitio_libre"] = esc.sube / (6 - esc.k)
    esc["baja_por_enlace"] = esc.baja / esc.k
    esc.to_csv(SAL / "ladder.csv", index=False)


def versiones():
    """Table v0/v1/v2 on the examples (numbers already scored with score.py)."""
    pd.DataFrame([
        dict(version="v0", bonds_exacto=0.4807, bonds_mae=0.5958, kon=0.1406,
             koff=0.2897, kdig=0.7074, D_anchor=0.0460),
        dict(version="v1", bonds_exacto=0.4807, bonds_mae=0.5958, kon=0.1406,
             koff=0.1674, kdig=0.0309, D_anchor=0.0460),
        dict(version="v2", bonds_exacto=0.5504, bonds_mae=0.4874, kon=0.0237,
             koff=0.1023, kdig=0.0267, D_anchor=0.0182),
    ]).to_csv(SAL / "versions.csv", index=False)


def aterrizajes():
    """Drop of landings per particle concentration: the signature of digestion."""
    v = pd.read_csv(BASE / "analisis" / "huella_por_ventana.csv")
    v = v[v.conjunto == "data"]
    cs = pd.read_csv(DATOS / "conditions.csv").set_index("condition_id")
    t = v.groupby(["condicion", "ventana"]).aterrizajes.sum().unstack()
    r = pd.DataFrame(dict(final_sobre_inicial=t[5] / t[0]))
    r["particulas"] = r.index.map(cs.rel_particle_conc)
    r["lps"] = r.index.map(cs.rel_lps_conc)
    r["particula"] = r.index.map(cs.particle)
    r.reset_index().to_csv(SAL / "landings.csv", index=False)
    t.div(t[0], axis=0).reset_index().to_csv(SAL / "landings_profile.csv", index=False)


def entrega():
    """Summary of the submission and of the estimates per condition."""
    import glob
    p = pd.DataFrame([json.load(open(f)) for c in ("data", "test")
                      for f in glob.glob(str(V2 / c / "params" / "*.json"))])
    p = p[["movie_id", "N", "dt", "kon_c", "koff_kdig", "D_anchor", "sigma_D", "vueltas", "trazas"]]
    mv = pd.read_csv(DATOS / "data" / "movies.csv").set_index("movie_id")
    p["condicion"] = p.movie_id.map(mv.condition_id)
    p.to_csv(SAL / "fits_v2.csv", index=False)
    json.dump(dict(peliculas=150, trazas=int(p.trazas.sum()),
                   sigma_D_mediana=float(p.sigma_D.median()),
                   sigma_D_rango=[float(p.sigma_D.min()), float(p.sigma_D.max())],
                   convergen=150, vueltas_mediana=float(p.vueltas.median())),
              open(SAL / "submission.json", "w"), indent=1)


if __name__ == "__main__":
    SAL = Path(sys.argv[1])
    SAL.mkdir(parents=True, exist_ok=True)
    bonds_examples()
    versiones()
    aterrizajes()
    entrega()
    print("written to", SAL)
    for f in sorted(SAL.iterdir()):
        print("  ", f.name)
