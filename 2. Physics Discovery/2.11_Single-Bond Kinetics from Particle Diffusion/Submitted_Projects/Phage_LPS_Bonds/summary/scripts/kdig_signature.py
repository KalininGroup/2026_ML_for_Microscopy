# -*- coding: utf-8 -*-
"""Looks in the data for the signature of kdig, the only thing the HMM cannot separate from koff.

Idea: koff releases the LPS intact, kdig consumes it. Only kdig uses up the LPS of the
surface, so only kdig makes c(t) drop during the movie. If c(t) drops:
  * the bond formation rate per free site, kon*c(t), decays with time;
  * fewer new particles land as the movie goes on;
  * the LOSS rate per bond, koff + kdig, does NOT depend on c: it must stay flat
    (control: if it also decays, what we see is an artifact, not depletion).

Measured in time windows, using the v2 bonds (never the `bonds` column):
    kon_c(w)  = (ups in w) / (sum of (N - k) dt in w)
    perdida(w)= (downs + exits in w) / (sum of k dt in w)
    aterrizajes(w) = tracks that start in w / label_fraction

The decisive test is C04, C09 and C12: in conditions.csv they are IDENTICAL (9NA, N = 6,
same concentrations, dt and noise). If C04 and C12 do not digest and C09 does, the signature
must separate them. If it does not, the data hold no information on kdig and
a more complex method (SBI) would not find it either.

    python3 -I analisis/huella_kdig.py [--procs 14] [--salida analisis/]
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
BASE = AQUI.parent
DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "datos")))
NV = 6                      # time windows per movie
T_TRANSITORIO = 600.0       # s dropped when measuring the decay (initial equilibration)


def una(arg):
    """Measures one movie. Returns one row per window."""
    conj, mid, N, dt, nf, lab = arg
    tr = pd.read_parquet(DATOS / conj / "tracks" / f"{mid}.parquet",
                         columns=["track_id", "frame"])
    b = pd.read_parquet(BASE / "salidas" / "v2" / conj / "bonds" / f"{mid}.parquet")
    d = tr.join(b.set_index(["track_id", "frame"]), on=["track_id", "frame"])
    d = d.sort_values(["track_id", "frame"], kind="stable")
    k = d.mediana.to_numpy().astype(np.int16)
    fr = d.frame.to_numpy()
    tid = d.track_id.to_numpy()

    mismo = tid[1:] == tid[:-1]
    seguido = mismo & (fr[1:] - fr[:-1] == 1)          # only 1-frame steps
    dk = np.where(seguido, k[1:].astype(np.int32) - k[:-1], 0)
    w_paso = np.minimum((fr[:-1] * dt / (nf * dt / NV)).astype(int), NV - 1)

    ultimo = np.r_[~mismo, True]                        # last row of each track
    primero = np.r_[True, ~mismo]
    se_fue = ultimo & (fr < nf - 10)                    # ends before the end: it left
    w_fin = np.minimum((fr * dt / (nf * dt / NV)).astype(int), NV - 1)

    filas = []
    for w in range(NV):
        p = (w_paso == w) & seguido
        sitios = float(((N - k[:-1])[p]).sum() * dt)
        enlaces = float((k[:-1][p]).sum() * dt)
        subidas = float(np.maximum(dk[p], 0).sum())
        bajadas = float(np.maximum(-dk[p], 0).sum())
        salidas = float((se_fue & (w_fin == w)).sum())
        filas.append(dict(
            movie_id=mid, conjunto=conj, ventana=w, N=N, dt=dt,
            kon_c=subidas / sitios if sitios else np.nan,
            perdida=(bajadas + salidas) / enlaces if enlaces else np.nan,
            aterrizajes=float((primero & (w_fin == w)).sum()) / lab,
            k_medio=float(k[:-1][p].mean()) if p.any() else np.nan,
            vivas=float(p.sum()), pasos=int(p.sum())))
    return filas


def caida(g, col):
    """Slope of log(col) versus time, skipping the transient. In decades/hour."""
    g = g[g.t_centro >= T_TRANSITORIO]
    y = np.log10(g[col].to_numpy())
    x = g.t_centro.to_numpy() / 3600.0
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=min(14, os.cpu_count()))
    ap.add_argument("--salida", type=Path, default=AQUI)
    a = ap.parse_args()

    cond = pd.read_csv(DATOS / "conditions.csv").set_index("condition_id")
    tareas = []
    for conj in ("data", "examples_kinetics", "examples_bonds"):
        mv = pd.read_csv(DATOS / conj / "movies.csv")
        for m in mv.itertuples():
            N = int(cond.loc[m.condition_id, "max_multivalency"])
            tareas.append((conj, m.movie_id, N, float(m.dt_s), int(m.n_frames),
                           float(m.label_fraction)))
    print(f"{len(tareas)} movies, {a.procs} processes", flush=True)
    with ProcessPoolExecutor(a.procs) as ex:
        filas = [f for r in ex.map(una, tareas) for f in r]
    t = pd.DataFrame(filas)
    mv = pd.concat([pd.read_csv(DATOS / c / "movies.csv").assign(conjunto=c)
                    for c in ("data", "examples_kinetics", "examples_bonds")])
    t["condicion"] = t.movie_id.map(mv.set_index("movie_id").condition_id)
    t["t_centro"] = (t.ventana + 0.5) * t.dt * \
        t.movie_id.map(mv.set_index("movie_id").n_frames) / NV
    t.to_csv(a.salida / "huella_por_ventana.csv", index=False, float_format="%.6g")

    r = []
    for m, g in t.groupby("movie_id"):
        g = g.sort_values("ventana")
        r.append(dict(movie_id=m, conjunto=g.conjunto.iat[0], condicion=g.condicion.iat[0],
                      N=g.N.iat[0], dt=g.dt.iat[0],
                      pend_kon=caida(g, "kon_c"), pend_perdida=caida(g, "perdida"),
                      pend_aterrizajes=caida(g, "aterrizajes"),
                      kon_c_medio=float(g.kon_c.mean()), perdida_media=float(g.perdida.mean())))
    r = pd.DataFrame(r)
    r["lps"] = r.condicion.map(cond.rel_lps_conc)
    r["particulas"] = r.condicion.map(cond.rel_particle_conc)
    r.to_csv(a.salida / "huella_por_pelicula.csv", index=False, float_format="%.6g")

    print("\n== per condition (slopes in decades per hour; negative = decays)")
    cols = ["pend_kon", "pend_perdida", "pend_aterrizajes"]
    print(r[r.conjunto == "data"].groupby("condicion")[cols + ["kon_c_medio"]]
          .agg(["median", "std"]).round(3).to_string())

    print("\n== decisive test: C04 and C12 (we believe kdig = 0) versus C09 (identical in everything else)")
    sin = r[r.condicion.isin(["C04", "C12"]) & (r.conjunto == "data")]
    con = r[(r.condicion == "C09") & (r.conjunto == "data")]
    res = {}
    for c in cols:
        x, y = sin[c].dropna().to_numpy(), con[c].dropna().to_numpy()
        auc = float((x[:, None] > y[None, :]).mean() + 0.5 * (x[:, None] == y[None, :]).mean())
        sep = bool(x.min() > y.max() or x.max() < y.min())
        res[c] = dict(sin_dig_mediana=round(float(np.median(x)), 4),
                      con_dig_mediana=round(float(np.median(y)), 4),
                      sin_dig_rango=[round(float(x.min()), 4), round(float(x.max()), 4)],
                      con_dig_rango=[round(float(y.min()), 4), round(float(y.max()), 4)],
                      auc=round(auc, 3), separa_del_todo=sep, n=[len(x), len(y)])
        print(f"  {c}: no dig {res[c]['sin_dig_mediana']} {res[c]['sin_dig_rango']} | "
              f"with dig {res[c]['con_dig_mediana']} {res[c]['con_dig_rango']} | "
              f"AUC {auc:.3f} | fully separates: {sep}")

    print("\n== C15 (LPS x0.167) versus C13 (LPS x1), both with 6x particles")
    for c in ("C15", "C13"):
        q = r[(r.condicion == c) & (r.conjunto == "data")]
        print(f"  {c}: pend_kon {q.pend_kon.median():.3f}  pend_aterrizajes "
              f"{q.pend_aterrizajes.median():.3f}  mean kon_c {q.kon_c_medio.median():.5f}")

    print("\n== the 3 examples with true kdig")
    ver = pd.read_csv(DATOS / "examples_kinetics" / "kinetics.csv").set_index("movie_id")
    e = r[r.conjunto == "examples_kinetics"].set_index("movie_id")
    print(pd.concat([ver[["koff", "kdig"]], e[cols + ["condicion"]]], axis=1).round(4).to_string())

    json.dump(dict(prueba_C04_C12_vs_C09=res, ventanas=NV, transitorio_s=T_TRANSITORIO),
              open(a.salida / "huella_kdig.json", "w"), indent=1)
    print("\nwritten to", a.salida)


if __name__ == "__main__":
    main()
