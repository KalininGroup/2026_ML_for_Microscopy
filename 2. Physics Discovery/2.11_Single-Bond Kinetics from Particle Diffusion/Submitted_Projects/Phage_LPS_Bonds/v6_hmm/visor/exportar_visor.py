# -*- coding: utf-8 -*-
"""Exports movies to the format of the interactive viewer (visor_v6.html) with the best fit (v6).

  P1_DATOS=/path/public python3 -I v6_hmm/visor/exportar_visor.py \
      --v6 salidas/v6  [--peliculas 8PXAOX OJQYV0 ...] \
      [--max-trazas 400] [--salida v6_hmm/visor/datos] [--html v6_hmm/visor/visor_v6.html --demo 8PXAOX]

Each movie is written as a columnar JSON:
  meta    : id, set, condition, N, dt, n_frames, field, label_fraction, constants of the v6 fit
  columnas: track, frame, x, y, k (v6 bonds, posterior median) and, if present, kv (truth)
  trazas  : D scale of each track (from the v6 fit)
With --html the viewer is also written with an embedded demo movie.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parent.parent
DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "datos")))
CONJ = ["examples_bonds", "examples_kinetics", "data", "test"]
CLAVES = ("kon", "S", "D_anchor", "c", "off", "sigma_D", "c_fin")


def donde(movie_id):
    for c in CONJ:
        if (DATOS / c / "tracks" / f"{movie_id}.parquet").exists():
            return c
    raise FileNotFoundError(movie_id)


def exportar(movie_id, v6, v6het, max_trazas, semilla=0):
    conj = donde(movie_id)
    mv = pd.read_csv(DATOS / conj / "movies.csv").set_index("movie_id").loc[movie_id]
    cc = pd.read_csv(DATOS / "conditions.csv").set_index("condition_id")
    cond = mv.get("condition_id") if "condition_id" in mv else None
    campo = float(cc.loc[cond, "field_um"]) if isinstance(cond, str) else 100.0
    cols = ["track_id", "frame", "x_um", "y_um"]
    tr = pd.read_parquet(DATOS / conj / "tracks" / f"{movie_id}.parquet")
    tr = tr.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)
    b = pd.read_parquet(v6 / conj / "bonds" / f"{movie_id}.parquet")
    assert len(b) == len(tr) and (b.track_id.values == tr.track_id.values).all()
    tr["k"] = b.mediana.values.astype(int)
    esc = pd.read_parquet(v6 / conj / "escalas" / f"{movie_id}.parquet").set_index("track_id").escala
    ph = json.loads((v6het / conj / "params" / f"{movie_id}.json").read_text())
    pb = json.loads((v6 / conj / "params" / f"{movie_id}.json").read_text())
    ids = tr.track_id.unique()
    total_trazas = len(ids)
    if max_trazas and len(ids) > max_trazas:
        ids = np.sort(np.random.default_rng(semilla).choice(ids, max_trazas, replace=False))
        tr = tr[tr.track_id.isin(ids)].reset_index(drop=True)
    th1 = ph["modelos"]["M1"]["th"] if "M1" in ph["modelos"] else ph["modelos"]["M0"]["th"]
    S = th1["S"]
    par_csv = BASE / "v6_hmm" / "resultados" / f"params_{'test' if conj == 'test' else 'data'}.csv"
    entrega = None
    if par_csv.exists():
        q = pd.read_csv(par_csv).set_index("movie_id")
        if movie_id in q.index:
            entrega = {k: float(q.loc[movie_id, k]) for k in ("kon", "koff", "kdig", "D_anchor")}
    meta = dict(
        movie_id=movie_id, conjunto=conj, condicion=cond if isinstance(cond, str) else None,
        N=int(pb["N"]), dt=float(mv.dt_s), n_frames=int(mv.n_frames), campo_um=campo,
        label_fraction=float(mv.label_fraction), trazas_total=int(total_trazas), trazas=int(len(ids)),
        posiciones=int(len(tr)),
        ajuste=dict(kon=float(th1["kon"]), koff_kdig=float(S), D_anchor=float(ph["D_anchor"]),
                    c=float(ph["c"]), off=float(ph["off"]), sigma_D=float(ph["sigma_D"]),
                    c_fin=float(th1["c_fin"]), A_T=float(ph["A_T"]), elegido=ph["elegido"],
                    kon_sin_agotamiento=float(ph["kon_M0"]),
                    BIC_M0=float(ph["modelos"]["M0"]["BIC"]),
                    BIC_M1=float(ph["modelos"].get("M1", ph["modelos"]["M0"])["BIC"]),
                    D_anchor_enlaces=float(pb["D_anchor"]), c_enlaces=float(pb["c"]), off_enlaces=float(pb["off"])),
        entrega=entrega,
        fuente="v6: one fit per movie (--het --escalas-d 9) gives both the bonds and the constants")
    out = dict(formato="visor-v6/1", meta=meta,
               columnas=dict(track=tr.track_id.astype(int).tolist(), frame=tr.frame.astype(int).tolist(),
                             x=np.round(tr.x_um.values, 3).tolist(), y=np.round(tr.y_um.values, 3).tolist(),
                             k=tr.k.tolist()),
               trazas=dict(track=[int(i) for i in ids], escala=[round(float(esc.get(i, 1.0)), 3) for i in ids]))
    if "bonds" in tr.columns:
        out["columnas"]["kv"] = tr.bonds.astype(int).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6", type=Path, default=BASE / "salidas" / "v6")
    ap.add_argument("--v6het", type=Path, default=None, help="only if the constants come from another fit")
    ap.add_argument("--peliculas", nargs="*", default=["8PXAOX", "9HV39E", "OJQYV0", "SAUJ7P"])
    ap.add_argument("--max-trazas", type=int, default=400)
    ap.add_argument("--salida", type=Path, default=AQUI / "datos")
    ap.add_argument("--html", type=Path, default=None, help="writes the viewer with an embedded demo")
    ap.add_argument("--demo", default="8PXAOX")
    ap.add_argument("--demo-trazas", type=int, default=160)
    a = ap.parse_args()
    a.v6het = a.v6het or a.v6
    a.salida.mkdir(parents=True, exist_ok=True)
    for m in a.peliculas:
        o = exportar(m, a.v6, a.v6het, a.max_trazas)
        f = a.salida / f"{m}.json"
        f.write_text(json.dumps(o, separators=(",", ":")))
        print(f"{m}: {o['meta']['trazas']} tracks, {o['meta']['posiciones']} positions -> {f} "
              f"({f.stat().st_size / 1e6:.1f} MB)")
    if a.html:
        plantilla = (AQUI / "visor_plantilla.html").read_text(encoding="utf-8")
        demo = json.dumps(exportar(a.demo, a.v6, a.v6het, a.demo_trazas), separators=(",", ":"))
        demo = demo.replace("</", "<\\/")
        a.html.write_text(plantilla.replace("/*__DEMO__*/null", demo), encoding="utf-8")
        print(f"viewer -> {a.html} ({a.html.stat().st_size / 1e6:.1f} MB, demo {a.demo})")


if __name__ == "__main__":
    main()
