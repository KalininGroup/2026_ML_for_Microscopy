"""Model-free mobility statistics per movie (used to flag N = 18 test movies).

Windowed diffusion coefficient: mean squared lag-1 step over 30-frame windows of each track,
per frame time. Statistic: ratio of the 2nd to the 98th percentile of windowed D (dynamic range
of mobility). Writes results/mobility_stats.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
DATA = DATA_ROOT
W = 30

rows = []
cond = pd.read_csv(DATA / "conditions.csv")
for s in ("examples_bonds", "examples_kinetics", "data", "test"):
    mv = pd.read_csv(DATA / s / "movies.csv")
    for r in mv.itertuples():
        d = pd.read_parquet(DATA / s / "tracks" / f"{r.movie_id}.parquet").sort_values(["track_id", "frame"])
        x, y, fr, t = (d[c].to_numpy() for c in ("x_um", "y_um", "frame", "track_id"))
        ok = (t[1:] == t[:-1]) & (fr[1:] - fr[:-1] == 1)
        r2 = ((x[1:] - x[:-1]) ** 2 + (y[1:] - y[:-1]) ** 2)
        tt = t[:-1][ok]
        df = pd.DataFrame(dict(t=tt, r2=r2[ok]))
        df["w"] = df.groupby("t").cumcount() // W
        g = df.groupby(["t", "w"]).r2.agg(["mean", "count"])
        Dw = g["mean"][g["count"] == W].to_numpy() / 4 / r.dt_s
        q = np.quantile(Dw, [0.02, 0.5, 0.98])
        rows.append(dict(set=s, movie_id=r.movie_id, condition_id=getattr(r, "condition_id", ""),
                         dt_s=r.dt_s, D_q02=q[0], D_q50=q[1], D_q98=q[2], range_02_98=q[0] / q[2],
                         n_windows=len(Dw)))
out = pd.DataFrame(rows).merge(cond[["condition_id", "particle", "max_multivalency"]], on="condition_id", how="left")
out.to_csv(ROOT / "results" / "mobility_stats.csv", index=False)
print(out.groupby(["set", "max_multivalency"], dropna=False).range_02_98.describe())
print(out[out.set == "test"].sort_values("range_02_98").head(20).to_string())
