"""Spectroscopy statistics for every movie: raw lambda (whole movie and 3 time windows) and the
landing-rate drift (track starts per window, label-fraction independent ratio).

Depletion clock: digestion lowers c(t), so kon c(t) (-> lambda(t)) and the landing rate should
fall over the movie when kdig > 0. Drift significance: Poisson test of starts in the last vs first
third (z score). Writes results/fcs_movies.csv.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fcs import movie_lambda  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
RES = ROOT / "results"
DATA = DATA_ROOT


def run(a):
    s, r = a
    df = pd.read_parquet(DATA / s / "tracks" / f"{r['movie_id']}.parquet")
    o, _ = movie_lambda(df, r["dt_s"], windows=3, n_frames=r["n_frames"])
    st = df.groupby("track_id").frame.min()
    st = st[st > 0]
    edges = np.linspace(0, r["n_frames"], 4)
    cnt = np.histogram(st, edges)[0]
    z = (cnt[2] - cnt[0]) / np.sqrt(max(cnt[2] + cnt[0], 1))
    return dict(set=s, movie_id=r["movie_id"], **o, land_w0=cnt[0], land_w1=cnt[1], land_w2=cnt[2],
                land_ratio_w2_w0=cnt[2] / max(cnt[0], 1), land_drift_z=z,
                lam_ratio_w2_w0=o["lam_raw_w2"] / o["lam_raw_w0"])


if __name__ == "__main__":
    jobs = []
    for s in ("examples_bonds", "examples_kinetics", "data", "test"):
        for r in pd.read_csv(DATA / s / "movies.csv").to_dict("records"):
            jobs.append((s, r))
    with Pool(8) as pool:
        out = pd.DataFrame(pool.map(run, jobs))
    out.to_csv(RES / "fcs_movies.csv", index=False)
    print(out[out.set.str.startswith("ex")].round(4).to_string())
