"""Synthetic validation (final model: per-particle D scatter in the simulation, D-scale mixture in the fit): simulate movies with known bond traces and parameters, fit, compare.

    python -I validate_synthetic.py [--n 16] [--procs 16]

Writes results/synthetic_recovery.csv (one row per simulated movie: true and fitted parameters,
bond-trace scores, event precision/recall).
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bondhmm import Model, Movie  # noqa: E402
from metrics import score  # noqa: E402
from simulate import simulate  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"


def draw(i):
    r = np.random.default_rng(1000 + i)
    N = 6
    p = dict(N=N, D1=r.uniform(0.3, 0.8), alpha=r.uniform(0.5, 1.0),
             kon=10 ** r.uniform(np.log10(0.004), np.log10(0.02)) * (6 / N),
             gamma=10 ** r.uniform(np.log10(0.003), np.log10(0.02)),
             c_end=1.0 if i % 3 else 0.7, sigma=0.0 if i % 2 else 0.05,
             land_rate=r.uniform(0.08, 0.2), d_scatter=r.uniform(0.0, 0.2))
    return p


def run(i):
    p = draw(i)
    df = simulate(np.random.default_rng(i), **p)
    mv = Movie(df, 1.0, 3600)
    m = Model(p["N"], "alpha", hetero=True)
    f = m.fit(mv, max_steps=100_000)
    post, vit = m.decode(mv)
    b = mv.df.bonds.to_numpy()
    out = {f"true_{k}": v for k, v in p.items()}
    out["true_D_anchor"] = p["D1"] / p["alpha"]
    out.update(fit_D1=f["D1"], fit_alpha=f["alpha"], fit_D_anchor=f["D1"] / f["alpha"], fit_sh=f["sh"], fit_sigma=np.sqrt(f["sigma2"]), fit_kon=f["kon"],
               fit_gamma=f["gamma"], fit_c_end=f["c"][-1], fit_c_mean=float(np.mean(f["c"])),
               n_tracks=len(mv.tstart), n_pos=len(b))
    tid, fr = mv.df.track_id.to_numpy(), mv.frame
    for name, pred in (("mpm", post.argmax(1) + 1), ("vit", vit)):
        for k, v in score(tid, fr, b, pred).items():
            out[f"{name}_{k}"] = v
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    with Pool(a.procs) as pool:
        rows = pool.map(run, range(a.n))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "synthetic_recovery.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(d.round(4))
