"""Calibrate the spectroscopy estimator on simulations with known rates, then validate it on the
organisers' examples_kinetics movies.

    python -I fcs_calibrate.py [--n 40] [--procs 8]

Calibration: log(lam_raw) = a + b log(lam_true) + c p_true, least squares over simulated movies
(lam_true = kon <c> + gamma, p_true = kon <c> / lam_true). Inversion uses p from the mean bond number.
Writes results/fcs_sim.csv, results/fcs_calibration.json, results/fcs_examples_kinetics.csv,
results/fcs_acf_examples.csv (ACF curves for the slide).
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fcs import acf, fit_lambda, movie_lambda, occupancy, track_arrays  # noqa: E402
from simulate import simulate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
RES = ROOT / "results"
DATA = DATA_ROOT


def draw(i):
    r = np.random.default_rng(5000 + i)
    N = 18 if i % 5 == 4 else 6
    return dict(N=N, D1=r.uniform(0.3, 0.7), alpha=r.uniform(0.75, 0.9),
                kon=10 ** r.uniform(np.log10(0.004), np.log10(0.025)) * (6 / N) ** 0.5,
                gamma=10 ** r.uniform(np.log10(0.002), np.log10(0.02)),
                c_end=r.choice([1.0, 0.85, 0.7]), land_rate=r.uniform(0.08, 0.2), d_scatter=0.13)


def run(i):
    p = draw(i)
    df = simulate(np.random.default_rng(i), **p)
    o, _ = movie_lambda(df)
    kc = p["kon"] * (1 + p["c_end"]) / 2
    lam_true = kc + p["gamma"]
    mean_n = df.bonds.mean()
    return dict(i=i, **p, kon_c=kc, lam_true=lam_true, p_true=kc / lam_true, mean_n_true=mean_n,
                p_from_mean_n=occupancy(mean_n, p["N"]), **o)


def invert(lam_raw, p, cal):
    return float(np.exp((np.log(lam_raw) - cal["a"] - cal["c"] * p) / cal["b"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    with Pool(a.procs) as pool:
        S = pd.DataFrame(pool.map(run, range(a.n)))
    S.to_csv(RES / "fcs_sim.csv", index=False)
    X = np.c_[np.ones(len(S)), np.log(S.lam_true), S.p_true]
    coef, *_ = np.linalg.lstsq(X, np.log(S.lam_raw), rcond=None)
    resid = np.log(S.lam_raw) - X @ coef
    cal = dict(a=coef[0], b=coef[1], c=coef[2], resid_sd_log=float(resid.std()), n_sim=len(S),
               median_raw_over_true=float(np.median(S.lam_raw / S.lam_true)))
    # leave-one-out error of the inverted lambda on the simulations
    loo = []
    for k in range(len(S)):
        m = np.arange(len(S)) != k
        ck, *_ = np.linalg.lstsq(X[m], np.log(S.lam_raw[m]), rcond=None)
        cc = dict(a=ck[0], b=ck[1], c=ck[2])
        loo.append(invert(S.lam_raw[k], S.p_from_mean_n[k], cc) / S.lam_true[k])
    S["lam_cal_loo_ratio"] = loo
    cal["loo_median_abs_log10_err"] = float(np.median(np.abs(np.log10(loo))))
    cal["loo_max_abs_log10_err"] = float(np.max(np.abs(np.log10(loo))))
    S.to_csv(RES / "fcs_sim.csv", index=False)
    (RES / "fcs_calibration.json").write_text(json.dumps(cal, indent=1))
    print(json.dumps(cal, indent=1))

    # validation on the organisers' kinetics examples (p from the HMM posterior-mean bond number)
    kin = pd.read_csv(DATA / "examples_kinetics/kinetics.csv")
    rows, curves = [], []
    for r in kin.itertuples():
        df = pd.read_parquet(DATA / "examples_kinetics/tracks" / f"{r.movie_id}.parquet")
        o, c = movie_lambda(df, 1.0, windows=3, n_frames=3600)
        b = pd.read_parquet(RES / "bonds" / f"{r.movie_id}_N6.parquet")
        p = occupancy(b.bonds_mean.mean(), 6)
        lam = invert(o["lam_raw"], p, cal)
        lam_true = r.kon + r.koff + r.kdig
        rows.append(dict(movie_id=r.movie_id, kon_true=r.kon, koff_true=r.koff, kdig_true=r.kdig,
                         lam_true=lam_true, lam_raw=o["lam_raw"], lam_cal=lam, p_hmm_mean_n=p,
                         kon_fcs=lam * p, loss_fcs=lam * (1 - p), loss_true=r.koff + r.kdig,
                         **{k: v for k, v in o.items() if k.startswith("lam_raw_w")}))
        _, _, pp = fit_lambda(c)
        for t in range(0, 301):
            curves.append(dict(movie_id=r.movie_id, lag=t, acf=c[t], fit=pp[0] * np.exp(-pp[1] * t) + pp[2]))
    E = pd.DataFrame(rows)
    for k in ("lam", "kon", "loss"):
        tcol = "lam_true" if k == "lam" else f"{k}_true"
        fcol = "lam_cal" if k == "lam" else f"{k}_fcs"
        E[f"{k}_ratio"] = E[fcol] / E[tcol]
    E.to_csv(RES / "fcs_examples_kinetics.csv", index=False)
    pd.DataFrame(curves).to_csv(RES / "fcs_acf_examples.csv", index=False)
    print(E.round(4).to_string())
