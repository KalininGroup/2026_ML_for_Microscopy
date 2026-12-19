"""Stage 3b - CT-HMM with per-track mobility heterogeneity (s ~ learned weights on a grid).

    python scripts/run_stage3_het.py

Motivation (Stage 3 diagnostics): real labelled movies show persistent per-particle mobility scatter
(CV ~0.14, within-track correlation ~0.45), which biased the homogeneous CT-HMM rates low by 12-29 %
and created a spurious decline of kon*c(t). Adds the 'CT-HMM het' predictions to results/stage3.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin import baselines as bl
from phagekin.config import RESULTS
from phagekin.hmm import CTParams, CTTables, MAX_DF, MovieData, ct_expected_counts, decode_ct, fit_ct, fit_ct_fast
from phagekin.io import load_movies, load_tracks
from phagekin.simulate import SimParams, simulate_movie

OUT = RESULTS / "stage3"
N, DT, NB = 6, 1.0, 12
GRID = np.linspace(0.7, 1.3, 7)


def label_ct_mle(md):
    """Exact CT maximum likelihood of (u_b, kloss) from frame-sampled true labels."""
    k = md.df["bonds"].to_numpy()
    first = np.zeros(len(k), bool); first[md.starts] = True
    ok = ~first[1:]
    i, j = k[:-1][ok] - 1, k[1:][ok] - 1
    d, b = md.dfi[1:][ok], md.bin[1:][ok]
    p = CTParams(N=N, dt=DT, u=np.full(NB, 0.01), kloss=0.01)
    for _ in range(25):
        tab = CTTables(p, NB)
        W = np.zeros((MAX_DF, NB, N, N))
        np.add.at(W, (d, b, i, j), 1 / tab.P[d, b, i, j])
        ec = ct_expected_counts(p, W, NB)
        u_b = ec["up"] / ec["free_exp"]
        p = CTParams(N=N, dt=DT, u=np.full(NB, ec["up"].sum() / ec["free_exp"].sum()),
                     kloss=(ec["dn"] + (~md.censored).sum()) / ec["bond_exp"])
    return p.kon, p.kloss, u_b


def run(md, delta, calib, label):
    D_lad, A0 = bl.ladder(md, N, delta, calib)
    p0 = CTParams(N=N, dt=DT, A=A0, delta=delta, sig2=1e-3, u=np.array([0.01]), kloss=0.01,
                  s_grid=GRID, s_prior=np.full(len(GRID), 1 / len(GRID)))
    t0 = time.time()
    p, h = fit_ct_fast(md, p0, max_rows=150_000, tol=1e-8, fix_delta=True)
    r = decode_ct(md, p)
    pfree, hfree = fit_ct(md, p, n_iter=12, tol=1e-8, fix_delta=False)      # warm-started free-delta refit
    print(f"  {label}: {time.time()-t0:.0f}s, E-steps {len(h)}+{len(hfree)}", flush=True)
    return p, h, r, pfree


rows = []
# ---------------- simulation with D heterogeneity: does the het model remove the bias?
sp = SimParams(N=6, kon=0.0168, koff=0.0135, D_anchor=0.57, delta=0.24, sigma_loc=0.03, arrival0=0.15,
               p_missing=0.03, het=0.2, het_D=0.25, seed=21)
sdf, _ = simulate_movie(sp)
smd = MovieData(sdf, DT, 3600, NB)
kt = sdf["bonds"].to_numpy()
for lab, grid in [("homogeneous", None), ("het", GRID)]:
    D_lad, A0 = bl.ladder(smd, N, 0.24, 0.947)
    p0 = CTParams(N=N, dt=DT, A=A0, delta=0.24, sig2=1e-3, u=np.array([0.01]), kloss=0.01,
                  s_grid=grid, s_prior=None if grid is None else np.full(len(grid), 1 / len(grid)))
    p, h = fit_ct_fast(smd, p0, max_rows=150_000, tol=1e-8, fix_delta=True)
    r = decode_ct(smd, p)
    rows.append(dict(movie_id="SIM het_D=0.25", model=lab, acc=np.mean(r["k_map"] == kt),
                     mae=np.mean(np.abs(r["k_map"] - kt)), kon=p.kon, u_mean=p.u.mean(), kloss=p.kloss,
                     D_anchor=p.D_anchor, ref_kon=sp.kon, ref_kloss=sp.koff, ref_D=sp.D_anchor,
                     u_last_over_first=p.u[-3:].mean() / p.u[:3].mean(), ll=h[-1]["ll"]))
    print(rows[-1], flush=True)

# ---------------- real labelled movies (delta, calib from the other two movies, as in run_stage3)
summ = pd.read_csv(OUT / "fit_summary.csv").set_index("movie_id")
for m in load_movies("examples_bonds")["movie_id"]:
    md = MovieData(load_tracks("examples_bonds", m), DT, 3600, NB)
    kt = md.df["bonds"].to_numpy()
    kon_l, kloss_l, u_l = label_ct_mle(md)
    p, h, r, pfree = run(md, summ.loc[m, "delta_train"], summ.loc[m, "calib_train"], m)
    homo = json.load(open(OUT / f"params_{m}.json"))["fixed"]
    rows.append(dict(movie_id=m, model="het", acc=np.mean(r["k_map"] == kt), mae=np.mean(np.abs(r["k_map"] - kt)),
                     acc_mean=np.mean(np.rint(r["k_mean"]) == kt),
                     kon=p.kon, u_mean=p.u.mean(), kloss=p.kloss, D_anchor=p.D_anchor, A=p.A,
                     ref_kon=kon_l, ref_kloss=kloss_l, homo_kon=homo["u"][0], homo_kloss=homo["kloss"],
                     u_last_over_first=p.u[-3:].mean() / p.u[:3].mean(),
                     ref_u_last_over_first=u_l[-3:].mean() / u_l[:3].mean(),
                     homo_u_last_over_first=np.mean(homo["u"][-3:]) / np.mean(homo["u"][:3]),
                     s_prior=np.round(p.s_prior, 3).tolist(), sig=np.sqrt(p.sig2), ll=h[-1]["ll"],
                     delta_free=pfree.delta, D_anchor_free=pfree.D_anchor, kon_free=pfree.kon, kloss_free=pfree.kloss))
    print(rows[-1], flush=True)
    pr = pd.read_parquet(OUT / f"pred_{m}.parquet")
    pr["CT-HMM het (MAP)"] = r["k_map"]; pr["CT-HMM het (Viterbi)"] = r["k_vit"]
    pr["CT-HMM het (rounded mean)"] = np.rint(r["k_mean"]).astype(int)
    for j in range(N):
        pr[f"hetpost_k{j+1}"] = r["gamma"][:, j]
    pr.to_parquet(OUT / f"pred_{m}.parquet", index=False)
    json.dump(dict(A=p.A, delta=p.delta, sig2=p.sig2, u=p.u.tolist(), kloss=p.kloss, s_grid=GRID.tolist(),
                   s_prior=p.s_prior.tolist(), D_anchor=p.D_anchor), open(OUT / f"params_het_{m}.json", "w"))

res = pd.DataFrame(rows)
res.to_csv(OUT / "het_model_check.csv", index=False)
acc = pd.read_csv(OUT / "accuracy_by_method.csv")
acc = acc[~acc["method"].str.startswith("CT-HMM het")]
for m in load_movies("examples_bonds")["movie_id"]:
    pr = pd.read_parquet(OUT / f"pred_{m}.parquet")
    for meth in ["CT-HMM het (MAP)", "CT-HMM het (Viterbi)", "CT-HMM het (rounded mean)"]:
        acc = pd.concat([acc, pd.DataFrame([dict(movie_id=m, method=meth, exact_acc=np.mean(pr[meth] == pr["bonds"]),
                                                 mae=np.mean(np.abs(pr[meth] - pr["bonds"])))])])
acc.to_csv(OUT / "accuracy_by_method.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(res.round(4).T.to_string())
