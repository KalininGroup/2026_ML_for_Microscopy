"""Stage 3 - hidden bond-state inference: baselines, standard HMM, physical CT-HMM.

    python scripts/run_stage3.py

For each labelled movie, every quantity that is learned from labels (delta of the mobility law, the
first-step D_1 calibration factor, baseline window sizes) is taken from the OTHER two movies only.
Kinetic/emission parameters of the HMMs are fitted unsupervised on the movie itself (EM).
Writes per-row predictions + posteriors to results/stage3/pred_<movie>.parquet for Stage 4.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin import baselines as bl
from phagekin import plotting
from phagekin.config import CAT, FIGURES, RESULTS, ROOT, TEXT2
from phagekin.hmm import CTParams, MovieData, decode_ct, fit_ct, fit_std
from phagekin.io import load_movies, load_tracks
from phagekin.msd import fit_mobility_pooled
from phagekin.simulate import SimParams, simulate_movie

plotting.setup()
import matplotlib.pyplot as plt  # noqa: E402

OUT = RESULTS / "stage3"; FIG = FIGURES / "stage3"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
N, DT, NBINS = 6, 1.0, 12
ks = np.arange(1, N + 1)

movies = load_movies("examples_bonds")
mids = movies["movie_id"].tolist()
s2 = json.load(open(RESULTS / "stage2" / "state_diffusion_cov.json"))
data = {m: MovieData(load_tracks("examples_bonds", m), DT, 3600, NBINS) for m in mids}
truth = {m: data[m].df["bonds"].to_numpy() for m in mids}


def true_D1(md):
    k = md.df["bonds"].to_numpy()
    prev = np.r_[0, k[:-1]]
    ok = (k == 1) & (prev == 1) & (md.dfi == 0)
    ok[md.starts] = False
    return md.dr2[ok].mean() / (4 * md.dt)


def acc(k, t):
    return float(np.mean(k == t)), float(np.mean(np.abs(k - t)))


rows, summary = [], []
for test in mids:
    train = [m for m in mids if m != test]
    t0 = time.time()
    # ---- hyper-parameters from training movies only
    pf = fit_mobility_pooled(ks.astype(float), [np.array(s2[m]["D"]) for m in train],
                             [np.array(s2[m]["cov"]) for m in train], "A/(k+d)")
    delta = pf["d"]
    calib = float(np.mean([bl.first_step_D1(data[m], calib=1.0) / true_D1(data[m]) for m in train]))

    def tune(fn, grid):
        best = None
        for g in grid:
            a_ = np.mean([acc(fn(data[m], bl.ladder(data[m], N, delta, calib)[0], g), truth[m])[0] for m in train])
            if best is None or a_ > best[1]:
                best = (g, a_)
        return best[0]
    w_roll = tune(lambda md, D, g: bl.rolling(md, D, w=g), [5, 11, 21, 41])
    w_med = tune(lambda md, D, g: bl.rolling(md, D, w=g[0], median=g[1]),
                 [(w, m_) for w in (5, 11, 21) for m_ in (5, 11, 21, 41)])
    md = data[test]
    D_lad, A0 = bl.ladder(md, N, delta, calib)
    pred = {"threshold": bl.threshold(md, D_lad),
            "rolling": bl.rolling(md, D_lad, w=w_roll),
            "rolling+median": bl.rolling(md, D_lad, w=w_med[0], median=w_med[1])}
    # ---- standard HMM (unsupervised)
    std = fit_std(md, N, var0=2 * D_lad * DT + 2e-3)
    pred["std-HMM (Viterbi)"] = std["k_vit"]; pred["std-HMM (MAP)"] = std["k_map"]
    # ---- physical CT-HMM, delta fixed from training movies
    p0 = CTParams(N=N, dt=DT, A=A0, delta=delta, sig2=1e-3, u=np.array([0.01]), kloss=0.01)
    pfix, hfix = fit_ct(md, p0, n_iter=60, tol=1e-8, fix_delta=True)
    rf = decode_ct(md, pfix)
    pred["CT-HMM (Viterbi)"] = rf["k_vit"]; pred["CT-HMM (MAP)"] = rf["k_map"]
    pred["CT-HMM (rounded mean)"] = np.rint(rf["k_mean"]).astype(int)
    # ---- CT-HMM with delta free
    pfr, hfr = fit_ct(md, pfix, n_iter=40, tol=1e-8, fix_delta=False)
    rr = decode_ct(md, pfr)
    pred["CT-HMM free-delta (MAP)"] = rr["k_map"]
    # ---- old pipeline (v6) reference
    old = pd.read_csv(ROOT / "validation_output" / "bonds" / f"{test}.csv")
    old = md.df[["track_id", "frame"]].merge(old, on=["track_id", "frame"], how="left")["bonds"].to_numpy()
    pred["old pipeline v6"] = old

    t = truth[test]
    for name, k in pred.items():
        a_, mae = acc(k, t)
        rows.append(dict(movie_id=test, method=name, exact_acc=a_, mae=mae))
    summary.append(dict(movie_id=test, delta_train=delta, calib_train=calib, w_roll=w_roll, w_med=str(w_med),
                        A_fix=pfix.A, sig_fix=np.sqrt(pfix.sig2), kon_fix=pfix.kon, kloss_fix=pfix.kloss,
                        ll_fix=hfix[-1]["ll"], E_fix=hfix[-1]["e"],
                        A_free=pfr.A, delta_free=pfr.delta, sig_free=np.sqrt(pfr.sig2), kon_free=pfr.kon,
                        kloss_free=pfr.kloss, ll_free=hfr[-1]["ll"],
                        std_var=np.round(std["var"], 4).tolist(), sec=time.time() - t0))
    out = md.df[["track_id", "frame", "t_s", "bonds"]].copy()
    for name, k in pred.items():
        out[name] = k
    for j in range(N):
        out[f"post_k{j+1}"] = rf["gamma"][:, j]
        out[f"stdpost_k{j+1}"] = std["gamma"][:, j]
    out["ct_k_mean"] = rf["k_mean"]
    out.to_parquet(OUT / f"pred_{test}.parquet", index=False)
    json.dump(dict(fixed=dict(A=pfix.A, delta=pfix.delta, sig2=pfix.sig2, u=pfix.u.tolist(), kloss=pfix.kloss),
                   free=dict(A=pfr.A, delta=pfr.delta, sig2=pfr.sig2, u=pfr.u.tolist(), kloss=pfr.kloss)),
              open(OUT / f"params_{test}.json", "w"))
    print(f"{test}: done in {time.time()-t0:.0f}s  delta_train={delta:.3f} calib={calib:.3f} "
          f"w_roll={w_roll} w_med={w_med}", flush=True)

res = pd.DataFrame(rows)
res.to_csv(OUT / "accuracy_by_method.csv", index=False)
summ = pd.DataFrame(summary)
summ.to_csv(OUT / "fit_summary.csv", index=False)

# ---------------------------------------------------------------- oracle ceiling on simulations + N=18 feasibility
sim_rows = []
for tag, sp in {"sim N=6 (C09-like)": SimParams(N=6, kon=0.0168, koff=0.0135, D_anchor=0.57, delta=0.24, sigma_loc=0.03,
                                                 arrival0=0.15, p_missing=0.03, het=0.2, seed=11),
                "sim N=18 (C01-like)": SimParams(N=18, kon=0.006, koff=0.01, D_anchor=0.57, delta=0.24, sigma_loc=0.03,
                                                  arrival0=0.12, p_missing=0.03, het=0.2, seed=12)}.items():
    sdf, _ = simulate_movie(sp)
    smd = MovieData(sdf, sp.dt, int(sp.movie_s / sp.dt), NBINS)
    kt = sdf["bonds"].to_numpy()
    ptrue = CTParams(N=sp.N, dt=sp.dt, A=sp.D_anchor, delta=sp.delta, sig2=sp.sigma_loc ** 2,
                     u=np.array([sp.kon]), kloss=sp.koff)
    t0 = time.time()
    ro = decode_ct(smd, ptrue)
    t_dec = time.time() - t0
    D_lad, A0 = bl.ladder(smd, sp.N, 0.24, 0.947)
    t0 = time.time()
    pf_, hf_ = fit_ct(smd, CTParams(N=sp.N, dt=sp.dt, A=A0, delta=0.24, sig2=1e-3, u=np.array([0.01]), kloss=0.01),
                      n_iter=40, tol=1e-7, fix_delta=True)
    t_fit = time.time() - t0
    re = decode_ct(smd, pf_)
    sim_rows.append(dict(sim=tag, rows=len(sdf), oracle_map_acc=acc(ro["k_map"], kt)[0], oracle_mae=acc(ro["k_map"], kt)[1],
                         em_map_acc=acc(re["k_map"], kt)[0], em_mae=acc(re["k_map"], kt)[1],
                         threshold_acc=acc(bl.threshold(smd, D_lad), kt)[0],
                         A_true=sp.D_anchor, A_hat=pf_.A, kon_true=sp.kon, kon_hat=pf_.kon,
                         kloss_true=sp.koff, kloss_hat=pf_.kloss, sig_hat=np.sqrt(pf_.sig2),
                         E_steps=hf_[-1]["e"], fit_sec=t_fit, decode_sec=t_dec))
    print(sim_rows[-1], flush=True)
sims = pd.DataFrame(sim_rows)
sims.to_csv(OUT / "simulation_checks.csv", index=False)

# ---------------------------------------------------------------- figures
order = ["threshold", "rolling", "rolling+median", "std-HMM (Viterbi)", "std-HMM (MAP)", "CT-HMM (Viterbi)",
         "CT-HMM (MAP)", "CT-HMM (rounded mean)", "CT-HMM free-delta (MAP)", "old pipeline v6"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for j, m in enumerate(mids):
    g = res[res["movie_id"] == m].set_index("method").loc[order]
    y = np.arange(len(order))
    axs[0].plot(g["exact_acc"], y + (j - 1) * 0.2, "o", color=CAT[j], ms=5, label=m)
    axs[1].plot(g["mae"], y + (j - 1) * 0.2, "o", color=CAT[j], ms=5)
for ax in axs:
    ax.set_yticks(np.arange(len(order))); ax.invert_yaxis()
axs[0].set_yticklabels(order); axs[1].set_yticklabels([])
axs[0].set_xlabel("frame-level exact accuracy"); axs[1].set_xlabel("mean |k_pred - k_true|")
axs[0].legend(fontsize=7); axs[0].set_title("Held-out labelled movies (hyper-parameters from the other two)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "s3_method_comparison.png"); plt.close(fig)

# representative trajectories with posterior uncertainty
fig, axs = plt.subplots(3, 1, figsize=(10, 7.5), sharex=False)
kc = plotting.k_cmap(N)
for ax, m in zip(axs, mids):
    pr = pd.read_parquet(OUT / f"pred_{m}.parquet")
    L = pr.groupby("track_id").size()
    tid = L[(L > 400) & (L < 900)].index[0]
    tr = pr[pr["track_id"] == tid]
    P = tr[[f"post_k{j+1}" for j in range(N)]].to_numpy().T
    ax.imshow(P, aspect="auto", origin="lower", extent=[tr["t_s"].min(), tr["t_s"].max(), 0.5, N + 0.5],
              cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.step(tr["t_s"], tr["bonds"], where="mid", color=CAT[1], lw=1.2, label="true k")
    ax.step(tr["t_s"], tr["CT-HMM (Viterbi)"], where="mid", color=CAT[7], lw=0.9, ls="--", label="CT-HMM Viterbi")
    ax.set_ylabel("k"); ax.set_title(f"{m} track {tid}: posterior P(k|data) (shading), truth and Viterbi", fontsize=9)
    ax.grid(False)
axs[0].legend(fontsize=7, loc="upper right"); axs[-1].set_xlabel("time (s)")
fig.tight_layout(); fig.savefig(FIG / "s3_example_posteriors.png"); plt.close(fig)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("\nAccuracy (held-out movie):\n", res.pivot(index="method", columns="movie_id", values="exact_acc").loc[order].round(4).to_string())
print("\nMAE:\n", res.pivot(index="method", columns="movie_id", values="mae").loc[order].round(4).to_string())
print("\nFit summary:\n", summ.round(5).T.to_string())
print("\nSimulation checks:\n", sims.round(4).T.to_string())
