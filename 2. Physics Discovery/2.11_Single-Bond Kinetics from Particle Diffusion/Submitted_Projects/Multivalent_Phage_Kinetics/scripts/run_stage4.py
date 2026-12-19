"""Stage 4 - model evaluation.

    python scripts/run_stage4.py [A] [B] [C]      (default: all parts)

A  leave-one-movie-out evaluation on the three bond-labelled movies (predictions from Stage 3/3b):
   exact accuracy, MAE, per-state P/R/F1, confusion matrices, gain/loss event P/R/F1 and time error,
   NLL, Brier, calibration; stratified by track length, movie time and true k.
B  parameter-level validation on the three movies with known kinetics (examples_kinetics):
   D_anchor, kon (early bins) and kloss = koff + kdig from the heterogeneous CT-HMM vs truth.
C  regimes not covered by labels (simulated truth): dt = 0.2 s, dt = 5 s, high localisation noise,
   N = 18, plus the dt = 1 s / N = 6 reference; all methods compared.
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
from phagekin.config import CAT, FIGURES, RESULTS, TEXT2
from phagekin.hmm import CTParams, MovieData, decode_ct, fit_ct_fast, fit_std
from phagekin.io import load_kinetics_truth, load_movies, load_tracks
from phagekin.metrics import event_metrics, hard_metrics, prob_metrics
from phagekin.simulate import SimParams, simulate_movie

plotting.setup()
import matplotlib.pyplot as plt  # noqa: E402

parts = set(sys.argv[1:]) or {"A", "B", "C"}
OUT = RESULTS / "stage4"; FIG = FIGURES / "stage4"; S3 = RESULTS / "stage3"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
GRID = np.linspace(0.7, 1.3, 7)
DELTA = 0.239                                  # Stage-2 pooled additive-friction parameter

METHODS = {  # name in pred file -> posterior column prefix (None = hard labels only)
    "threshold": None, "rolling": None, "rolling+median": None,
    "std-HMM (MAP)": "stdpost_k", "std-HMM (Viterbi)": None,
    "CT-HMM (MAP)": "post_k", "CT-HMM (Viterbi)": None,
    "CT-HMM het (MAP)": "hetpost_k", "CT-HMM het (Viterbi)": None,
    "old pipeline v6": None,
}


def ct_het_params(md, N, dt, A0, delta=DELTA, grid=GRID):
    return CTParams(N=N, dt=dt, A=A0, delta=delta, sig2=1e-3, u=np.array([0.01]), kloss=0.01,
                    s_grid=grid, s_prior=np.full(len(grid), 1 / len(grid)))


# =============================================================================================== A
if "A" in parts:
    N = 6
    mids = load_movies("examples_bonds")["movie_id"].tolist()
    rows, strata, cms, rels = [], [], {}, {}
    pooled = []
    for m in mids:
        pr = pd.read_parquet(S3 / f"pred_{m}.parquet")
        pr["movie_id"] = m
        L = pr.groupby("track_id")["frame"].transform("size")
        pr["len_bin"] = pd.cut(L, [0, 50, 200, 1000, 10 ** 6], labels=["<50", "50-200", "200-1000", ">1000"])
        pr["time_bin"] = pd.cut(pr["t_s"], [-1, 1200, 2400, 3600], labels=["0-20 min", "20-40 min", "40-60 min"])
        pooled.append(pr)
        for meth, pref in METHODS.items():
            if meth not in pr:
                continue
            hm = hard_metrics(pr[meth].to_numpy(), pr["bonds"].to_numpy(), N)
            ev = event_metrics(pr["track_id"].to_numpy(), pr["frame"].to_numpy(), pr[meth].to_numpy(), pr["bonds"].to_numpy())
            r = dict(movie_id=m, method=meth, **{k: v for k, v in hm.items() if k not in ("cm", "prec", "rec", "f1")}, **ev)
            for j in range(N):
                r[f"F1_k{j+1}"] = hm["f1"][j]
            if pref:
                post = pr[[f"{pref}{j+1}" for j in range(N)]].to_numpy()
                pm = prob_metrics(post, pr["bonds"].to_numpy())
                r.update(nll=pm["nll"], brier=pm["brier"], ece=pm["ece"], mean_conf=pm["mean_conf"])
            rows.append(r)
            for col in ("len_bin", "time_bin", "bonds"):
                for g, gg in pr.groupby(col, observed=True):
                    strata.append(dict(movie_id=m, method=meth, stratum=col, level=str(g), n=len(gg),
                                       exact_acc=float(np.mean(gg[meth] == gg["bonds"])),
                                       mae=float(np.mean(np.abs(gg[meth] - gg["bonds"])))))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "lomo_metrics_by_movie.csv", index=False)
    P = pd.concat(pooled, ignore_index=True)
    prow = []
    for meth, pref in METHODS.items():
        if meth not in P:
            continue
        hm = hard_metrics(P[meth].to_numpy(), P["bonds"].to_numpy(), N)
        cms[meth] = hm["cm"]
        ev = event_metrics((P["movie_id"] + "_" + P["track_id"].astype(str)).to_numpy(), P["frame"].to_numpy(),
                           P[meth].to_numpy(), P["bonds"].to_numpy())
        r = dict(method=meth, **{k: v for k, v in hm.items() if k not in ("cm", "prec", "rec", "f1")}, **ev)
        if pref:
            pm = prob_metrics(P[[f"{pref}{j+1}" for j in range(N)]].to_numpy(), P["bonds"].to_numpy())
            r.update(nll=pm["nll"], brier=pm["brier"], ece=pm["ece"], mean_conf=pm["mean_conf"])
            rels[meth] = pm["reliability"]
        prow.append(r)
    pool = pd.DataFrame(prow)
    pool.to_csv(OUT / "lomo_metrics_pooled.csv", index=False)
    st = pd.DataFrame(strata)
    st.to_csv(OUT / "lomo_metrics_strata.csv", index=False)

    # figures: confusion matrices, events, calibration, strata
    show = [m_ for m_ in ["rolling+median", "std-HMM (MAP)", "CT-HMM (MAP)", "CT-HMM het (MAP)"] if m_ in cms]
    fig, axs = plt.subplots(1, len(show), figsize=(3.2 * len(show), 3.2))
    for ax, meth in zip(np.atleast_1d(axs), show):
        cm = cms[meth] / cms[meth].sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
        for i in range(N):
            for j in range(N):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if cm[i, j] > 0.5 else TEXT2)
        ax.set_xticks(range(N)); ax.set_xticklabels(range(1, N + 1)); ax.set_yticks(range(N)); ax.set_yticklabels(range(1, N + 1))
        acc_ = pool.set_index("method").loc[meth, "exact_acc"]
        ax.set_xlabel("predicted k"); ax.set_title(f"{meth}\nacc {acc_:.3f}", fontsize=9)
    np.atleast_1d(axs)[0].set_ylabel("true k (row-normalised)")
    fig.tight_layout(); fig.savefig(FIG / "s4_confusion_matrices.png"); plt.close(fig)

    order = [m_ for m_ in METHODS if m_ in set(pool["method"])]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    y = np.arange(len(order))
    pi = pool.set_index("method").loc[order]
    for j, (ev_, lab) in enumerate([("gain", "bond gain"), ("loss", "bond loss")]):
        axs[j].barh(y - 0.2, pi[f"{ev_}_precision"], 0.2, color=CAT[0], label="precision")
        axs[j].barh(y, pi[f"{ev_}_recall"], 0.2, color=CAT[1], label="recall")
        axs[j].barh(y + 0.2, pi[f"{ev_}_f1"], 0.2, color=CAT[2], label="F1")
        axs[j].set_yticks(y); axs[j].set_yticklabels(order if j == 0 else []); axs[j].invert_yaxis()
        axs[j].set_xlim(0, 1); axs[j].set_title(f"{lab} events (±3 frames), pooled", fontsize=9)
    axs[0].legend(fontsize=7, loc="lower right")
    for j, meth in enumerate([m_ for m_ in ["std-HMM (MAP)", "CT-HMM (MAP)", "CT-HMM het (MAP)"] if m_ in rels]):
        rl = rels[meth]
        axs[2].plot(rl["conf"], rl["acc"], "o-", color=CAT[j + 3], label=f"{meth} (ECE {pi.loc[meth, 'ece']:.3f})")
    axs[2].plot([0, 1], [0, 1], "--", color=TEXT2, lw=0.8)
    axs[2].set_xlabel("confidence max_k P(k)"); axs[2].set_ylabel("accuracy"); axs[2].set_title("Posterior calibration", fontsize=9)
    axs[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "s4_events_calibration.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, col in zip(axs, ["len_bin", "time_bin", "bonds"]):
        g = st[(st["stratum"] == col)].groupby(["method", "level"]).apply(
            lambda d: np.average(d["exact_acc"], weights=d["n"]), include_groups=False).unstack(0)
        if col == "len_bin":
            g = g.loc[["<50", "50-200", "200-1000", ">1000"]]
        for j, meth in enumerate([m_ for m_ in ["rolling+median", "std-HMM (MAP)", "CT-HMM (MAP)", "CT-HMM het (MAP)"] if m_ in g]):
            ax.plot(range(len(g)), g[meth], "o-", color=CAT[j], label=meth)
        ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index)
        ax.set_title({"len_bin": "by track length (positions)", "time_bin": "by movie time", "bonds": "by true k"}[col], fontsize=9)
        ax.set_ylabel("exact accuracy")
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "s4_strata.png"); plt.close(fig)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(pool.round(4).to_string(index=False), flush=True)

# =============================================================================================== B
if "B" in parts:
    kt = load_kinetics_truth().set_index("movie_id")
    mv = load_movies("examples_kinetics").set_index("movie_id")
    rows = []
    for m in kt.index:
        t0 = time.time()
        N = int(mv.loc[m, "max_multivalency"]); dt = float(mv.loc[m, "dt_s"])
        md = MovieData(load_tracks("examples_kinetics", m), dt, int(mv.loc[m, "n_frames"]), 12)
        D_lad, A0 = bl.ladder(md, N, DELTA, 0.947)
        p, h = fit_ct_fast(md, ct_het_params(md, N, dt, A0), max_rows=150_000, tol=1e-8, fix_delta=True)
        u = np.asarray(p.u)
        r = dict(movie_id=m, condition=mv.loc[m, "condition_id"], label_fraction=mv.loc[m, "label_fraction"],
                 D_anchor_true=kt.loc[m, "D_anchor"], D_anchor_hat=p.D_anchor, D1_firststep=bl.first_step_D1(md),
                 kon_true=kt.loc[m, "kon"], kon_hat_bin0=u[0], kon_hat_first2=u[:2].mean(),
                 kloss_true=kt.loc[m, "koff"] + kt.loc[m, "kdig"], kloss_hat=p.kloss,
                 koff_true=kt.loc[m, "koff"], kdig_true=kt.loc[m, "kdig"],
                 u_last_over_first=u[-3:].mean() / u[:3].mean(), sig_hat=np.sqrt(p.sig2),
                 s_prior=np.round(p.s_prior, 3).tolist(), sec=time.time() - t0)
        for k_, (a_, b_) in {"D_anchor": ("D_anchor_hat", "D_anchor_true"), "kon": ("kon_hat_first2", "kon_true"),
                             "kloss": ("kloss_hat", "kloss_true")}.items():
            eps = 1e-3 if k_ == "D_anchor" else 1e-4
            r[f"log10err_{k_}"] = float(np.log10((r[a_] + eps) / (r[b_] + eps)))
        rows.append(r)
        json.dump(dict(A=p.A, delta=p.delta, sig2=p.sig2, u=u.tolist(), kloss=p.kloss, s_prior=p.s_prior.tolist(),
                       D_anchor=p.D_anchor), open(OUT / f"params_kinetics_{m}.json", "w"))
        print(r, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "kinetics_param_validation.csv", index=False)

# =============================================================================================== C
if "C" in parts:
    base = dict(kon=0.012, koff=0.008, kdig=0.0, D_anchor=0.55, delta=0.24, sigma_loc=0.03, p_missing=0.03,
                het=0.2, het_D=0.2, arrival0=0.08)
    regimes = {
        "ref dt=1 N=6":      SimParams(N=6, dt=1.0, seed=31, **base),
        "dt=0.2 s":          SimParams(N=6, dt=0.2, movie_s=1200, seed=32, **base),
        "dt=5 s":            SimParams(N=6, dt=5.0, seed=33, **base),
        "high noise (0.06)": SimParams(N=6, dt=1.0, seed=34, **{**base, "sigma_loc": 0.06}),
        "N=18":              SimParams(N=18, dt=1.0, seed=35, **{**base, "kon": 0.004}),
    }
    rows = []
    for name, sp in regimes.items():
        t0 = time.time()
        sdf, _ = simulate_movie(sp)
        n_frames = int(round(sp.movie_s / sp.dt))
        md = MovieData(sdf, sp.dt, n_frames, 12)
        kt_ = sdf["bonds"].to_numpy()
        D_lad, A0 = bl.ladder(md, sp.N, DELTA, 0.947)
        pred, post = {}, {}
        pred["threshold"] = bl.threshold(md, D_lad)
        pred["rolling+median"] = bl.rolling(md, D_lad, w=21, median=41)
        std = fit_std(md, sp.N, var0=2 * D_lad * sp.dt + 2e-3)
        pred["std-HMM (MAP)"] = std["k_map"]; post["std-HMM (MAP)"] = std["gamma"]
        grid = GRID if sp.N <= 6 else np.linspace(0.75, 1.25, 5)
        p, h = fit_ct_fast(md, ct_het_params(md, sp.N, sp.dt, A0, grid=grid), max_rows=120_000, tol=1e-7, fix_delta=True)
        rr = decode_ct(md, p)
        pred["CT-HMM het (MAP)"] = rr["k_map"]; post["CT-HMM het (MAP)"] = rr["gamma"]
        for meth, k in pred.items():
            hm = hard_metrics(k, kt_, sp.N)
            ev = event_metrics(md.df["track_id"].to_numpy(), md.df["frame"].to_numpy(), k, kt_,
                               tol=max(3, int(round(3 / sp.dt))))
            r = dict(regime=name, method=meth, rows=len(sdf), exact_acc=hm["exact_acc"], mae=hm["mae"],
                     within1=hm["within1"], gain_f1=ev["gain_f1"], loss_f1=ev["loss_f1"],
                     gain_time_err_s=ev["gain_time_err"] * sp.dt, loss_time_err_s=ev["loss_time_err"] * sp.dt)
            if meth in post:
                r.update(nll=prob_metrics(post[meth], kt_)["nll"])
            if meth == "CT-HMM het (MAP)":
                r.update(D_anchor_hat=p.D_anchor, D_anchor_true=sp.D_anchor, kon_hat=p.u[:2].mean(), kon_true=sp.kon,
                         kloss_hat=p.kloss, kloss_true=sp.koff + sp.kdig, sig_hat=np.sqrt(p.sig2), sig_true=sp.sigma_loc)
            rows.append(r)
        print(f"{name}: {time.time()-t0:.0f}s  " + "  ".join(f"{r['method']}={r['exact_acc']:.3f}" for r in rows[-len(pred):]),
              flush=True)
        pd.DataFrame(rows).to_csv(OUT / "regime_simulations.csv", index=False)
    reg = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    names = list(regimes)
    for j, meth in enumerate(["threshold", "rolling+median", "std-HMM (MAP)", "CT-HMM het (MAP)"]):
        g = reg[reg["method"] == meth].set_index("regime").loc[names]
        axs[0].plot(range(len(names)), g["exact_acc"], "o-", color=CAT[j], label=meth)
        axs[1].plot(range(len(names)), g["mae"], "o-", color=CAT[j], label=meth)
    for ax, t in zip(axs, ["exact accuracy", "mean |error|"]):
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, fontsize=8); ax.set_ylabel(t)
    axs[0].legend(fontsize=7); axs[0].set_title("Simulated regimes (truth known)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "s4_regimes.png"); plt.close(fig)
    print(reg.round(4).to_string(index=False))
