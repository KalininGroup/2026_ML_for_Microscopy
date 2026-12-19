"""Stage 6 - Physical Discovery 3: two independent measurements of LPS depletion.

    python scripts/run_stage6.py [--sim]

For every fitted movie (results/fits) reconstruct
  c_arrival(t) from new-track arrivals (frame-0 tracks excluded), and
  c_up(t) = r_up(t) / r_up(0) with r_up = expected upward transitions / expected free-site exposure,
with bootstrap 95 % bands (arrivals: resampling of tracks; up-rates: parametric Poisson on the
expected counts), and quantify their agreement. --sim adds a simulated strongly-depleting movie with
known c(t) as a positive control.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin import baselines as bl
from phagekin import plotting
from phagekin.config import CAT, FIGURES, RESULTS, TEXT2
from phagekin.depletion import rate_curve
from phagekin.hmm import CTParams, CTTables, MovieData, ct_expected_counts, e_step_het, fit_ct_fast
from phagekin.io import load_all_movies, load_kinetics_truth
from phagekin.simulate import SimParams, simulate_movie

ap = argparse.ArgumentParser(); ap.add_argument("--sim", action="store_true"); args = ap.parse_args()
plotting.setup()
import matplotlib.pyplot as plt  # noqa: E402

FITS = RESULTS / "fits"; OUT = RESULTS / "stage6"; FIG = FIGURES / "stage6"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(6)
NB = 12
NBOOT = 300


def curves(info, z):
    T = info["n_frames"] * info["dt"]
    edges = np.linspace(0, T, NB + 1); Delta = np.diff(edges)
    ff = z["first_frame"][~z["frame0"]] * info["dt"]
    a = np.histogram(ff, edges)[0].astype(float)
    U, F = z["up_b"], z["free_exp_b"]
    ca_raw, ca_iso, _ = rate_curve(a, Delta)
    cu_raw, cu_iso, _ = rate_curve(U, F)
    ba, bu = [], []
    for _ in range(NBOOT):
        ffb = rng.choice(ff, len(ff), replace=True)
        ab = np.histogram(ffb, edges)[0].astype(float)
        ba.append(rate_curve(ab, Delta)[0])
        bu.append(rate_curve(rng.poisson(U).astype(float), F)[0])
    ca_ci = np.nanpercentile(ba, [2.5, 97.5], axis=0); cu_ci = np.nanpercentile(bu, [2.5, 97.5], axis=0)
    mid = 0.5 * (edges[1:] + edges[:-1])
    # agreement (bins 1..NB-1; bin 0 is the normalisation point)
    x, y = ca_raw[1:], cu_raw[1:]
    r = np.corrcoef(x, y)[0, 1] if np.std(x) > 0 and np.std(y) > 0 else np.nan
    slope = np.polyfit(1 - x, 1 - y, 1)[0] if np.std(x) > 0 else np.nan   # calibration slope of depletion
    isd = float(np.mean((x - y) ** 2))
    overlap = float(np.mean((ca_ci[0, 1:] <= cu_ci[1, 1:]) & (cu_ci[0, 1:] <= ca_ci[1, 1:])))
    return dict(mid=mid, Delta=Delta, a=a, U=U, F=F, ca=ca_raw, ca_iso=ca_iso, ca_ci=ca_ci, cu=cu_raw, cu_iso=cu_iso,
                cu_ci=cu_ci, r=r, slope=slope, isd=isd, overlap=overlap,
                drop_arr=float(np.mean(ca_raw[-3:])), drop_up=float(np.mean(cu_raw[-3:])))


meta = load_all_movies().set_index("movie_id")
kt = load_kinetics_truth().set_index("movie_id")
rows, store = [], {}
for jf in sorted(FITS.glob("*.json")):
    info = json.load(open(jf)); mid = info["movie_id"]
    z = np.load(FITS / f"{mid}.npz")
    c = curves(info, z)
    store[mid] = (info, c)
    cid = meta.loc[mid, "condition_id"] if mid in meta.index and pd.notna(meta.loc[mid].get("condition_id", np.nan)) else None
    rows.append(dict(movie_id=mid, split=info["split"], condition_id=cid, N=info["N"], dt=info["dt"],
                     kdig_true=kt.loc[mid, "kdig"] if mid in kt.index else np.nan,
                     c_arr_end=c["drop_arr"], c_up_end=c["drop_up"], corr=c["r"], calib_slope=c["slope"],
                     isd=c["isd"], ci_overlap=c["overlap"], n_arrivals=int(c["a"].sum()), n_up=float(c["U"].sum())))

# ---------------------------------------------------------------- positive control: simulated depletion
if args.sim:
    sp = SimParams(N=6, kon=0.017, koff=0.006, kdig=0.010, D_anchor=0.6, delta=0.24, sigma_loc=0.03, arrival0=0.3,
                   label_fraction=0.5, het=0.2, het_D=0.2, p_missing=0.03, lps0=60000, seed=61)
    sdf, pop = simulate_movie(sp)
    md = MovieData(sdf, 1.0, 3600, NB)
    D_lad, A0 = bl.ladder(md, 6, 0.239, 0.947)
    grid = np.linspace(0.7, 1.3, 5)
    p, h = fit_ct_fast(md, CTParams(N=6, dt=1.0, A=A0, delta=0.239, sig2=1e-3, u=np.array([0.01]), kloss=0.01,
                                    s_grid=grid, s_prior=np.full(5, 0.2)), max_rows=100_000, tol=1e-6, fix_delta=True,
                       budget=2_000_000)
    st = e_step_het(md, CTTables(p, NB), p, 2_000_000, want_gamma=True)
    ec = ct_expected_counts(p, st["W"], NB)
    kmean = st["gamma"] @ np.arange(1, 7)
    z = dict(first_frame=md.frame[md.starts], frame0=md.frame0, up_b=ec["up"], free_exp_b=ec["free_exp"])
    info = dict(n_frames=3600, dt=1.0)
    c = curves(info, z)
    c_true = pop.groupby(pd.cut(pop["t_s"], np.linspace(0, 3600, NB + 1), include_lowest=True), observed=True)["c"].mean().to_numpy()
    store["SIM_depletion"] = (dict(info, N=6, split="sim", movie_id="SIM_depletion"), c)
    np.savez_compressed(OUT / "sim_depletion.npz", c_true=c_true, B_total=pop["B_total"].to_numpy(),
                        B_obs=np.bincount(md.frame, kmean, 3600), label_fraction=sp.label_fraction, lps0=sp.lps0,
                        kdig=sp.kdig, kloss_hat=p.kloss, kon_hat=p.u[0], up_b=ec["up"], free_exp_b=ec["free_exp"],
                        first_frame=md.frame[md.starts], frame0=md.frame0)
    rows.append(dict(movie_id="SIM_depletion", split="sim", condition_id="sim", N=6, dt=1.0, kdig_true=sp.kdig,
                     c_arr_end=c["drop_arr"], c_up_end=c["drop_up"], c_true_end=float(np.mean(c_true[-3:]) / c_true[0]),
                     corr=c["r"], calib_slope=c["slope"], isd=c["isd"], ci_overlap=c["overlap"],
                     n_arrivals=int(c["a"].sum()), n_up=float(c["U"].sum())))
    print("sim positive control:", rows[-1], flush=True)

tab = pd.DataFrame(rows)
tab.to_csv(OUT / "depletion_agreement.csv", index=False)
json.dump({m: dict(mid=c["mid"].tolist(), ca=c["ca"].tolist(), cu=c["cu"].tolist(), ca_ci=c["ca_ci"].tolist(),
                   cu_ci=c["cu_ci"].tolist(), ca_iso=c["ca_iso"].tolist(), cu_iso=c["cu_iso"].tolist())
           for m, (i, c) in store.items()}, open(OUT / "c_curves.json", "w"))

# ---------------------------------------------------------------- figures
def panel(ax, mid, title=None, truth=None):
    info, c = store[mid]
    t = c["mid"] / 60
    ax.fill_between(t, c["ca_ci"][0], c["ca_ci"][1], color=CAT[0], alpha=0.18, lw=0)
    ax.fill_between(t, c["cu_ci"][0], c["cu_ci"][1], color=CAT[1], alpha=0.18, lw=0)
    ax.plot(t, c["ca"], "o-", color=CAT[0], ms=3, lw=1.2, label=r"$c_{arrival}$")
    ax.plot(t, c["cu"], "s-", color=CAT[1], ms=3, lw=1.2, label=r"$c_{up}$")
    if truth is not None:
        ax.plot(t, truth, "-", color=TEXT2, lw=1.5, label="true c (sim)")
    ax.axhline(1, color=TEXT2, lw=0.5, ls=":")
    ax.set_title(title or mid, fontsize=8); ax.set_ylim(0, 1.6)


ex = [m for m in ["SAUJ7P", "X6BIQ3", "FZKVZK"] if m in store]
extra = ["SIM_depletion"] if "SIM_depletion" in store else []
if ex or extra:
    fig, axs = plt.subplots(1, len(ex) + len(extra), figsize=(3.4 * (len(ex) + len(extra)), 3.0), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, m in zip(axs, ex):
        panel(ax, m, f"{m} (true kdig={kt.loc[m, 'kdig']:.4f})")
    for ax, m in zip(axs[len(ex):], extra):
        z = np.load(OUT / "sim_depletion.npz")
        panel(ax, m, "simulated depletion (positive control)", truth=z["c_true"] / z["c_true"][0])
    axs[0].set_ylabel("relative LPS c(t)"); axs[0].legend(fontsize=7)
    for ax in axs:
        ax.set_xlabel("movie time (min)")
    fig.tight_layout(); fig.savefig(FIG / "s6_c_curves_examples.png"); plt.close(fig)

cond_movies = tab[tab["condition_id"].notna() & tab["condition_id"].str.startswith("C")]
if len(cond_movies):
    conds = sorted(cond_movies["condition_id"].unique())
    fig, axs = plt.subplots(3, 5, figsize=(14, 7.5), sharex=True, sharey=True)
    for ax, cid in zip(axs.flat, conds):
        ms = cond_movies[cond_movies["condition_id"] == cid]["movie_id"]
        for m in ms:
            info, c = store[m]
            ax.plot(c["mid"] / 60, c["ca"], "-", color=CAT[0], lw=0.8, alpha=0.6)
            ax.plot(c["mid"] / 60, c["cu"], "-", color=CAT[1], lw=0.8, alpha=0.6)
        g = cond_movies[cond_movies["condition_id"] == cid]
        ax.set_title(f"{cid}: r={g['corr'].median():.2f}, end {g['c_arr_end'].median():.2f}/{g['c_up_end'].median():.2f}", fontsize=8)
        ax.axhline(1, color=TEXT2, lw=0.5, ls=":"); ax.set_ylim(0, 1.6)
    axs[0, 0].plot([], [], color=CAT[0], label=r"$c_{arrival}$"); axs[0, 0].plot([], [], color=CAT[1], label=r"$c_{up}$")
    axs[0, 0].legend(fontsize=7)
    for ax in list(axs.flat)[len(conds):]:
        ax.set_visible(False)
    fig.supxlabel("movie time (min)"); fig.supylabel("relative LPS c(t) (one line per movie)")
    fig.tight_layout(rect=(0.02, 0, 1, 1)); fig.savefig(FIG / "s6_c_curves_by_condition.png"); plt.close(fig)

    # agreement scatter: end-of-movie depletion from the two observables
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.scatter(cond_movies["c_arr_end"], cond_movies["c_up_end"], s=16, color=CAT[0], edgecolor="white", lw=0.5,
               label="known-condition movies")
    tt = tab[tab["split"] == "test"]
    ax.scatter(tt["c_arr_end"], tt["c_up_end"], s=16, facecolor="none", edgecolor=TEXT2, lw=0.7, label="test movies")
    ax.plot([0, 1.5], [0, 1.5], "--", color=TEXT2, lw=0.8)
    ax.set_xlabel(r"$c_{arrival}$ (last 15 min)"); ax.set_ylabel(r"$c_{up}$ (last 15 min)")
    ax.set_title("Two observables, one depletion curve?", fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "s6_agreement_scatter.png"); plt.close(fig)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(tab.round(3).to_string(index=False))
if len(cond_movies):
    print(cond_movies.groupby("condition_id")[["c_arr_end", "c_up_end", "corr", "calib_slope", "isd", "ci_overlap"]].median().round(3).to_string())
