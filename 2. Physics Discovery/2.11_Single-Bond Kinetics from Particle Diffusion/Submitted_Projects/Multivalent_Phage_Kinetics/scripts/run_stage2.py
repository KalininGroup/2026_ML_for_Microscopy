"""Stage 2 - Physical Discovery 1: multibond diffusion scaling.

    python scripts/run_stage2.py [--boot 1000] [--nsim 3]

Uses the three bond-labelled movies (truth states) for the state-conditioned analysis, a forward
simulator for null/alternative tests of the estimator, and all known-condition movies for a
label-free comparison of the short-lag noise floor.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin import plotting
from phagekin.config import CAT, FIGURES, RESULTS, TEXT2
from phagekin.io import load_movies, load_tracks, add_steps
from phagekin.msd import (MODELS, fit_all_states, fit_mobility, fit_mobility_pooled, lag_sums, mobility,
                          msd_from, segment_table, to_tensor)
from phagekin.simulate import SimParams, simulate_movie

ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--nsim", type=int, default=3)
args = ap.parse_args()

plotting.setup()
import matplotlib.pyplot as plt  # noqa: E402

OUT = RESULTS / "stage2"; FIG = FIGURES / "stage2"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2)
N, MAXLAG, LAGFIT, DT = 6, 20, 8, 1.0
ks = np.arange(1, N + 1)
SHAPE_MODELS = ["A k^-a", "D0+A k^-a", "A/(k+d)"]


def analyse(df, boot, label):
    """Full state-conditioned analysis of one labelled movie (real or simulated)."""
    sg = segment_table(df)
    ls = lag_sums(sg, max_lag=MAXLAG)
    tracks, S, C = to_tensor(ls, N, MAXLAG)
    msd, cnt = msd_from(S, C)
    D, Ck = fit_all_states(msd, cnt, DT, LAGFIT)
    nT = len(tracks)
    Db = np.full((boot, N), np.nan); Cb = np.full((boot, N), np.nan)
    for b in range(boot):
        w = np.bincount(rng.integers(0, nT, nT), minlength=nT).astype(float)
        m, c = msd_from(S, C, w)
        Db[b], Cb[b] = fit_all_states(m, c, DT, LAGFIT)
    cov = np.cov(Db[np.isfinite(Db).all(1)].T)
    fits = {mo: fit_mobility(ks.astype(float), D, cov, mo) for mo in MODELS}
    bfits = {mo: np.array([[fit_mobility(ks.astype(float), Db[b], cov, mo)[p] for p in ("alpha", "d", "D0", "A")]
                           for b in range(min(boot, 400))]) for mo in SHAPE_MODELS}
    # paired within-track ratios of lag-1 MSD (same tracks contribute to both states)
    lag1s, lag1c = S[:, :, 0], C[:, :, 0]
    def paired(a, b_, w=None):
        ok = (lag1c[:, a - 1] >= 30) & (lag1c[:, b_ - 1] >= 30)
        ww = ok.astype(float) if w is None else ok * w
        return (ww @ lag1s[:, a - 1] / (ww @ lag1c[:, a - 1])) / (ww @ lag1s[:, b_ - 1] / (ww @ lag1c[:, b_ - 1]))
    pairs = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
    pr = np.array([paired(a, b_) for a, b_ in pairs])
    prb = np.array([[paired(a, b_, np.bincount(rng.integers(0, nT, nT), minlength=nT)) for a, b_ in pairs]
                    for _ in range(300)])
    return dict(label=label, msd=msd, cnt=cnt, D=D, C=Ck, Db=Db, Cb=Cb, cov=cov, fits=fits, bfits=bfits,
                paired=pr, paired_ci=np.nanpercentile(prb, [2.5, 97.5], axis=0), n_tracks=nT)


def label_rates(df):
    """Crude labelled-state rate estimates (frame-sampled; used only to parameterise null simulations)."""
    s = add_steps(df)
    kp = s.groupby("track_id")["bonds"].shift(1)
    ok = kp.notna()
    dk = (s["bonds"] - kp)[ok]
    dt = s["dt"][ok]
    up, dn = dk.clip(lower=0).sum(), (-dk).clip(lower=0).sum()
    return float(up / ((N - kp[ok]) * dt).sum()), float(dn / (kp[ok] * dt).sum())


# ------------------------------------------------------------------ real labelled movies
movies = load_movies("examples_bonds")
real = {}
for _, mv in movies.iterrows():
    df = load_tracks("examples_bonds", mv["movie_id"])
    real[mv["movie_id"]] = r = analyse(df, args.boot, mv["movie_id"])
    r.update(condition=mv["condition_id"], particle=mv["particle"], df_len=len(df))
    r["kon_lab"], r["kloss_lab"] = label_rates(df)
    r["n_tracks_obs"] = int(df["track_id"].nunique())
    print(f"{mv['movie_id']} ({mv['condition_id']}, {mv['particle']}): D_k = {np.round(r['D'], 4)}, "
          f"C_k = {np.round(r['C'], 4)}, kon~{r['kon_lab']:.4f}, kloss~{r['kloss_lab']:.4f}", flush=True)

mids = list(real)

# ------------------------------------------------------------------ pooled fits (shared shape)
pooled = {mo: fit_mobility_pooled(ks.astype(float), [real[m]["D"] for m in mids], [real[m]["cov"] for m in mids], mo)
          for mo in MODELS}

# ------------------------------------------------------------------ null / alternative simulations
sims = []
for m in mids:
    r = real[m]
    A_ = r["fits"]["A/(k+d)"]["A"]; d_ = r["fits"]["A/(k+d)"]["d"]
    for scen, (Da, de) in {"null 1/k": (r["D"][0], 0.0), "alt 1/(k+d)": (A_, d_)}.items():
        for rep in range(args.nsim):
            p = SimParams(N=N, kon=r["kon_lab"], koff=r["kloss_lab"], kdig=0.0, D_anchor=Da, delta=de,
                          sigma_loc=0.03, dt=DT, arrival0=r["n_tracks_obs"] / 3600, p_missing=0.03,
                          het=0.2, het_D=0.2, seed=1000 * rep + hash((m, scen)) % 997)
            sdf, _ = simulate_movie(p)
            a = analyse(sdf, 200, f"{m} {scen} #{rep}")
            sims.append(dict(movie=m, scenario=scen, rep=rep, true_delta=de,
                             alpha_pow=a["fits"]["A k^-a"]["alpha"], delta_hat=a["fits"]["A/(k+d)"]["d"],
                             alpha_gen=a["fits"]["D0+A k^-a"]["alpha"], D0_gen=a["fits"]["D0+A k^-a"]["D0"],
                             **{f"ratio_{i+1}{i+2}": v for i, v in enumerate(a["paired"])},
                             **{f"aic_{mo}": a["fits"][mo]["aic"] for mo in MODELS}))
            print(f"  sim {m} {scen} #{rep}: alpha_pow={sims[-1]['alpha_pow']:.3f} delta_hat={sims[-1]['delta_hat']:.3f}",
                  flush=True)
sims = pd.DataFrame(sims)
sims.to_csv(OUT / "null_simulations.csv", index=False)

# ------------------------------------------------------------------ tables
rows = []
for m in mids:
    r = real[m]
    for mo in MODELS:
        f = r["fits"][mo]
        row = dict(movie_id=m, condition=r["condition"], particle=r["particle"], model=mo,
                   D0=f["D0"], A=f["A"], alpha=f["alpha"], d=f["d"], chi2=f["chi2"], dof=f["dof"], aic=f["aic"])
        if mo in r["bfits"]:
            bf = r["bfits"][mo]
            row.update(alpha_lo=np.percentile(bf[:, 0], 2.5), alpha_hi=np.percentile(bf[:, 0], 97.5),
                       d_lo=np.percentile(bf[:, 1], 2.5), d_hi=np.percentile(bf[:, 1], 97.5))
        rows.append(row)
for mo, f in pooled.items():
    rows.append(dict(movie_id="POOLED", model=mo, alpha=f["alpha"], d=f["d"], chi2=f["chi2"], dof=f["dof"], aic=f["aic"]))
fits_tab = pd.DataFrame(rows)
fits_tab.to_csv(OUT / "mobility_fits.csv", index=False)

dk_rows = []
for m in mids:
    r = real[m]
    lo, hi = np.nanpercentile(r["Db"], [2.5, 97.5], axis=0)
    clo, chi = np.nanpercentile(r["Cb"], [2.5, 97.5], axis=0)
    for i, k in enumerate(ks):
        dk_rows.append(dict(movie_id=m, k=k, D_k=r["D"][i], D_lo=lo[i], D_hi=hi[i], kD_k=k * r["D"][i],
                            C_k=r["C"][i], C_lo=clo[i], C_hi=chi[i], pairs_lag1=int(r["cnt"][i, 0])))
dk_tab = pd.DataFrame(dk_rows)
dk_tab.to_csv(OUT / "state_diffusion.csv", index=False)

# ------------------------------------------------------------------ label-free noise floor across conditions
def ensemble_floor(df, dt, max_lag=4):
    sg = df.assign(bonds=1)
    sg = segment_table(sg)
    ls = lag_sums(sg, max_lag=max_lag)
    g = ls.groupby("lag")[["s_dr2", "n"]].sum()
    msd = (g["s_dr2"] / g["n"]).to_numpy()
    tau = dt * g.index.to_numpy()
    A = np.c_[4 * tau, np.ones_like(tau)]
    beta = np.linalg.lstsq(A, msd, rcond=None)[0]
    return beta[0], beta[1], msd[0]

floor_rows = []
for split in ("data", "examples_bonds", "examples_kinetics"):
    mv = load_movies(split)
    for _, row in mv.iterrows():
        df = load_tracks(split, row["movie_id"])
        Dm, Cm, m1 = ensemble_floor(df, row["dt_s"])
        floor_rows.append(dict(movie_id=row["movie_id"], split=split, condition_id=row["condition_id"],
                               dt=row["dt_s"], noise=row["noise"], N=row["max_multivalency"], particle=row["particle"],
                               D_ens=Dm, C_ens=Cm, msd1=m1, C_over_msd1=Cm / m1))
floor = pd.DataFrame(floor_rows)
floor.to_csv(OUT / "ensemble_noise_floor.csv", index=False)

# ------------------------------------------------------------------ figures
kc = plotting.k_cmap(N)
# F1: MSD curves + D_k vs k with model fits
fig, axs = plt.subplots(1, 4, figsize=(13, 3.3))
for ax, m in zip(axs[:3], mids):
    r = real[m]
    tau = DT * np.arange(1, MAXLAG + 1)
    for i in range(N):
        ok = r["cnt"][i] >= 200
        ax.plot(tau[ok], r["msd"][i][ok], "o", ms=3, color=kc[i], label=f"k={i+1}")
        ax.plot(tau, 4 * r["D"][i] * tau + r["C"][i], "-", lw=1, color=kc[i])
    ax.axvline(LAGFIT + 0.5, color=TEXT2, lw=0.6, ls=":")
    ax.set_xlabel(r"lag $\tau$ (s)"); ax.set_ylabel(r"MSD$_k(\tau)$ ($\mu$m$^2$)")
    ax.set_title(f"{m} ({r['condition']}, {r['particle']})")
axs[0].legend(fontsize=7, ncol=2)
ax = axs[3]
kk = np.linspace(1, 6, 100)
for j, m in enumerate(mids):
    r = real[m]
    lo, hi = np.nanpercentile(r["Db"], [2.5, 97.5], axis=0)
    ax.errorbar(ks, r["D"], yerr=[r["D"] - lo, hi - r["D"]], fmt="o", color=CAT[j], ms=4, label=m)
    ax.plot(kk, mobility(kk, A=r["D"][0]), ":", color=CAT[j], lw=1)
    f = r["fits"]["A/(k+d)"]
    ax.plot(kk, mobility(kk, A=f["A"], d=f["d"]), "-", color=CAT[j], lw=1.2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks)
ax.set_xlabel("bond number k"); ax.set_ylabel(r"$D_k$ ($\mu$m$^2$/s)")
ax.set_title(r"$D_k$: dotted $D_1/k$, solid $A/(k+\delta)$")
ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "s2_msd_and_Dk.png"); plt.close(fig)

# F2: data collapse, 1/k vs 1/(k+delta)
dP = pooled["A/(k+d)"]["d"]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
tau = DT * np.arange(1, MAXLAG + 1)
for j, m in enumerate(mids):
    r = real[m]
    D1 = r["D"][0]
    Ad = pooled["A/(k+d)"]["movies"][j]["A"]
    for i in range(N):
        ok = r["cnt"][i] >= 200
        y = (r["msd"][i] - r["C"][i])[ok]
        axs[0].plot(tau[ok], (i + 1) * y / (4 * D1), "-", color=kc[i], lw=1, alpha=0.8)
        axs[1].plot(tau[ok], (i + 1 + dP) * y / (4 * Ad), "-", color=kc[i], lw=1, alpha=0.8)
for ax, t in zip(axs[:2], [r"$k\,[\mathrm{MSD}_k-C_k]/(4D_1)$  (1/k law)",
                          rf"$(k+\delta)[\mathrm{{MSD}}_k-C_k]/(4A)$,  $\delta$={dP:.3f}"]):
    ax.plot(tau, tau, color=TEXT2, lw=0.8, ls="--")
    ax.set_xlabel(r"lag $\tau$ (s)"); ax.set_title(t, fontsize=9)
axs[0].set_ylabel("rescaled MSD (s)")
for i in range(N):
    axs[0].plot([], [], color=kc[i], label=f"k={i+1}")
axs[0].legend(fontsize=7, ncol=2, title="3 movies overlaid", title_fontsize=7)
ax = axs[2]
for j, m in enumerate(mids):
    r = real[m]
    ax.plot(ks, ks * r["D"] / r["D"][0], "o-", color=CAT[j], label=f"{m}: $kD_k/D_1$")
    ax.plot(ks, (ks + dP) * r["D"] / pooled["A/(k+d)"]["movies"][j]["A"], "s--", color=CAT[j], ms=3, lw=0.8)
ax.axhline(1, color=TEXT2, lw=0.8)
ax.set_xlabel("bond number k"); ax.set_ylabel("collapsed slope / expected")
ax.set_title("Slope of collapsed curves (circles 1/k, squares 1/(k+δ))", fontsize=9); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "s2_data_collapse.png"); plt.close(fig)

# F3: paired ratios vs candidate laws and simulations
fig, ax = plt.subplots(figsize=(6.4, 3.6))
labels = ["1/2", "2/3", "3/4", "4/5", "5/6"]
x = np.arange(5)
for j, m in enumerate(mids):
    r = real[m]
    ax.errorbar(x + (j - 1) * 0.08, r["paired"] / (np.arange(2, 7) / np.arange(1, 6)),
                yerr=np.abs(r["paired_ci"] / (np.arange(2, 7) / np.arange(1, 6)) - r["paired"] / (np.arange(2, 7) / np.arange(1, 6))),
                fmt="o", color=CAT[j], ms=4, label=f"{m} (truth labels)")
kk = np.arange(1, 6)
ax.plot(x, ((kk + 1 + dP) / (kk + dP)) / ((kk + 1) / kk), "-", color=TEXT2, lw=1.2, label=rf"$1/(k+\delta)$, $\delta$={dP:.2f}")
aP = pooled["A k^-a"]["alpha"]
ax.plot(x, ((kk + 1) / kk) ** aP / ((kk + 1) / kk), "--", color=TEXT2, lw=1.0, label=rf"$k^{{-\alpha}}$, $\alpha$={aP:.2f}")
nul = sims[sims["scenario"] == "null 1/k"]
for i in range(5):
    v = nul[f"ratio_{i+1}{i+2}"] / ((i + 2) / (i + 1))
    ax.plot(np.full(len(v), x[i] + 0.25), v, "x", color=CAT[7], ms=5, label="null sim (exact 1/k)" if i == 0 else None)
ax.axhline(1, color=TEXT2, lw=0.6, ls=":")
ax.set_xticks(x); ax.set_xticklabels([f"$D_{{{l.split('/')[0]}}}/D_{{{l.split('/')[1]}}}$" for l in labels])
ax.set_ylabel("paired ratio / 1/k prediction"); ax.set_title("Within-track mobility ratios of adjacent states")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "s2_paired_ratios.png"); plt.close(fig)

# F4: bootstrap distributions of alpha and delta, with null simulation values
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
for j, m in enumerate(mids):
    bf = real[m]["bfits"]
    axs[0].hist(bf["A k^-a"][:, 0], bins=30, histtype="step", color=CAT[j], lw=1.4, label=m)
    axs[1].hist(bf["A/(k+d)"][:, 1], bins=30, histtype="step", color=CAT[j], lw=1.4, label=m)
for v in nul["alpha_pow"]:
    axs[0].axvline(v, color=CAT[7], lw=0.7, alpha=0.7)
for v in nul["delta_hat"]:
    axs[1].axvline(v, color=CAT[7], lw=0.7, alpha=0.7)
axs[0].axvline(1, color=TEXT2, ls="--", lw=1)
axs[0].set_xlabel(r"$\alpha$ in $D_k=Ak^{-\alpha}$"); axs[1].set_xlabel(r"$\delta$ in $D_k=A/(k+\delta)$")
axs[0].set_title("Trajectory bootstrap (red lines: exact-1/k null sims)", fontsize=9)
axs[1].set_title("Trajectory bootstrap (red lines: exact-1/k null sims)", fontsize=9)
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "s2_alpha_delta_bootstrap.png"); plt.close(fig)

# F5: label-free noise floor by condition
fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
fl = floor[floor["split"] == "data"].sort_values("condition_id")
conds = sorted(fl["condition_id"].unique())
for i, cid in enumerate(conds):
    g = fl[fl["condition_id"] == cid]
    col = CAT[1] if g["noise"].iloc[0] == "high" else (CAT[2] if g["dt"].iloc[0] == 0.2 else CAT[3] if g["dt"].iloc[0] == 5 else CAT[0])
    axs[0].plot(np.full(len(g), i), g["C_ens"], "o", color=col, ms=4)
    axs[1].plot(np.full(len(g), i), g["D_ens"], "o", color=col, ms=4)
for ax in axs:
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, rotation=60, fontsize=7)
axs[0].axhline(0, color=TEXT2, lw=0.6)
axs[0].set_ylabel(r"ensemble MSD intercept $C$ ($\mu$m$^2$)"); axs[0].set_title("Short-lag floor (lags 1-4), label-free")
axs[1].set_ylabel(r"ensemble slope/4 ($\mu$m$^2$/s)"); axs[1].set_title("Population-average mobility")
for lab_, col in [("dt=1 s standard", CAT[0]), ("high noise", CAT[1]), ("dt=0.2 s", CAT[2]), ("dt=5 s", CAT[3])]:
    axs[0].plot([], [], "o", color=col, label=lab_)
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "s2_noise_floor_conditions.png"); plt.close(fig)

# ------------------------------------------------------------------ console summary
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("\nState diffusion (lag-fit 1..8):\n", dk_tab.round(4).to_string(index=False))
print("\nMobility-law fits (GLS with trajectory-bootstrap covariance):\n",
      fits_tab.drop(columns=["particle"]).round(4).to_string(index=False))
print("\nPaired within-track ratios (95% CI) vs 1/k:")
for m in mids:
    r = real[m]
    print(" ", m, " ".join(f"{a:.3f}[{lo:.3f},{hi:.3f}]" for a, lo, hi in zip(r["paired"], *r["paired_ci"])))
print("  1/k:", " ".join(f"{(k+1)/k:.3f}" for k in range(1, 6)))
print("\nNull/alternative simulations (estimator applied to simulated truth):\n",
      sims.groupby("scenario")[["alpha_pow", "delta_hat", "alpha_gen", "D0_gen", "true_delta"]].agg(["mean", "std"]).round(4).to_string())
print("\nEnsemble noise floor per condition (median):\n",
      floor[floor.split == "data"].groupby("condition_id")[["dt", "noise", "C_ens", "D_ens", "C_over_msd1"]].agg(
          {"dt": "first", "noise": "first", "C_ens": "median", "D_ens": "median", "C_over_msd1": "median"}).round(4).to_string())
json.dump({m: dict(D=real[m]["D"].tolist(), C=real[m]["C"].tolist(), cov=real[m]["cov"].tolist()) for m in mids},
          open(OUT / "state_diffusion_cov.json", "w"))
