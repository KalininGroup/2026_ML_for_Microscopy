"""Stage 5 - Physical Discovery 2: bond-gain and bond-loss laws.

    python scripts/run_stage5.py [truth] [inferred]

truth     hazards from frame-sampled ground-truth states of the three labelled movies, Poisson fits of
          lambda_gain = kon (N-k)^beta (t < T_EARLY) and lambda_loss = kloss k^gamma, trajectory bootstrap,
          and null simulations (beta = gamma = 1) with/without particle heterogeneity and at dt = 5 s.
inferred  the same from posterior pair-probabilities of the heterogeneous CT-HMM (Stage 3b/4 output).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin import plotting
from phagekin.config import CAT, FIGURES, RESULTS, TEXT2
from phagekin.hazards import fit_laws, pair_counts
from phagekin.io import add_steps, load_movies, load_tracks
from phagekin.simulate import SimParams, simulate_movie

plotting.setup()
import matplotlib.pyplot as plt  # noqa: E402

parts = set(sys.argv[1:]) or {"truth"}
OUT = RESULTS / "stage5"; FIG = FIGURES / "stage5"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
N = 6
T_EARLY = 1200.0
rng = np.random.default_rng(5)
ks = np.arange(1, N + 1)


END_TOL = 3


def per_track_counts(df, n_frames, state_col="bonds"):
    """Per-track exposure/gain/loss arrays for all data and for the early window.

    Detachment (track ending more than END_TOL frames before the movie end) is an unobserved transition
    to k = 0: it adds k_last unit losses (k_last -> ... -> 0), one from each state k_last..1, plus half a
    frame of exposure in k_last. Omitting it biases lambda_loss(1) low and the loss exponent gamma high.
    """
    s = add_steps(df)
    kp = s.groupby("track_id")[state_col].shift(1)
    ok = kp.notna().to_numpy()
    tid = s["track_id"].to_numpy()[ok]
    kprev = kp.to_numpy()[ok].astype(int); knext = s[state_col].to_numpy()[ok].astype(int)
    dt = s["dt"].to_numpy()[ok]
    early = (s["t_s"].to_numpy()[ok] - dt) < T_EARLY
    tracks = np.unique(tid)
    ti = np.searchsorted(tracks, tid)
    out = {key: np.zeros((len(tracks), N)) for key in ("T", "G", "L", "Te", "Ge", "Le")}
    order = np.argsort(ti, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(ti, minlength=len(tracks)))]
    for j in range(len(tracks)):
        sl = order[bounds[j]:bounds[j + 1]]
        out["T"][j], out["G"][j], out["L"][j] = pair_counts(kprev[sl], knext[sl], dt[sl], N)
        e = sl[early[sl]]
        if len(e):
            out["Te"][j], out["Ge"][j], out["Le"][j] = pair_counts(kprev[e], knext[e], dt[e], N)
    last = s.groupby("track_id").agg(k_last=(state_col, "last"), f_last=("frame", "last"), t_last=("t_s", "last"))
    last = last.loc[tracks]
    dt_nom = float(np.median(dt))
    det = (last["f_last"] < n_frames - 1 - END_TOL).to_numpy()
    for j in np.flatnonzero(det):
        kl = int(last["k_last"].iloc[j])
        out["L"][j, :kl] += 1
        out["T"][j, kl - 1] += 0.5 * dt_nom
        if last["t_last"].iloc[j] < T_EARLY:
            out["Le"][j, :kl] += 1
            out["Te"][j, kl - 1] += 0.5 * dt_nom
    return out


def analyse(df, n_frames, n_boot=300):
    c = per_track_counts(df, n_frames)
    tot = {k: v.sum(0) for k, v in c.items()}
    fit = fit_laws(tot["T"], tot["G"], tot["L"], N, tot["Te"], tot["Ge"])
    nT = c["T"].shape[0]
    boots = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, nT, nT), minlength=nT).astype(float)
        b = {k: w @ v for k, v in c.items()}
        boots.append(fit_laws(b["T"], b["G"], b["L"], N, b["Te"], b["Ge"]))
    boots = pd.DataFrame(boots)
    # normalised hazards with bootstrap CIs
    lam_g = tot["Ge"] / np.maximum(tot["Te"], 1e-12) / np.maximum(N - ks, 1)
    lam_l = tot["L"] / np.maximum(tot["T"], 1e-12) / ks
    bg, bl_ = [], []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, nT, nT), minlength=nT).astype(float)
        bg.append((w @ c["Ge"]) / np.maximum(w @ c["Te"], 1e-12) / np.maximum(N - ks, 1))
        bl_.append((w @ c["L"]) / np.maximum(w @ c["T"], 1e-12) / ks)
    return dict(fit=fit, boots=boots, tot=tot, lam_g=lam_g, lam_l=lam_l,
                lam_g_ci=np.nanpercentile(bg, [2.5, 97.5], axis=0), lam_l_ci=np.nanpercentile(bl_, [2.5, 97.5], axis=0))


if "truth" in parts:
    movies = load_movies("examples_bonds")
    res, rows = {}, []
    for _, mv in movies.iterrows():
        m = mv["movie_id"]
        r = res[m] = analyse(load_tracks("examples_bonds", m), int(mv["n_frames"]))
        f, b = r["fit"], r["boots"]
        rows.append(dict(movie_id=m, condition=mv["condition_id"], particle=mv["particle"], source="truth labels",
                         kon=f["kon"], beta=f["beta"], beta_lo=b["beta"].quantile(.025), beta_hi=b["beta"].quantile(.975),
                         lrt_beta=f["lrt_beta"], kloss=f["kloss"], gamma=f["gamma"], gamma_lo=b["gamma"].quantile(.025),
                         gamma_hi=b["gamma"].quantile(.975), lrt_gamma=f["lrt_gamma"],
                         kon_beta1=f["kon_beta1"], kloss_gamma1=f["kloss_gamma1"],
                         n_gain_early=r["tot"]["Ge"].sum(), n_loss=r["tot"]["L"].sum()))
        print(rows[-1], flush=True)

    # null simulations under beta = gamma = 1
    sims = []
    for m in res:
        f = res[m]["fit"]
        for scen, (het, dt) in {"homogeneous dt=1": (0.0, 1.0), "het +-20% dt=1": (0.2, 1.0),
                                "het +-20% dt=5": (0.2, 5.0)}.items():
            for rep in range(3):
                sp = SimParams(N=N, kon=f["kon_beta1"], koff=f["kloss_gamma1"], D_anchor=0.5, delta=0.24,
                               het=het, het_D=0.2, dt=dt, arrival0=0.12, seed=500 + rep + 10 * len(sims))
                sdf, _ = simulate_movie(sp)
                a = analyse(sdf, int(round(sp.movie_s / sp.dt)), n_boot=0)["fit"]
                sims.append(dict(movie=m, scenario=scen, rep=rep, beta=a["beta"], gamma=a["gamma"],
                                 kon_ratio=a["kon_beta1"] / sp.kon, kloss_ratio=a["kloss_gamma1"] / sp.koff))
    sims = pd.DataFrame(sims)
    sims.to_csv(OUT / "null_simulations_truthcount.csv", index=False)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "hazard_laws_truth.csv", index=False)

    # figure: normalised hazards + beta/gamma
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
    for j, m in enumerate(res):
        r = res[m]
        kk = ks[:-1]
        axs[0].errorbar(kk + (j - 1) * 0.08, r["lam_g"][:-1], yerr=np.abs(r["lam_g_ci"][:, :-1] - r["lam_g"][:-1]),
                        fmt="o-", color=CAT[j], ms=4, label=m)
        axs[1].errorbar(ks + (j - 1) * 0.08, r["lam_l"], yerr=np.abs(r["lam_l_ci"] - r["lam_l"]), fmt="o-", color=CAT[j],
                        ms=4, label=m)
        axs[0].axhline(r["fit"]["kon_beta1"], color=CAT[j], lw=0.7, ls=":")
        axs[1].axhline(r["fit"]["kloss_gamma1"], color=CAT[j], lw=0.7, ls=":")
    axs[0].set_xlabel("bond number k"); axs[0].set_ylabel(r"$\lambda_{gain}(k)/(N-k)$ (1/s)")
    axs[0].set_title(f"Normalised gain hazard (t < {T_EARLY:.0f} s, truth)", fontsize=9)
    axs[1].set_xlabel("bond number k"); axs[1].set_ylabel(r"$\lambda_{loss}(k)/k$ (1/s)")
    axs[1].set_title("Normalised loss hazard (truth)", fontsize=9); axs[0].legend(fontsize=7)
    for j, (_, r) in enumerate(tab.iterrows()):
        axs[2].errorbar([0 + (j - 1) * 0.1], [r["beta"]], yerr=[[r["beta"] - r["beta_lo"]], [r["beta_hi"] - r["beta"]]],
                        fmt="o", color=CAT[j], label=r["movie_id"])
        axs[2].errorbar([1 + (j - 1) * 0.1], [r["gamma"]], yerr=[[r["gamma"] - r["gamma_lo"]], [r["gamma_hi"] - r["gamma"]]],
                        fmt="o", color=CAT[j])
    for x0, col in [(0, "beta"), (1, "gamma")]:
        v = sims[sims["scenario"] == "het +-20% dt=1"][col]
        axs[2].plot(np.full(len(v), x0 + 0.3), v, "x", color=CAT[7], label="null sims (het, dt=1)" if col == "beta" else None)
        v = sims[sims["scenario"] == "het +-20% dt=5"][col]
        axs[2].plot(np.full(len(v), x0 + 0.4), v, "+", color=CAT[6], label="null sims (het, dt=5)" if col == "beta" else None)
    axs[2].axhline(1, color=TEXT2, ls="--", lw=0.8)
    axs[2].set_xticks([0, 1]); axs[2].set_xticklabels([r"$\beta$ (gain)", r"$\gamma$ (loss)"])
    axs[2].set_title("Exponents, 95% trajectory bootstrap", fontsize=9); axs[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "s5_hazards_truth.png"); plt.close(fig)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(tab.round(4).to_string(index=False))
    print(sims.groupby("scenario")[["beta", "gamma", "kon_ratio", "kloss_ratio"]].agg(["mean", "std"]).round(3).to_string())


# ======================================================== full-EM exponent test (generalised CT-HMM)
def exponent_lrt(md, N, max_rows=120_000, seed=0):
    """Fit the heterogeneous CT-HMM with beta = gamma = 1 and with free (beta, gamma) on the same random
    track subsample; LRT = 2 (ll_free - ll_null), 2 extra parameters (also the 1-df tests by profile)."""
    from dataclasses import replace as _rep
    from phagekin import baselines as bl
    from phagekin.hmm import CTParams, fit_ct
    rng_ = np.random.default_rng(seed)
    if len(md.df) > 1.3 * max_rows:
        order = rng_.permutation(len(md.lengths))
        md = md.subset(order[:np.searchsorted(np.cumsum(md.lengths[order]), max_rows) + 1])
    _, A0 = bl.ladder(md, N, 0.239, 0.947)
    grid = np.linspace(0.7, 1.3, 5)
    p0 = CTParams(N=N, dt=md.dt, A=A0, delta=0.239, sig2=1e-3, u=np.array([0.01 if N == 6 else 0.004]), kloss=0.01,
                  s_grid=grid, s_prior=np.full(5, 0.2))
    kw = dict(tol=1e-8, fix_delta=True, budget=2_000_000)
    p_null, h0 = fit_ct(md, p0, n_iter=40, **kw)
    p_free, h1 = fit_ct(md, _rep(p_null, fit_exponents=True), n_iter=40, **kw)
    ll0 = max(h["ll"] for h in h0); ll1 = max(h["ll"] for h in h1)
    return dict(beta=p_free.beta, gamma=p_free.gamma, lrt=2 * (ll1 - ll0), kon_null=p_null.kon, kloss_null=p_null.kloss,
                kon_free=p_free.kon, kloss_free=p_free.kloss, rows_used=len(md.df), E_null=len(h0), E_free=len(h1))


# ================================================================================ inferred (CT-HMM)
def law_from_npz(mid):
    j = json.load(open(RESULTS / "fits" / f"{mid}.json")); d = np.load(RESULTS / "fits" / f"{mid}.npz")
    r = fit_laws_expected(d["ps_up_b"], d["ps_T_b"], d["ps_dn"], d["ps_T"], j["n_detach"], j["N"])
    return j, d, r


if "inferred" in parts:
    from phagekin.hazards import fit_laws_expected
    rows = []
    for f in sorted((RESULTS / "fits").glob("*.json")):
        j = json.load(open(f))
        if j["split"] == "test":
            continue
        _, _, r = law_from_npz(j["movie_id"])
        rows.append(dict(movie_id=j["movie_id"], split=j["split"], condition=j["condition_id"], N=j["N"], dt=j["dt"], **r))
    tab = pd.DataFrame(rows)
    # pooled per condition: sum expected counts over the movies of a condition
    pooled = []
    for cond, g in tab.groupby("condition"):
        ds = [np.load(RESULTS / "fits" / f"{m}.npz") for m in g["movie_id"]]
        js = [json.load(open(RESULTS / "fits" / f"{m}.json")) for m in g["movie_id"]]
        Nc = js[0]["N"]
        r = fit_laws_expected(sum(d["ps_up_b"] for d in ds), sum(d["ps_T_b"] for d in ds), sum(d["ps_dn"] for d in ds),
                              sum(d["ps_T"] for d in ds), sum(jj["n_detach"] for jj in js), Nc)
        pooled.append(dict(condition=cond, N=Nc, dt=js[0]["dt"], n_movies=len(g), beta_movie_sd=g["beta"].std(),
                           gamma_movie_sd=g["gamma"].std(), **r))
    pooled = pd.DataFrame(pooled)
    tab.to_csv(OUT / "hazard_laws_inferred_by_movie.csv", index=False)
    pooled.to_csv(OUT / "hazard_laws_inferred_by_condition.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pooled.round(3).to_string(index=False))
    print(tab.groupby(["N", "dt"])[["beta", "gamma"]].describe().round(3).to_string())

# ================================================================== sensitivity (planted exponents)
if "sens" in parts:
    import time
    from phagekin.hazards import fit_laws_expected
    from phagekin.hmm import CTTables, MovieData, ct_expected_counts, e_step_het, fit_ct_fast
    from phagekin import baselines as bl
    from phagekin.hmm import CTParams
    fn = OUT / "sensitivity_planted.csv"
    done = pd.read_csv(fn) if fn.exists() else pd.DataFrame(columns=["scenario", "rep"])
    base = dict(N=6, kon=0.012, koff=0.008, kdig=0.0, D_anchor=0.55, delta=0.24, sigma_loc=0.03, p_missing=0.03,
                het=0.2, het_D=0.2, arrival0=0.08, dt=1.0)
    scen = {"null b=1 g=1": (1.0, 1.0), "b=0.7": (0.7, 1.0), "b=1.3": (1.3, 1.0), "g=0.7": (1.0, 0.7), "g=1.3": (1.0, 1.3)}
    GRID = np.linspace(0.7, 1.3, 5)
    for rep in range(2):
        for name, (b, g) in scen.items():
            if ((done["scenario"] == name) & (done["rep"] == rep)).any():
                continue
            t0 = time.time()
            sp = SimParams(**base, beta=b, gamma=g, seed=900 + 7 * rep + int(b * 10) + int(g * 100))
            sdf, _ = simulate_movie(sp)
            nf = int(round(sp.movie_s / sp.dt))
            tr = analyse(sdf, nf, n_boot=0)["fit"]                    # truth-label fit for reference
            md = MovieData(sdf, sp.dt, nf, 12)
            r = exponent_lrt(md, 6)
            row = dict(scenario=name, rep=rep, beta_true=b, gamma_true=g, beta_truthlabels=tr["beta"],
                       gamma_truthlabels=tr["gamma"], **r, sec=time.time() - t0)
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(fn, index=False)
            print(row, flush=True)
    print(done.round(3).to_string(index=False))

# ======================================== full-EM exponent test on real movies (no labels used)
if "realexp" in parts:
    import time
    from phagekin.hmm import MovieData
    fn = OUT / "exponents_fullEM_real.csv"
    done = pd.read_csv(fn) if fn.exists() else pd.DataFrame(columns=["movie_id"])
    todo = []
    for split in ("examples_bonds", "examples_kinetics"):
        for _, mv in load_movies(split).iterrows():
            todo.append((split, mv))
    dmv = load_movies("data")
    for _, g in dmv.groupby("condition_id"):
        todo.append(("data", g.iloc[0]))
    for split, mv in todo:
        m = mv["movie_id"]
        if (done["movie_id"] == m).any():
            continue
        t0 = time.time()
        Nm = int(mv["max_multivalency"])
        md = MovieData(load_tracks(split, m), float(mv["dt_s"]), int(mv["n_frames"]), 12)
        r = exponent_lrt(md, Nm, max_rows=120_000 if Nm == 6 else 60_000)
        row = dict(movie_id=m, split=split, condition=mv["condition_id"], N=Nm, dt=float(mv["dt_s"]),
                   particle=mv.get("particle"), **r, sec=time.time() - t0)
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(fn, index=False)
        print(row, flush=True)
