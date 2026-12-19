"""Stage 8 - Physical Discovery 4: observability / failure regimes and posterior predictive checks.

    python scripts/run_stage8.py [recovery] [ppc]

recovery  simulate movies under the official model (with +-20 % particle heterogeneity in rates and D),
          fit the heterogeneous CT-HMM + mass-balance model exactly as for real data, and record errors in
          bond states, events, D_anchor, kon, kloss and kdig (kdig from kappa with the true LPS0, i.e. the
          identifiability of the inverse problem itself). Design: one-factor-at-a-time around a reference
          plus two 3x3 maps (noise x frame interval; track count x depletion strength).
ppc       posterior predictive checks: re-simulate the kinetics-example movies from their fitted parameters
          and compare displacement, track-length, occupancy, dwell, transition, arrival and terminal-state
          distributions with the observed data.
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
from phagekin.depletion import joint_fit
from phagekin.hmm import CTParams, CTTables, MovieData, ct_expected_counts, e_step_het, fit_ct_fast
from phagekin.io import add_steps, load_all_movies, load_kinetics_truth, load_tracks
from phagekin.metrics import event_metrics, hard_metrics
from phagekin.simulate import SimParams, simulate_movie

parts = set(sys.argv[1:]) or {"recovery", "ppc"}
plotting.setup()
import matplotlib.pyplot as plt  # noqa: E402

OUT = RESULTS / "stage8"; FIG = FIGURES / "stage8"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
NB, DELTA, BUDGET = 12, 0.239, 2_000_000
GRID = np.linspace(0.7, 1.3, 5)


def fit_movie(sdf, sp, label_fraction):
    n_frames = int(round(sp.movie_s / sp.dt))
    md = MovieData(sdf, sp.dt, n_frames, NB)
    D_lad, A0 = bl.ladder(md, sp.N, DELTA, 0.947)
    p0 = CTParams(N=sp.N, dt=sp.dt, A=A0, delta=DELTA, sig2=1e-3, u=np.array([0.01 if sp.N == 6 else 0.004]),
                  kloss=0.01, s_grid=GRID, s_prior=np.full(len(GRID), 1 / len(GRID)))
    p, h = fit_ct_fast(md, p0, max_rows=100_000, n_iter_sub=30, n_iter_full=3, tol=1e-6, fix_delta=True, budget=BUDGET)
    st = e_step_het(md, CTTables(p, NB), p, BUDGET, want_gamma=True)
    ec = ct_expected_counts(p, st["W"], NB)
    g = st["gamma"]; kmean = g @ np.arange(1, sp.N + 1); kmap = g.argmax(1) + 1
    # mass balance
    T = n_frames * sp.dt
    edges = np.linspace(0, T, NB + 1); Delta = np.diff(edges)
    a = np.histogram(md.frame[md.starts][~md.frame0] * sp.dt, edges)[0].astype(float)
    Btot = np.bincount(md.frame, kmean, n_frames) / (label_fraction * (1 - sp.p_missing))
    I = (np.cumsum(Btot) * sp.dt)[np.clip(((0.5 * (edges[1:] + edges[:-1])) / sp.dt).astype(int), 0, n_frames - 1)]
    jf = joint_fit(a, Delta, ec["up"], ec["free_exp"], I)
    return md, p, kmap, jf


def run_one(name, factor, value, sp):
    t0 = time.time()
    sdf, pop = simulate_movie(sp)
    md, p, kmap, jf = fit_movie(sdf, sp, sp.label_fraction)
    kt = md.df["bonds"].to_numpy()
    hm = hard_metrics(kmap, kt, sp.N)
    ev = event_metrics(md.df["track_id"].to_numpy(), md.df["frame"].to_numpy(), kmap, kt, tol=max(3, int(round(3 / sp.dt))))
    kdig_hat = jf["kappa"] * sp.lps0 if np.isfinite(sp.lps0) else 0.0
    kloss_true = sp.koff + sp.kdig
    c_end = float(pop["c"].iloc[-1])

    def lerr(est, true, eps):
        return float(abs(np.log10((max(est, 0) + eps) / (true + eps))))
    r = dict(experiment=name, factor=factor, value=value, n_tracks=int(md.lengths.size), rows=len(sdf),
             snr=sp.D_anchor * sp.dt / sp.sigma_loc ** 2,
             bind_loss=sp.kon * sp.N / kloss_true, c_end_true=c_end,
             exact_acc=hm["exact_acc"], mae=hm["mae"], gain_f1=ev["gain_f1"], loss_f1=ev["loss_f1"],
             D_hat=p.D_anchor, D_true=sp.D_anchor, err_D=lerr(p.D_anchor, sp.D_anchor, 1e-3),
             kon_hat=jf["kon"], kon_true=sp.kon, err_kon=lerr(jf["kon"], sp.kon, 1e-4),
             kloss_hat=p.kloss, kloss_true=kloss_true, err_kloss=lerr(p.kloss, kloss_true, 1e-4),
             kdig_hat=kdig_hat, kdig_true=sp.kdig, err_kdig=lerr(kdig_hat, sp.kdig, 1e-4),
             koff_hat=max(p.kloss - kdig_hat, 0), err_koff=lerr(p.kloss - kdig_hat, sp.koff, 1e-4),
             p_kdig=jf["p_value"], sec=time.time() - t0)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return r


if "recovery" in parts:
    # reference: C09-like, ~400 labelled tracks, depletion to c ~ 0.6 at movie end
    ref = dict(N=6, kon=0.012, koff=0.006, kdig=0.006, D_anchor=0.55, delta=0.24, sigma_loc=0.03, dt=1.0,
               movie_s=3600.0, arrival0=0.25, label_fraction=0.45, p_missing=0.03, het=0.2, het_D=0.2, lps0=40000.0)
    design = []
    for s_ in [0.01, 0.06, 0.12, 0.2]:
        design.append(("noise", "sigma_loc", s_, {**ref, "sigma_loc": s_}))
    for d_ in [0.2, 2.0, 5.0]:
        design.append(("frame interval", "dt", d_, {**ref, "dt": d_}))
    for lf in [0.12, 0.25, 0.9]:
        design.append(("track count", "label_fraction", lf, {**ref, "label_fraction": lf}))
    for L0 in [np.inf, 400000.0, 100000.0, 20000.0]:
        design.append(("depletion", "lps0", L0, {**ref, "lps0": L0, "kdig": 0.0 if not np.isfinite(L0) else ref["kdig"]}))
    for kd in [0.0015, 0.003]:
        design.append(("kdig size", "kdig", kd, {**ref, "kdig": kd, "koff": ref["koff"] + ref["kdig"] - kd}))
    design.append(("reference", "-", 0, dict(ref)))
    design.append(("N=18", "N", 18, {**ref, "N": 18, "kon": 0.004}))
    for s_ in [0.03, 0.12]:                                       # noise x dt map (with reference values)
        for d_ in [0.2, 5.0]:
            design.append(("map noise x dt", "sigma_loc|dt", f"{s_}|{d_}", {**ref, "sigma_loc": s_, "dt": d_}))
    for lf in [0.12, 0.9]:                                        # tracks x depletion map
        for L0 in [100000.0, 20000.0]:
            design.append(("map tracks x depletion", "label_fraction|lps0", f"{lf}|{L0:.0f}", {**ref, "label_fraction": lf, "lps0": L0}))
    done = set()
    res_path = OUT / "recovery.csv"
    rows = pd.read_csv(res_path).to_dict("records") if res_path.exists() else []
    done = {(r["experiment"], str(r["value"])) for r in rows}
    for i, (name, factor, value, kw) in enumerate(design):
        if (name, str(value)) in done:
            continue
        rows.append(run_one(name, factor, value, SimParams(seed=800 + i, **kw)))
        pd.DataFrame(rows).to_csv(res_path, index=False)
    rec = pd.DataFrame(rows)

    # observability figure: one panel per factor, errors vs factor value
    facs = [("noise", "sigma_loc", r"localisation noise $\sigma$ ($\mu$m)"), ("frame interval", "dt", "frame interval (s)"),
            ("track count", "label_fraction", "labelled tracks"), ("depletion", "lps0", r"depletion $1-c(T)$")]
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5))
    refrow = rec[rec["experiment"] == "reference"]
    for j, (name, fac, xl) in enumerate(facs):
        g = pd.concat([rec[rec["experiment"] == name], refrow])
        if name == "track count":
            x = g["n_tracks"]
        elif name == "depletion":
            x = 1 - g["c_end_true"]
        else:
            x = g["value"].replace({0: ref[fac] if fac in ref else 0}).astype(float)
            x = np.where(g["experiment"] == "reference", ref[fac], x)
        o = np.argsort(np.asarray(x, float))
        x = np.asarray(x, float)[o]; g = g.iloc[o]
        axs[0, j].plot(x, g["exact_acc"], "o-", color=CAT[0], label="exact accuracy")
        axs[0, j].plot(x, g["gain_f1"], "s--", color=CAT[2], label="gain-event F1")
        axs[0, j].set_ylim(0, 1); axs[0, j].set_title(name, fontsize=9)
        for k_, col in [("err_D", CAT[3]), ("err_kon", CAT[0]), ("err_kloss", CAT[1]), ("err_kdig", CAT[7])]:
            axs[1, j].plot(x, g[k_], "o-", color=col, label=k_.replace("err_", ""))
        axs[1, j].set_xlabel(xl)
        if fac in ("sigma_loc", "dt"):
            from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
            for ax_ in (axs[0, j], axs[1, j]):
                ax_.set_xscale("log"); ax_.xaxis.set_major_locator(FixedLocator(sorted(set(np.round(x, 3)))))
                ax_.xaxis.set_major_formatter(ScalarFormatter()); ax_.xaxis.set_minor_locator(NullLocator())
    axs[0, 0].set_ylabel("state / event metric"); axs[1, 0].set_ylabel(r"|log$_{10}$ error|")
    axs[0, 0].legend(fontsize=7); axs[1, 0].legend(fontsize=7)
    fig.suptitle("Observability on simulated movies (heterogeneous CT-HMM + mass balance)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "s8_observability.png"); plt.close(fig)

    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    print(rec[["experiment", "value", "n_tracks", "snr", "c_end_true", "exact_acc", "gain_f1", "err_D", "err_kon",
               "err_kloss", "err_kdig", "kdig_hat", "kdig_true", "p_kdig"]].round(3).to_string(index=False))

if "random" in parts:
    # random-parameter recovery: every rate drawn independently (log-uniform), kdig = 0 in ~1/4 of movies
    fn = OUT / "recovery_random.csv"
    rows = pd.read_csv(fn).to_dict("records") if fn.exists() else []
    rr = np.random.default_rng(88)
    draws = []
    for i in range(14):
        lu = lambda a, b: float(10 ** rr.uniform(np.log10(a), np.log10(b)))
        draws.append(dict(N=6, kon=lu(0.004, 0.02), koff=lu(0.002, 0.012), kdig=0.0 if rr.random() < 0.25 else lu(0.002, 0.012),
                          D_anchor=float(rr.uniform(0.35, 0.75)), delta=0.24, sigma_loc=float(rr.uniform(0.02, 0.06)), dt=1.0,
                          movie_s=3600.0, arrival0=float(rr.uniform(0.15, 0.3)), label_fraction=float(rr.uniform(0.3, 0.9)),
                          p_missing=0.03, het=0.2, het_D=0.2, lps0=lu(20000, 100000)))
    for i, kw in enumerate(draws):
        if i < len(rows):
            continue
        r = run_one("random", "-", i, SimParams(seed=8800 + i, **kw))
        r["koff_true"] = kw["koff"]
        rows.append(r); pd.DataFrame(rows).to_csv(fn, index=False)
    rnd = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 5, figsize=(17, 3.6))
    for j, (k_, eps) in enumerate([("D", 1e-3), ("kon", 1e-4), ("kloss", 1e-4), ("koff", 1e-4), ("kdig", 1e-4)]):
        t = rnd[f"{k_}_true"].astype(float); e = rnd[f"{k_}_hat"].astype(float).clip(lower=0)
        tt, ee = t + eps, e + eps
        axs[j].scatter(tt, ee, s=18, color=CAT[j % 8], edgecolor="white", lw=0.5)
        lo, hi = min(tt.min(), ee.min()) * 0.7, max(tt.max(), ee.max()) * 1.4
        axs[j].plot([lo, hi], [lo, hi], "--", color=TEXT2, lw=0.8); axs[j].set_xscale("log"); axs[j].set_yscale("log")
        from matplotlib.ticker import NullFormatter
        axs[j].xaxis.set_minor_formatter(NullFormatter()); axs[j].yaxis.set_minor_formatter(NullFormatter())
        err = np.mean(np.abs(np.log10(ee / tt)))
        axs[j].set_title(f"{k_}: mean |log10 err| {err:.3f}", fontsize=9)
        axs[j].set_xlabel(f"true {k_}" + (" + 1e-4" if eps == 1e-4 else " + 1e-3")); axs[j].set_ylabel("estimate (same offset)")
    fig.suptitle("Parameter recovery on 14 simulated movies with independently drawn parameters "
                 "(kdig via mass balance with the true LPS0)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "s8_parameter_recovery.png"); plt.close(fig)
    print(rnd[["kon_true", "kon_hat", "kloss_true", "kloss_hat", "kdig_true", "kdig_hat", "p_kdig", "c_end_true",
               "D_true", "D_hat"]].round(4).to_string())

if "ppc" in parts:
    meta = load_all_movies().set_index("movie_id")
    kt = load_kinetics_truth().set_index("movie_id")
    FITS = RESULTS / "fits"
    stats_rows = []
    for m in [m for m in ["SAUJ7P", "X6BIQ3", "FZKVZK", "8PXAOX", "9HV39E", "BWPU3Z"] if (FITS / f"{m}.json").exists()]:
        info = json.load(open(FITS / f"{m}.json"))
        split = info["split"]
        obs = load_tracks(split, m)
        kin = pd.read_csv(RESULTS / "stage7" / "movie_kinetics.csv").set_index("movie_id") if (RESULTS / "stage7" / "movie_kinetics.csv").exists() else None
        kdig = float(kin.loc[m, "kdig"]) if kin is not None and m in kin.index else 0.0
        lps0 = float(kin.loc[m, "LPS0"]) if kin is not None and m in kin.index and kdig > 0 else np.inf
        z = np.load(FITS / f"{m}.npz")
        n_arr = (~z["frame0"]).sum()
        lf = info["label_fraction"]
        sp = SimParams(N=info["N"], kon=float(kin.loc[m, "kon"]) if kin is not None and m in kin.index else info["u"][0], koff=max(info["kloss"] - kdig, 1e-5), kdig=kdig, D_anchor=info["D_anchor"],
                       delta=info["delta"], sigma_loc=float(np.sqrt(info["sig2"])), dt=info["dt"],
                       movie_s=info["n_frames"] * info["dt"], arrival0=n_arr / lf / (info["n_frames"] * info["dt"]),
                       label_fraction=lf, p_missing=float(pd.read_csv(RESULTS / "stage1" / "movie_qc.csv").set_index("movie_id").loc[m, "frac_steps_gap"]),
                       het=0.2, het_D=0.24, lps0=lps0, seed=900)
        sim, _ = simulate_movie(sp)
        fr = pd.read_parquet(FITS / f"{m}_rows.parquet")
        obs = obs.merge(fr[["track_id", "frame", "k_map"]], on=["track_id", "frame"])
        obs["bonds_inf"] = obs["k_map"]
        # like-for-like: same minimum track length as the data, and states of the simulated movie inferred with the
        # same CT-HMM (fitted parameters of the observed movie) instead of the simulator's true states
        Lmin = int(obs.groupby("track_id").size().min())
        keep = sim.groupby("track_id")["frame"].transform("size") >= Lmin
        sim = sim[keep].reset_index(drop=True)
        from phagekin.hmm import decode_ct
        md_s = MovieData(sim, info["dt"], info["n_frames"], NB)
        p_fit = CTParams(N=info["N"], dt=info["dt"], A=info["A"], delta=info["delta"], sig2=info["sig2"],
                         u=np.array(info["u"]), kloss=info["kloss"], s_grid=np.array(info["s_grid"]),
                         s_prior=np.array(info["s_prior"]))
        dec = decode_ct(md_s, p_fit, BUDGET)
        sim = md_s.df.copy(); sim["bonds_inf"] = dec["k_map"]
        fig, axs = plt.subplots(2, 4, figsize=(15, 6.5))
        for lab, d, col in [("observed (states inferred)", obs, CAT[0]), ("simulated from fit (states inferred)", sim, CAT[1])]:
            s = add_steps(d)
            v = np.log10(s["dr2"].dropna().clip(lower=1e-6) / (4 * info["dt"]))
            axs[0, 0].hist(v, bins=60, density=True, histtype="step", color=col, lw=1.3, label=lab)
            L = d.groupby("track_id").size()
            axs[0, 1].hist(np.log10(L), bins=40, density=True, histtype="step", color=col, lw=1.3)
            occ = d["bonds_inf"].value_counts(normalize=True).sort_index()
            axs[0, 2].plot(occ.index, occ.values, "o-", color=col)
            ff = d.groupby("track_id")["frame"].min() * info["dt"] / 60
            axs[0, 3].hist(ff[ff > 0], bins=24, density=True, histtype="step", color=col, lw=1.3)
            s["kp"] = s.groupby("track_id")["bonds_inf"].shift(1)
            ch = s[s["kp"].notna()]
            seg = (ch["bonds_inf"] != ch["kp"]).groupby(ch["track_id"]).cumsum()
            dw = ch.groupby([ch["track_id"], seg]).size() * info["dt"]
            axs[1, 0].hist(np.log10(dw), bins=40, density=True, histtype="step", color=col, lw=1.3)
            dk = (ch["bonds_inf"] - ch["kp"]).value_counts(normalize=True).sort_index()
            axs[1, 1].plot(dk.index, np.log10(dk.values), "o-", color=col)
            last = d.groupby("track_id").agg(k=("bonds_inf", "last"), f=("frame", "last"))
            term = last[last["f"] < info["n_frames"] - 4]["k"].value_counts(normalize=True).sort_index()
            axs[1, 2].plot(term.index, term.values, "o-", color=col)
            occt = d.groupby(pd.cut(d["frame"] * info["dt"] / 60, 12), observed=True)["bonds_inf"].mean()
            axs[1, 3].plot(np.arange(12), occt.values, "o-", color=col)
            stats_rows.append(dict(movie_id=m, source=lab, median_step=np.median(10 ** v), n_tracks=len(L),
                                   median_len=L.median(), mean_k=d["bonds_inf"].mean(), median_dwell=np.median(dw),
                                   frac_term_k1=float(term.get(1, 0)), frac_censored=float(np.mean(last["f"] >= info["n_frames"] - 4))))
        titles = [r"log$_{10}$ $\Delta r^2/4\Delta t$", r"log$_{10}$ track length", "state occupancy", "arrival time (min)",
                  r"log$_{10}$ dwell time (s)", r"log$_{10}$ P($\Delta k$ per frame)", "terminal state (early ends)", "mean k vs time (bins)"]
        for ax, t in zip(axs.flat, titles):
            ax.set_title(t, fontsize=9)
        axs[0, 0].legend(fontsize=7)
        fig.suptitle(f"Posterior predictive check: {m}", fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / f"s8_ppc_{m}.png"); plt.close(fig)
        print(m, "done", flush=True)
    pd.DataFrame(stats_rows).to_csv(OUT / "ppc_summary.csv", index=False)
    print(pd.DataFrame(stats_rows).round(3).to_string(index=False))
