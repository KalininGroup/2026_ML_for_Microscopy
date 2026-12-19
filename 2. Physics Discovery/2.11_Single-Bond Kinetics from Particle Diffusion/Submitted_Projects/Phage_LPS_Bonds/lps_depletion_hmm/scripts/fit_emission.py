"""WP2: the emission law from the true bond counts of examples_bonds.

    scripts/py scripts/fit_emission.py --boot 200 --jobs 20 --write-constants

Items of docs/04-technical-plan.md § 6, WP2 (all in-sample: three example movies with truth):
  1. ladder laws per movie and pooled (marginal likelihood over the particle mobility scale),
     track bootstrap (seed 2611) of the shape, the scale and the log-likelihood differences;
  2. leave-one-movie-out δ;
  3. particle mobility scale: prior shape, τ_D, dependence on track length, landing time, mean k;
  4. particle spread of the binding and loss rates (τ_on, τ_loss) and correlations with s;
  5. positional noise by bond level;
  6. D_anchor against D(1): predicted first-step D of the examples_kinetics movies from their
     true rates and the fitted ladder, against the measured one;
  plus a check found on the way: a linear drift of the mobility over the movie (1d).
Item 7 (free δ on unlabelled movies) needs the HMM of WP3.

Outputs: results/tables/emission_models.md, results/tables/emission_fit.json and, with
--write-constants, the ladder/scale/rate_spread/first_step tables of config/constants.toml.
Models: bondkin.emission, bondkin.spread, bondkin.generator (docstrings). Seeds: bootstrap 2611
(one SeedSequence per resample: [2611, b]).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.stats import chi2, spearmanr
from threadpoolctl import threadpool_limits

import bondkin
from bondkin.constants import CONSTANTS_FILE, load_constants, write_constants
from bondkin.emission import (
    bootstrap_weights, fit_emission, scale_posterior, track_components, type_table,
)
from bondkin.generator import expected_first_step_d
from bondkin.ladder import LAWS, free_law, ladder
from bondkin.nuisance import estimate_nuisance, lag1_noise_by_level
from bondkin.prep import prepare_movie
from bondkin.provenance import code_version, now_utc
from bondkin.spread import fit_spread, posterior_mean_gamma, track_rate_stats

SEED = 2611
N = 6
OUT_MD = bondkin.REPO_ROOT / "results" / "tables" / "emission_models.md"
OUT_JSON = bondkin.REPO_ROOT / "results" / "tables" / "emission_fit.json"
BOOT_LAWS = ("k_plus_delta", "power", "one_over_k")


def load_examples():
    movies = bondkin.load_movies("examples_bonds")
    data = {}
    for _, m in movies.iterrows():
        st = prepare_movie("examples_bonds", m.movie_id)
        nu = estimate_nuisance(st)
        data[m.movie_id] = {
            "steps": st, "nuisance": nu, "condition": m.condition_id, "particle": m.particle,
            "table": type_table(st, st.bonds, N, nu.sigma2_um2),
        }
    return data


def boot_task(b: int, tables: list, x0: dict, groups: dict) -> dict:
    """One bootstrap resample: per-movie fits of the bootstrap laws, pooled and per-group δ."""
    with threadpool_limits(1):  # one BLAS thread per worker: the workers already fill the cores
        return _boot_task(b, tables, x0, groups)


def _boot_task(b: int, tables: list, x0: dict, groups: dict) -> dict:
    rng = np.random.default_rng([SEED, b])
    w = [bootstrap_weights(t.n_tracks, rng) for t in tables]
    out = {"b": b, "movie": {}, "group": {}}
    for j, t in enumerate(tables):
        res = {}
        for name in BOOT_LAWS:
            f = fit_emission([t], LAWS[name], "lognormal", weights=[w[j]], x0=x0[(t.movie_id, name)])
            res[name] = {"loglik": f.loglik, "scale": f.D_scale[t.movie_id], "shape": f.shape,
                         "tau": f.tau, "D1": f.D1(t.movie_id)}
        out["movie"][t.movie_id] = res
    for g, idx in groups.items():
        f = fit_emission([tables[i] for i in idx], LAWS["k_plus_delta"], "lognormal",
                         weights=[w[i] for i in idx], x0=x0[("group", g)])
        out["group"][g] = {"delta": f.shape["delta"], "tau": f.tau, "loglik": f.loglik}
    return out


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4g}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=200, help="bootstrap resamples (0 = none)")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--write-constants", action="store_true")
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    cmd = "scripts/py scripts/fit_emission.py " + " ".join(argv if argv is not None else sys.argv[1:])
    R: dict = {"created_utc": now_utc(), "code": code_version(), "command": cmd, "seed": SEED}
    md: list[str] = [f"# Emission law (WP2)\n\nGenerated {R['created_utc']} by `{cmd}` "
                     f"(code {R['code']}). In-sample: the three `examples_bonds` movies with their "
                     "true bond counts. Model: `bondkin.emission` (docstring).\n"]

    data = load_examples()
    mids = list(data)
    tables = [data[m]["table"] for m in mids]
    particle = {m: data[m]["particle"] for m in mids}
    md.append("## Movies\n")
    md.append(md_table(pd.DataFrame([{
        "movie": m, "condition": data[m]["condition"], "particle": particle[m],
        "tracks": data[m]["table"].n_tracks, "steps used": data[m]["table"].n_steps_used,
        "steps with abs(dk) >= 2 (left out)": data[m]["table"].n_steps_excluded,
        "sigma2 um2 (lag-1)": data[m]["nuisance"].sigma2_raw_um2,
        "sigma2 se": data[m]["nuisance"].sigma2_se_um2} for m in mids])) + "\n")

    # ---- 1. ladder laws per movie -----------------------------------------------------------
    law_list = [LAWS["k_plus_delta"], LAWS["one_over_k"], LAWS["power"], LAWS["log"], free_law(N)]
    fits: dict = {}
    rows = []
    for m, t in zip(mids, tables):
        for law in law_list:
            f = fit_emission([t], law, "lognormal")
            fits[(m, law.name)] = f
        best = max(fits[(m, law.name)].loglik for law in law_list)
        best_aic = min(fits[(m, law.name)].aic for law in law_list)
        for law in law_list:
            f = fits[(m, law.name)]
            rows.append({"movie": m, "particle": particle[m], "law": law.name, "params": f.n_params,
                         "logL - best": f.loglik - best, "AIC - best": f.aic - best_aic,
                         "scale um2/s": f.D_scale[m], "D(1) um2/s": f.D1(m),
                         "shape": ", ".join(f"{k}={v:.3f}" for k, v in f.shape.items()) or "-",
                         "tau_D": f.tau, "converged": f.converged})
    laws_df = pd.DataFrame(rows)
    R["laws"] = rows
    md.append("## 1. Ladder laws per movie (lognormal mobility-scale prior)\n")
    md.append("`params` counts the scale, the shape and τ_D. Higher logL is better; AIC = 2·params − 2·logL.\n")
    md.append(md_table(laws_df) + "\n")
    free_rows = []
    for m in mids:
        lv = np.array(fits[(m, "free")].levels[m])
        kd = fits[(m, "k_plus_delta")]
        free_rows.append({"movie": m, **{f"D1/D{k}": lv[0] / lv[k - 1] for k in range(2, N + 1)},
                          "k+delta predicts D1/D6": (N + kd.shape["delta"]) / (1 + kd.shape["delta"])})
    md.append("Free levels (one D per k), ratios D(1)/D(k); under k + δ, D(1)/D(k) = (k + δ)/(1 + δ):\n")
    md.append(md_table(pd.DataFrame(free_rows), "{:.3f}") + "\n")

    # ---- priors of the mobility scale --------------------------------------------------------
    rows = []
    for m, t in zip(mids, tables):
        pf = {p: fit_emission([t], LAWS["k_plus_delta"], p) for p in ("none", "lognormal", "gamma", "uniform")}
        top = max(f.loglik for f in pf.values())
        for p, f in pf.items():
            rows.append({"movie": m, "prior": p, "logL - best": f.loglik - top,
                         "tau_D": f.tau if f.tau is not None else float("nan"),
                         "delta": f.shape["delta"], "D_anchor um2/s": f.D_scale[m]})
    prior_df = pd.DataFrame(rows)
    R["priors"] = rows
    md.append("## 3a. Shape of the mobility-scale prior (law k + δ)\n")
    md.append(md_table(prior_df) + "\n")

    # ---- pooled fits and gate G1 ---------------------------------------------------------------
    groups = {"all": list(range(len(mids)))}
    for p in sorted(set(particle.values())):
        groups[p] = [i for i, m in enumerate(mids) if particle[m] == p]
    pooled = {g: fit_emission([tables[i] for i in idx], LAWS["k_plus_delta"], "lognormal")
              for g, idx in groups.items()}
    ll_movie = sum(fits[(m, "k_plus_delta")].loglik for m in mids)
    ll_type = sum(pooled[p].loglik for p in groups if p != "all")
    n_types = len(groups) - 1
    lr = {
        "per-movie vs shared": (ll_movie - pooled["all"].loglik, len(mids) - 1),
        "per-particle vs shared": (ll_type - pooled["all"].loglik, n_types - 1),
        "per-movie vs per-particle": (ll_movie - ll_type, len(mids) - n_types),
    }
    R["pooled"] = {g: {"delta": f.shape["delta"], "tau": f.tau, "loglik": f.loglik,
                       "D_anchor": f.D_scale} for g, f in pooled.items()}
    R["lr_tests"] = {k: {"delta_logL": v[0], "df": v[1],
                         "p": float(chi2.sf(2 * v[0], v[1])) if v[1] > 0 else float("nan")}
                     for k, v in lr.items()}

    # ---- 2. leave one movie out ------------------------------------------------------------------
    rows = []
    for i, m in enumerate(mids):
        rest = [tables[j] for j in range(len(mids)) if j != i]
        f_rest = fit_emission(rest, LAWS["k_plus_delta"], "lognormal")
        d_lomo = f_rest.shape["delta"]
        f_held = fit_emission([tables[i]], LAWS["k_plus_delta"], "lognormal", fixed_shape=np.array([d_lomo]))
        own = fits[(m, "k_plus_delta")]
        rows.append({"held-out movie": m, "particle": particle[m], "delta from the others": d_lomo,
                     "own delta": own.shape["delta"], "logL(own) - logL(LOMO delta)": own.loglik - f_held.loglik,
                     "D_anchor at LOMO delta": f_held.D_scale[m], "D_anchor at own delta": own.D_scale[m]})
    lomo_df = pd.DataFrame(rows)
    R["lomo"] = rows

    # ---- 1d. drift of the mobility over the movie (300-s time bins) -------------------------------
    ttabs = {m: type_table(data[m]["steps"], data[m]["steps"].bonds, N, data[m]["nuisance"].sigma2_um2,
                           time_bin_s=300.0) for m in mids}
    rows = []
    for m in mids:
        fd = fit_emission([ttabs[m]], LAWS["k_plus_delta"], "lognormal", drift=True)
        f0 = fits[(m, "k_plus_delta")]
        beta = fd.drift_per_h[m]
        rows.append({"movie": m, "particle": particle[m], "drift beta per h": beta,
                     "logL(drift) - logL(none)": fd.loglik - f0.loglik,
                     "delta with drift": fd.shape["delta"], "delta without": f0.shape["delta"],
                     "D_anchor mid-movie (drift)": fd.D_scale[m], "D_anchor at t=0 (drift)": fd.D_scale[m] * (1 - 0.5 * beta),
                     "D_anchor (no drift)": f0.D_scale[m], "tau_D with drift": fd.tau})
    drift_type = {}
    for p_ in sorted(set(particle.values())):
        idx = [m for m in mids if particle[m] == p_]
        fd = fit_emission([ttabs[m] for m in idx], LAWS["k_plus_delta"], "lognormal", drift=True)
        drift_type[p_] = fd.shape["delta"]
    drift_df = pd.DataFrame(rows)
    R["drift"] = {"per_movie": rows, "delta_by_particle_with_drift": drift_type}

    # ---- bootstrap -------------------------------------------------------------------------------
    boot = []
    if args.boot > 0:
        x0 = {}
        for m in mids:
            for name in BOOT_LAWS:
                f = fits[(m, name)]
                sh = [f.shape[k] for k in LAWS[name].shape_names]
                x0[(m, name)] = np.array([np.log(f.D_scale[m]), *sh, np.log(f.tau)])
        for g, f in pooled.items():
            x0[("group", g)] = np.array([*np.log([f.D_scale[mids[i]] for i in groups[g]]),
                                         f.shape["delta"], np.log(f.tau)])
        t0 = time.perf_counter()
        boot = Parallel(n_jobs=args.jobs)(delayed(boot_task)(b, tables, x0, groups)
                                          for b in range(args.boot))
        R["boot_seconds"] = time.perf_counter() - t0
    bs_rows = []
    for m in mids:
        f = fits[(m, "k_plus_delta")]
        r = {"movie": m, "particle": particle[m], "delta": f.shape["delta"],
             "D_anchor um2/s": f.D_scale[m], "D(1) um2/s": f.D1(m), "D(1)/D_anchor": 1 / (1 + f.shape["delta"]),
             "tau_D": f.tau}
        if boot:
            d = np.array([bb["movie"][m]["k_plus_delta"]["shape"]["delta"] for bb in boot])
            da = np.array([bb["movie"][m]["k_plus_delta"]["scale"] for bb in boot])
            tau = np.array([bb["movie"][m]["k_plus_delta"]["tau"] for bb in boot])
            dp = np.array([bb["movie"][m]["k_plus_delta"]["loglik"] - bb["movie"][m]["power"]["loglik"] for bb in boot])
            dk = np.array([bb["movie"][m]["k_plus_delta"]["loglik"] - bb["movie"][m]["one_over_k"]["loglik"] for bb in boot])
            r.update({"delta se": d.std(ddof=1), "delta 95% CI": f"{np.quantile(d, .025):.3f}-{np.quantile(d, .975):.3f}",
                      "D_anchor se": da.std(ddof=1), "tau_D se": tau.std(ddof=1),
                      "logL(k+d) - logL(power), median [2.5%]": f"{np.median(dp):.1f} [{np.quantile(dp, .025):.1f}]",
                      "share k+d beats power": float(np.mean(dp > 0)),
                      "logL(k+d) - logL(1/k), median [2.5%]": f"{np.median(dk):.1f} [{np.quantile(dk, .025):.1f}]"})
        bs_rows.append(r)
    bs_df = pd.DataFrame(bs_rows)
    R["per_movie_k_plus_delta"] = bs_rows
    group_rows = []
    for g, f in pooled.items():
        r = {"group": g, "movies": ", ".join(mids[i] for i in groups[g]), "delta": f.shape["delta"], "tau_D": f.tau}
        if boot:
            d = np.array([bb["group"][g]["delta"] for bb in boot])
            tau = np.array([bb["group"][g]["tau"] for bb in boot])
            r.update({"delta se": d.std(ddof=1), "delta 95% CI": f"{np.quantile(d, .025):.3f}-{np.quantile(d, .975):.3f}",
                      "tau_D se": tau.std(ddof=1)})
        group_rows.append(r)
    group_df = pd.DataFrame(group_rows)
    R["groups"] = group_rows
    md.append(f"## 1b. Law k + δ per movie, with the track bootstrap ({args.boot} resamples, seed {SEED})\n")
    md.append(md_table(bs_df) + "\n")
    md.append("## 1c. Pooled δ (shared within a group; D_anchor per movie) and likelihood-ratio tests (gate G1)\n")
    md.append(md_table(group_df) + "\n")
    md.append(md_table(pd.DataFrame([{"test": k, "delta logL": v["delta_logL"], "df": v["df"], "p (chi2)": v["p"]}
                                     for k, v in R["lr_tests"].items()])) + "\n")
    md.append("## 2. Leave one movie out\n")
    md.append(md_table(lomo_df) + "\n")
    md.append("## 1d. Linear drift of the mobility over the movie (D × (1 + β·(t − T/2)), β per movie, 300-s bins)\n")
    md.append(md_table(drift_df) + "\n")
    md.append("δ per particle type with the drift term: " + ", ".join(f"{k} {v:.3f}" for k, v in drift_type.items()) + "\n")

    # ---- 3b. mobility scale per track ----------------------------------------------------------
    rows, scale_tracks = [], {}
    for m, t in zip(mids, tables):
        f = fits[(m, "k_plus_delta")]
        C, A, B = track_components(t, np.array(f.levels[m]))
        post, post_sd = scale_posterior(C, A, B, "lognormal", f.tau)
        mle = B / C
        st = data[m]["steps"]
        mean_k = np.bincount(st.track_index, weights=st.bonds, minlength=st.n_tracks) / st.n_pos
        keep_tr = np.isin(st.track_ids, t.track_ids)
        mean_k = mean_k[keep_tr]
        long = C >= 100
        var_mle = mle[long].var(ddof=1) - np.mean(mle[long] ** 2 / C[long])
        rho_len = spearmanr(np.log(C[long]), mle[long])
        rho_land = spearmanr(t.track_first_frame[long], mle[long])
        rho_k = spearmanr(mean_k[long], mle[long])
        rows.append({"movie": m, "tracks >= 100 steps": int(long.sum()), "tau_D (fit)": f.tau,
                     "sd of MLE s, deconvolved": float(np.sqrt(max(var_mle, 0))),
                     "rho(s, log steps)": rho_len.statistic, "p": rho_len.pvalue,
                     "rho(s, landing frame)": rho_land.statistic, "p ": rho_land.pvalue,
                     "rho(s, mean k)": rho_k.statistic, "p  ": rho_k.pvalue,
                     "s quantiles 5/50/95% (posterior means)": "/".join(f"{q:.2f}" for q in np.quantile(post, [.05, .5, .95]))})
        scale_tracks[m] = pd.DataFrame({"track_id": t.track_ids, "s_post": post, "s_mle": mle, "steps": C})
    scale_df = pd.DataFrame(rows)
    R["scale_checks"] = rows
    md.append("## 3b. Mobility scale per track (MLE s = B/C is unbiased at any length; Spearman ρ on tracks with ≥ 100 steps)\n")
    md.append(md_table(scale_df, "{:.3g}") + "\n")

    # ---- 4. rate spread --------------------------------------------------------------------------
    stats_all = []
    rows = []
    for m in mids:
        st = data[m]["steps"]
        s = track_rate_stats(st, st.bonds, N)
        s["movie"] = m
        stats_all.append(s)
        for col in ("up", "loss"):
            fp = fit_spread(s[f"n_{col}"], s[f"mu_{col}"], "poisson")
            for p in ("gamma", "uniform"):
                fs = fit_spread(s[f"n_{col}"], s[f"mu_{col}"], p)
                rows.append({"movie": m, "rate": col, "prior": p, "tau": fs.tau, "multiplier m": fs.multiplier,
                             "logL - Poisson": fs.loglik - fp.loglik, "tracks": fs.n_tracks, "events": fs.events})
    sa = pd.concat(stats_all, ignore_index=True)
    for col in ("up", "loss"):
        fp = fit_spread(sa[f"n_{col}"], sa[f"mu_{col}"], "poisson")
        for p in ("gamma", "uniform"):
            fs = fit_spread(sa[f"n_{col}"], sa[f"mu_{col}"], p)
            r = {"movie": "pooled", "rate": col, "prior": p, "tau": fs.tau, "multiplier m": fs.multiplier,
                 "logL - Poisson": fs.loglik - fp.loglik, "tracks": fs.n_tracks, "events": fs.events}
            if args.boot > 0:
                taus = []
                for b in range(args.boot):
                    rng = np.random.default_rng([SEED, 10_000 + b])
                    w = bootstrap_weights(len(sa), rng)
                    taus.append(fit_spread(sa[f"n_{col}"], sa[f"mu_{col}"], p, weights=w).tau)
                r["tau se"] = float(np.std(taus, ddof=1))
            rows.append(r)
    spread_df = pd.DataFrame(rows)
    R["rate_spread"] = rows
    pooled_gamma = {r["rate"]: r for r in rows if r["movie"] == "pooled" and r["prior"] == "gamma"}
    # correlations between the per-track multipliers (posterior means) and s
    corr_rows = []
    for m in mids:
        s = sa[sa.movie == m].merge(scale_tracks[m], on="track_id")
        ok = (s.mu_up >= 5) & (s.mu_loss >= 5) & (s.steps >= 100)
        u = posterior_mean_gamma(s.n_up, s.mu_up, pooled_gamma["up"]["tau"], pooled_gamma["up"]["multiplier m"])
        v = posterior_mean_gamma(s.n_loss, s.mu_loss, pooled_gamma["loss"]["tau"], pooled_gamma["loss"]["multiplier m"])
        r_uv, r_us, r_vs = spearmanr(u[ok], v[ok]), spearmanr(u[ok], s.s_mle[ok]), spearmanr(v[ok], s.s_mle[ok])
        corr_rows.append({"movie": m, "tracks": int(ok.sum()), "rho(u, v)": r_uv.statistic, "p": r_uv.pvalue,
                          "rho(u, s)": r_us.statistic, "p ": r_us.pvalue, "rho(v, s)": r_vs.statistic, "p  ": r_vs.pvalue})
    corr_df = pd.DataFrame(corr_rows)
    R["rate_correlations"] = corr_rows
    md.append("## 4. Particle spread of the rates (true path; kon pooled per 600-s bin, kloss per movie)\n")
    md.append(md_table(spread_df) + "\n")
    md.append("Correlations of the per-track multipliers (gamma posterior means) with each other and with the mobility scale (tracks with ≥ 5 expected events of each kind and ≥ 100 steps):\n")
    md.append(md_table(corr_df, "{:.3g}") + "\n")

    # ---- 5. noise by level ----------------------------------------------------------------------
    rows = []
    for m in mids:
        st = data[m]["steps"]
        nb = lag1_noise_by_level(st, st.bonds, N)
        nb["movie"] = m
        ok = nb.n_pairs >= 10
        w = 1 / nb.se_um2[ok] ** 2
        X = np.c_[np.ones(ok.sum()), nb.k[ok]]
        cov = np.linalg.inv(X.T @ (w.to_numpy()[:, None] * X))
        beta = cov @ X.T @ (w * nb.sigma2_um2[ok])
        rows.append({"movie": m, **{f"sigma2(k={int(r.k)})": r.sigma2_um2 for r in nb.itertuples()},
                     "slope per bond": beta[1], "slope se": float(np.sqrt(cov[1, 1]))})
    allk = pd.concat([lag1_noise_by_level(data[m]["steps"], data[m]["steps"].bonds, N) for m in mids])
    allk = allk[allk.n_pairs >= 10]
    allk["w"] = 1 / allk.se_um2 ** 2
    pk = allk.groupby("k").apply(lambda g: pd.Series({
        "sigma2_um2": float((g.w * g.sigma2_um2).sum() / g.w.sum()), "se_um2": float(1 / np.sqrt(g.w.sum()))}),
        include_groups=False)
    rows.append({"movie": "pooled (inverse-variance)", **{f"sigma2(k={int(k)})": r.sigma2_um2 for k, r in pk.iterrows()},
                 "slope per bond": float("nan"), "slope se": float("nan")})
    rows.append({"movie": "pooled se", **{f"sigma2(k={int(k)})": r.se_um2 for k, r in pk.iterrows()},
                 "slope per bond": float("nan"), "slope se": float("nan")})
    noise_df = pd.DataFrame(rows)
    R["noise_by_k"] = rows
    md.append("## 5. Positional noise by bond level (lag-1 covariance, µm² per axis; one-frame step pairs at constant k)\n")
    md.append(md_table(noise_df, "{:.2e}") + "\n")

    # ---- 6. D_anchor against D(1): first-step check on examples_kinetics -----------------------
    truth = bondkin.load_kinetics_truth().set_index("movie_id")
    delta_of = {g: pooled[g].shape["delta"] for g in groups}
    rows = []
    for _, m in bondkin.load_movies("examples_kinetics").iterrows():
        st = prepare_movie("examples_kinetics", m.movie_id)
        nu = estimate_nuisance(st)
        tr = truth.loc[m.movie_id]
        kl = tr.koff + tr.kdig
        meas = nu.D_first_um2_s / tr.D_anchor
        se = nu.D_first_se_um2_s / tr.D_anchor

        def pred(delta):
            return expected_first_step_d(N, tr.kon, kl, ladder(1.0, N, delta), m.dt_s, nu.p_gap)

        d_type = delta_of.get(m.particle, delta_of["all"])
        try:
            d_impl = brentq(lambda d: pred(d) - meas, -0.5, 3.0)
            d_lo = brentq(lambda d: pred(d) - (meas + se), -0.5, 3.0)
            d_hi = brentq(lambda d: pred(d) - (meas - se), -0.5, 3.0)
        except ValueError:
            d_impl = d_lo = d_hi = float("nan")
        rows.append({"movie": m.movie_id, "condition": m.condition_id, "particle": m.particle,
                     "measured D_first/D_anchor": meas, "se": se,
                     "predicted, delta of its particle": pred(d_type), "z": (meas - pred(d_type)) / se,
                     "predicted, pooled delta": pred(delta_of["all"]),
                     "1/(1+delta) (no second bond)": 1 / (1 + d_type),
                     "delta implied by the measurement": d_impl, "implied delta, +-1 se": f"{d_lo:.3f}..{d_hi:.3f}"})
    first_df = pd.DataFrame(rows)
    R["first_step"] = rows
    md.append("## 6. Is D_anchor the ladder constant? First-step D of examples_kinetics against the prediction from the true rates and the fitted δ\n")
    md.append("Prediction: `generator.expected_first_step_d` (landing uniform in the frame before the first position, second bonds during the first step, mean mobility scale 1). Measured: noise-corrected mean first-step D over the true D_anchor (`nuisance.first_step_d`).\n")
    md.append(md_table(first_df, "{:.3f}") + "\n")

    R["seconds"] = time.perf_counter() - t_start
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md) + f"\nTotal run time {R['seconds']:.0f} s.\n")
    OUT_JSON.write_text(json.dumps(R, indent=1, default=float) + "\n")
    print("\n".join(md))
    print(f"wrote {OUT_MD.relative_to(bondkin.REPO_ROOT)} and {OUT_JSON.relative_to(bondkin.REPO_ROOT)} "
          f"in {R['seconds']:.0f} s")

    if args.write_constants:
        c = load_constants()
        src = f"{cmd} (code {R['code']}, {R['created_utc']}); results/tables/emission_models.md"
        g_rows = {r["group"]: r for r in group_rows}
        c["ladder"] = {
            "law": "k_plus_delta", "delta": pooled["all"].shape["delta"],
            "delta_se": float(g_rows["all"].get("delta se", float("nan"))),
            "status": "fitted (WP2), in-sample: examples_bonds with the true k",
            "source": src,
            "note": "Gate G1: see delta_by_particle and docs/07 § 1 item 3. delta = pooled over the three bond examples (use when the particle type is unknown).",
            "delta_by_particle": {p: pooled[p].shape["delta"] for p in groups if p != "all"},
            "delta_se_by_particle": {p: float(g_rows[p].get("delta se", float("nan"))) for p in groups if p != "all"},
        }
        c["scale"] = {
            "prior": "lognormal", "tau_D": pooled["all"].tau,
            "tau_D_se": float(g_rows["all"].get("tau_D se", float("nan"))),
            "grid_log_s": [-1.2, 1.2, 961],
            "status": "fitted (WP2), in-sample", "source": src,
        }
        c["rate_spread"] = {
            "prior": "gamma", "tau_on": pooled_gamma["up"]["tau"],
            "tau_on_se": float(pooled_gamma["up"].get("tau se", float("nan"))),
            "tau_loss": pooled_gamma["loss"]["tau"],
            "tau_loss_se": float(pooled_gamma["loss"].get("tau se", float("nan"))),
            "status": "fitted (WP2), in-sample; counts from the true path at frame resolution", "source": src,
        }
        fs = c.get("first_step", {})
        fs.update({
            "model": "bondkin.generator.expected_first_step_d with the movie's rates and ladder",
            "kinetics_measured_ratio": [float(r["measured D_first/D_anchor"]) for r in rows],
            "kinetics_movies": [r["movie"] for r in rows],
            "status": "ratio_to_D_anchor: provisional constant used by the v0 baseline only; WP3 initialises D_anchor with the model",
        })
        c["first_step"] = fs
        write_constants(c, CONSTANTS_FILE)
        print(f"updated {CONSTANTS_FILE.relative_to(bondkin.REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
