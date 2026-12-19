"""WP7: class hierarchy over f = kdig/kloss, score-aware decisions, twin bias correction, intervals.

    scripts/py scripts/run_hierarchy.py --profiles v2c v4p18 --base v4dec --out v5

Model (bondkin.hierarchy, 07 § 7 item 3): each movie's binding-clock profile (WP5; later
--profiles versions override earlier ones for the same movie) gives log M_m(f), integrated over
the L_ref posterior of WP5 (data/processed/lref_posterior.csv, written by
kdig_from_profiles.py). A profile computed at another N than the base fit (test movies whose N
WP6 changed and whose N = 18 profile is not in yet) carries no information on f (flat M_m).
Classes: condition_id in data/ and the examples; WP6 probabilities for test movies
(data/processed/test_classes.csv), whose rel_lps_conc follows the class. Empirical Bayes over
(π, μ0, s_μ, τ, ε) on data/ + test/ movies; the six example movies are left out of the fit and
predicted like new movies of their known class (their scores stay honest about the hierarchy;
L_ref is still calibrated on two of them, WP5).

Answers (bondkin.decide, 07 § 9): (koff, kdig) = the pair minimising the expected summed score
loss under the posterior of f; kon and kloss = posterior medians in log of the profile's
re-fitted values over (L_ref, f); D_anchor from the base fit. Bias correction (gate G7,
07 § 9.3): a parameter is corrected only where the twins show a bias beyond 2 standard errors
with one sign across twins — per class for kon and kloss (depletion twins of WP5 and of the
WP8 hard settings, results/tables/depletion_twin_{conv,hard*}_rows.csv: the profile pipeline
itself), per class for D_anchor where a WP8 hard-setting twin exists
(results/tables/twin_hard{,_more}_rows.csv, free δ), otherwise globally (WP4 twins,
results/tables/twin_examples_fits.csv). 90 % intervals: posterior quantiles,
widened in quadrature by the twins' spread for kon, kloss and D_anchor; koff = (1 − f)·kloss and
kdig = f·kloss take their quantiles from the joint posterior of (f, kloss), so that they carry
the uncertainty of kloss too (a movie answered kdig = 0 has the koff interval of its kloss), and
their non-zero bounds are widened by the twins' kloss spread.

--twins: the depletion twins (truth known) are answered with the hyperparameters fitted on the
real movies, the L_ref posterior moved to each twin's true L0 (same relative width), to measure
kdig/koff errors and interval coverage; the WP5 interim prior (π0 = 0.25, uniform f) is scored
alongside. Deterministic (no random numbers). Writes results/tables/hierarchy_<out>.md,
results/tables/kinetics_<out>.csv and the prediction store data/processed/predictions/<out>/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp

import bondkin
from bondkin.decide import EPS_D, EPS_RATE, decide_pair, interval, log_err, weighted_quantile
from bondkin.hierarchy import (F_GRID, MU_GRID, class_posteriors, class_prior_f, fit_hyper,
                               movie_f_loglik, movie_posterior)
from bondkin.provenance import code_version, now_utc
from kdig_from_profiles import at, fine_profile, load_profiles

TABLES = bondkin.REPO_ROOT / "results" / "tables"
Z90 = 1.6449
PI0_INTERIM = 0.25
L_SUB = slice(None, None, 10)


def l_posterior():
    lp = pd.read_csv(bondkin.PROCESSED_DIR / "lref_posterior.csv")
    L = lp.L_ref.to_numpy()[L_SUB]
    ll = lp.ll_joint.to_numpy()[L_SUB]
    w = np.exp(ll - ll[np.isfinite(ll)].max())
    w = np.where(np.isfinite(w), w, 0.0)
    keep = w > 1e-12
    return L[keep], w[keep] / w[keep].sum()


def _g7(x: pd.Series) -> tuple[float, float, bool]:
    """Mean, se and the G7 verdict (|mean| > 2 se and one sign across twins) of log10 errors."""
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    return m, se, bool(len(x) >= 3 and abs(m) > 2 * se and (np.all(x > 0) or np.all(x < 0)))


def twin_bias() -> dict:
    """G7: per-class (kon, kloss) log10 bias of the profile pipeline on the depletion twins
    (WP5 settings and the WP8 hard settings), per-class D_anchor bias of the free-δ fit on the
    WP8 hard-setting twins, and the global D_anchor bias on the WP4 twins (classes without a
    hard twin); a bias is kept only if |mean| > 2 se and every twin of the group has the same
    sign."""
    out = {"kon": {}, "kloss": {}, "D_anchor": {}, "D_anchor_sd_by": {}, "rows": []}
    r = pd.concat([pd.read_csv(f) for f in [TABLES / "depletion_twin_conv_rows.csv",
                                            *sorted(TABLES.glob("depletion_twin_hard*_rows.csv"))]
                   if f.exists()], ignore_index=True)
    r["cls"] = r.setting.str.slice(0, 3)
    r["kon"] = np.log10(r.kon_at_hat / r.kon_true)
    r["kloss"] = np.log10(r.kloss_at_hat / (r.koff_true + r.kdig_true))
    for par in ("kon", "kloss"):
        for g, x in r.groupby("cls")[par]:
            m, se, ok = _g7(x)
            out["rows"].append({"parameter": par, "group": g, "n": len(x), "mean_log10": m,
                                "se": se, "sd": x.std(ddof=1), "applied": ok,
                                "note": "profile pipeline, depletion twins"})
            if ok:
                out[par][g] = m
        out[f"{par}_sd"] = float(r[par].std(ddof=1))
    f = pd.read_csv(TABLES / "twin_examples_fits.csv")
    b = np.log10(f.D_free / f.D_true)
    by = b.groupby(f.movie_id).mean()
    m, se = b.mean(), b.std(ddof=1) / np.sqrt(len(b))
    ok = abs(m) > 2 * se and (np.all(by < 0) or np.all(by > 0))
    out["rows"].append({"parameter": "D_anchor", "group": "all", "n": len(b), "mean_log10": m,
                        "se": se, "sd": b.std(ddof=1), "applied": bool(ok),
                        "note": f"WP4 twins; {int((by < 0).sum())} of {len(by)} templates "
                                "negative"})
    if ok:
        out["D_anchor"]["all"] = float(m)
    out["D_anchor_sd"] = float(b.std(ddof=1))
    hard = [TABLES / f"twin_{t}_rows.csv" for t in ("hard", "hard_more")]
    hard = [pd.read_csv(h) for h in hard if h.exists()]
    if hard:
        h = pd.concat(hard, ignore_index=True)
        for g, x in h.groupby("setting")["err_D"]:
            m, se, ok = _g7(x)
            out["rows"].append({"parameter": "D_anchor", "group": g, "n": len(x),
                                "mean_log10": m, "se": se, "sd": x.std(ddof=1), "applied": ok,
                                "note": "WP8 hard-setting twins (free-δ fit)"})
            out["D_anchor_sd_by"][g] = float(x.std(ddof=1))
            if ok:
                out["D_anchor"][g] = m
    return out


def movie_curves(pr: pd.DataFrame, kl: float, A: float, rels, L, wL):
    """log M(f) per rel value, plus the per-(L, f) log-likelihood for the conditional of L."""
    fine = fine_profile(pr)
    fn = lambda c: at(fine, c)  # noqa: E731
    out = {}
    for rel in rels:
        c = 1.0 - F_GRID[None, :] * kl * A / (L[:, None] * rel)
        lf = fn(c.ravel()).reshape(c.shape) + np.log(wL)[:, None]
        out[rel] = (movie_f_loglik(fn, kl, A, rel, L, wL), lf, c)
    return out


def pair_intervals(log10_kloss, w, level: float = 0.90) -> dict:
    """Central intervals (1/s) of kdig = f·kloss and koff = (1 − f)·kloss under joint weights
    ``w`` (kloss nodes × F_GRID) with ``log10_kloss`` per node (same shape, or one column)."""
    kl = 10 ** np.broadcast_to(log10_kloss, w.shape)
    kd = interval((F_GRID[None, :] * kl).ravel(), w.ravel(), level)
    ko = interval(((1 - F_GRID[None, :]) * kl).ravel(), w.ravel(), level)
    return {"kdig_lo": kd[0], "kdig_hi": kd[1], "koff_lo": ko[0], "koff_hi": ko[1]}


def widen(lo: float, hi: float, ans: float, extra_log10: float) -> tuple[float, float]:
    """Widen the non-zero bounds of (lo, hi) around the answer by ``extra_log10`` in quadrature
    (log10 distances); a bound at exactly 0 stays 0, and the answer is always inside."""
    def side(b, sign):
        if b <= 0:
            return 0.0
        d = sign * np.log10(b / ans) if ans > 0 else 0.0
        return ans * 10 ** (sign * np.hypot(d, extra_log10)) if d > 0 else b * 10 ** (
            sign * extra_log10)
    lo, hi = side(lo, -1), side(hi, +1)
    return min(lo, ans), max(hi, ans)


def answer(post_f, lf, c, pr, kl):
    """Decision and intervals of one movie from its posterior of f and its profile."""
    f_star, el = decide_pair(post_f, F_GRID, kl)
    # joint (L, f): posterior of f times the conditional of L given f
    cond = np.exp(lf - logsumexp(lf, axis=0, keepdims=True))
    cond = np.where(np.isfinite(cond), cond, 0.0)
    w = cond * post_f[None, :]
    w /= w.sum()
    ce = pr.c_end.to_numpy()
    lk = np.interp(c.ravel(), ce, np.log10(pr.kon_per_s.to_numpy()))
    ll = np.interp(c.ravel(), ce, np.log10(pr.kloss_per_s.to_numpy()))
    q = [0.05, 0.5, 0.95]
    kon_q = weighted_quantile(lk, w.ravel(), q)
    kl_q = weighted_quantile(ll, w.ravel(), q)
    return {"f_star": f_star, "expected_pair_loss": el, "p_f0": float(post_f[0]),
            "f_median": weighted_quantile(F_GRID, post_f, 0.5),
            "kon_l10": kon_q, "kloss_l10": kl_q, **pair_intervals(ll.reshape(c.shape), w)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profiles", nargs="+", default=["v2c"])
    ap.add_argument("--base", default="v4dec", help="prediction version: bonds, D_anchor, N")
    ap.add_argument("--out", default=None)
    ap.add_argument("--twins", action="store_true", help="also evaluate on the depletion twins")
    args = ap.parse_args(argv)
    if args.out and args.out == args.base:
        raise SystemExit("--out must differ from --base")

    P = {}
    for v in args.profiles:
        P.update(load_profiles(v))
    movies = pd.concat([bondkin.load_movies(s) for s in bondkin.SETS], ignore_index=True)
    movies = movies.set_index("movie_id")
    conds = bondkin.load_conditions()
    classes = list(conds.index)
    rel_g = conds.rel_lps_conc.to_numpy(float)
    base = pd.read_csv(bondkin.PROCESSED_DIR / "predictions" / args.base / "params.csv")
    base = base.set_index("movie_id")
    tc = pd.read_csv(bondkin.PROCESSED_DIR / "test_classes.csv").set_index("movie_id")
    L, wL = l_posterior()

    ids = list(base.index)
    n, G, F = len(ids), len(classes), F_GRID.size
    logM = np.zeros((n, G, F))
    R = np.zeros((n, G))
    info = {}
    for i, m in enumerate(ids):
        s = str(base.loc[m, "set"])
        if s == "test":
            R[i] = tc.loc[m, [f"p_{g}" for g in classes]].to_numpy(float)
        else:
            R[i, classes.index(movies.loc[m, "condition_id"])] = 1.0
        d = P.get(m)
        usable = d is not None and int(d["summary"]["n_sites"]) == int(base.loc[m, "n_binders"])
        if not usable:
            info[m] = {"usable": False}
            continue
        pr = d["profile"].sort_values("c_end")
        j = int(np.argmax(pr.ll_bind.to_numpy()))
        kl = float(pr.kloss_per_s.iloc[j])
        A = float(pr.A_total_bond_s.iloc[0])
        curves = movie_curves(pr, kl, A, sorted(set(rel_g)), L, wL)
        for g in range(G):
            logM[i, g] = curves[rel_g[g]][0]
        info[m] = {"usable": True, "pr": pr, "kl": kl, "A": A, "curves": curves}

    in_fit = np.array([base.loc[m, "set"] in ("data", "test") for m in ids])
    h, terms = fit_hyper(logM[in_fit], R[in_fit])
    fit_index = {m: k for k, m in enumerate(np.array(ids)[in_fit])}
    Rf = R[in_fit]
    cp = class_posteriors(h, terms)
    prior_g = class_prior_f(h, cp)
    mu_mean = cp["w_mu"] @ MU_GRID
    print(f"hyper: π = {h.pi}, μ0 = {h.mu0:.2f}, s_μ = {h.s_mu}, τ = {h.tau}, ε = {h.eps}, "
          f"log L = {h.loglik:.2f}")
    cls_tab = pd.DataFrame({
        "class": classes, "rel_lps_conc": rel_g, "movies_in_fit": R[in_fit].sum(0).round(2),
        "p_zero": cp["p_zero"], "log_bf_zero_vs_cleave": cp["log_bf_zero"],
        "mu_mean": mu_mean, "f_centre": 1 / (1 + np.exp(-mu_mean)),
        "prior_f_median": [weighted_quantile(F_GRID, prior_g[g], 0.5) for g in range(G)]})
    print(cls_tab.round(3).to_string(index=False))

    bias = twin_bias()
    rows = []
    for i, m in enumerate(ids):
        b = base.loc[m]
        s = str(b.set)
        # prior of f per class: the cavity (class evidence without this movie) if it is in the fit
        pg = (class_prior_f(h, class_posteriors(h, terms, fit_index[m], Rf))
              if m in fit_index else prior_g)
        if not info[m]["usable"]:
            # no profile at this N: class prior alone; kon, kloss from the base fit
            post, resp = movie_posterior(np.zeros((G, F)), R[i], pg)
            kl = float(b.kloss)
            f_star, el = decide_pair(post, F_GRID, kl)
            kon_q = np.log10(float(b.kon)) + np.array([-1, 0, 1]) * Z90 * float(b.se_log_kon) / np.log(10)
            kl_q = np.log10(kl) + np.array([-1, 0, 1]) * Z90 * float(b.se_log_kloss) / np.log(10)
            zn = np.linspace(-3.0, 3.0, 25)                # kloss: normal in log (Laplace se)
            wn = np.exp(-0.5 * zn**2)
            a = {"f_star": f_star, "expected_pair_loss": el, "p_f0": float(post[0]),
                 "f_median": weighted_quantile(F_GRID, post, 0.5), "kon_l10": kon_q,
                 "kloss_l10": kl_q,
                 **pair_intervals((np.log10(kl) + zn * float(b.se_log_kloss) / np.log(10))[:, None],
                                  (wn / wn.sum())[:, None] * post[None, :])}
            src = "class prior only (no profile at this N)"
        else:
            post, resp = movie_posterior(logM[i], R[i], pg)
            g_map = int(np.argmax(resp))
            _, lf, c = info[m]["curves"][rel_g[g_map]]
            a = answer(post, lf, c, info[m]["pr"], info[m]["kl"])
            src = "profile x class hierarchy"
        g_map = int(np.argmax(resp))
        cls = classes[g_map]
        # G7 corrections (log10): per class for kon/kloss; D_anchor per class, else global
        dkon = bias["kon"].get(cls, 0.0)
        dkl = bias["kloss"].get(cls, 0.0)
        dD = bias["D_anchor"].get(cls, bias["D_anchor"].get("all", 0.0))
        kon_c = a["kon_l10"] - dkon
        kl_c = a["kloss_l10"] - dkl
        kloss = 10 ** kl_c[1]
        kon = 10 ** kon_c[1]
        f_star = a["f_star"]
        D = float(b.D_anchor) * 10 ** (-dD)
        hw_kon = np.hypot((kon_c[2] - kon_c[0]) / 2, Z90 * bias["kon_sd"])
        hw_kl = np.hypot((kl_c[2] - kl_c[0]) / 2, Z90 * bias["kloss_sd"])
        sdD = np.hypot(float(b.se_log_D_anchor) / np.log(10),
                       max(bias["D_anchor_sd"], bias["D_anchor_sd_by"].get(cls, 0.0)))
        scale = kloss / (10 ** a["kloss_l10"][1])
        koff, kdig = (1 - f_star) * kloss, f_star * kloss
        ko_lo, ko_hi = widen(a["koff_lo"] * scale, a["koff_hi"] * scale, koff,
                             Z90 * bias["kloss_sd"])
        kd_lo, kd_hi = widen(a["kdig_lo"] * scale, a["kdig_hi"] * scale, kdig,
                             Z90 * bias["kloss_sd"])
        rows.append({
            "set": s, "movie_id": m, "class": cls, "p_class": float(resp[g_map]),
            "source": src, "n_binders": int(b.n_binders),
            "kon": kon, "koff": koff, "kdig": kdig, "D_anchor": D,
            "kloss": kloss, "f_star": f_star, "p_f0": a["p_f0"], "f_median": a["f_median"],
            "expected_pair_loss": a["expected_pair_loss"],
            "kon_lo90": 10 ** (np.log10(kon) - hw_kon), "kon_hi90": 10 ** (np.log10(kon) + hw_kon),
            "kloss_lo90": 10 ** (np.log10(kloss) - hw_kl),
            "kloss_hi90": 10 ** (np.log10(kloss) + hw_kl),
            "koff_lo90": ko_lo, "koff_hi90": ko_hi, "kdig_lo90": kd_lo, "kdig_hi90": kd_hi,
            "D_anchor_lo90": D * 10 ** (-Z90 * sdD), "D_anchor_hi90": D * 10 ** (Z90 * sdD),
            "bias_kon_log10": dkon, "bias_kloss_log10": dkl, "bias_D_log10": dD,
            "kon_base": float(b.kon), "koff_base": float(b.koff), "kdig_base": float(b.kdig)})
    res = pd.DataFrame(rows).sort_values(["set", "movie_id"])
    tag = args.out or "dry"
    res.to_csv(TABLES / f"kinetics_{tag}.csv", index=False, float_format="%.6g")

    # ---- report
    truth = bondkin.load_kinetics_truth().set_index("movie_id")
    lines = [f"# WP7: hierarchy over f = kdig/kloss and decisions ({tag})", "",
             f"Generated {now_utc()}, code {code_version()}, profiles {args.profiles}, base "
             f"{args.base}. Hyperparameters fitted on {int(in_fit.sum())} movies (data/ + test/;"
             " the six examples are predicted, not fitted).", "",
             f"Empirical Bayes: π (P a class cleaves) = {h.pi}, μ0 = {h.mu0:.2f} (f = "
             f"{1 / (1 + np.exp(-h.mu0)):.2f}), s_μ = {h.s_mu}, τ = {h.tau}, ε (P f = 0 for a "
             f"movie of a cleaving class) = {h.eps}; log marginal "
             f"likelihood {h.loglik:.2f}.", "", "Classes:", "",
             cls_tab.round(3).to_markdown(index=False), "",
             f"Exact kdig = 0 answers: {int((res.kdig == 0).sum())} "
             f"({', '.join(f'{k}: {v}' for k, v in res[res.kdig == 0].groupby('set').size().items())}); "
             f"by class: {res[res.kdig == 0].groupby('class').size().to_dict()}.", "",
             "Bias correction (gate G7: |mean| > 2 se and one sign across twins):", "",
             pd.DataFrame(bias["rows"]).round(5).to_markdown(index=False), ""]
    ex = res[res.movie_id.isin(truth.index)].set_index("movie_id")
    if len(ex):
        t = truth.loc[ex.index]
        cmp = pd.DataFrame({
            "kon": log_err(ex.kon, t.kon), "koff": log_err(ex.koff, t.koff),
            "kdig": log_err(ex.kdig, t.kdig), "D_anchor": log_err(ex.D_anchor, t.D_anchor, EPS_D),
            "kdig_pred": ex.kdig, "kdig_true": t.kdig, "p_f0": ex.p_f0,
            "kdig_in_90": (t.kdig >= ex.kdig_lo90 - 1e-12) & (t.kdig <= ex.kdig_hi90 + 1e-12),
            "koff_in_90": (t.koff >= ex.koff_lo90 - 1e-12) & (t.koff <= ex.koff_hi90 + 1e-12)})
        lines += ["Kinetics examples (scorer's log10 error; L_ref calibrated on SAUJ7P and "
                  "X6BIQ3, in-sample):", "", cmp.round(4).to_markdown(), "",
                  f"Mean: kon {cmp.kon.mean():.3f}, koff {cmp.koff.mean():.3f}, kdig "
                  f"{cmp.kdig.mean():.3f}, D_anchor {cmp.D_anchor.mean():.3f}; truth inside the "
                  f"90 % interval: kdig {int(cmp.kdig_in_90.sum())}/{len(cmp)}, koff "
                  f"{int(cmp.koff_in_90.sum())}/{len(cmp)}", ""]
        print(cmp.round(4).to_string())
    if args.twins:
        lines += twin_check(h, cp, prior_g, classes, rel_g, L, wL)
    (TABLES / f"hierarchy_{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-14:]))

    if args.out:
        out = bondkin.PROCESSED_DIR / "predictions" / args.out
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(bondkin.PROCESSED_DIR / "predictions" / args.base / "bonds", out / "bonds")
        new = base.copy()
        r = res.set_index("movie_id")
        for c in r.columns:
            if c not in ("set", "movie_id"):
                new[c] = r[c].reindex(new.index)
        new.reset_index().to_csv(out / "params.csv", index=False)
        man = json.loads((bondkin.PROCESSED_DIR / "predictions" / args.base /
                          "manifest.json").read_text())
        man.update({"version": args.out, "created_utc": now_utc(), "code": code_version(),
                    "command": "scripts/py scripts/run_hierarchy.py " + " ".join(
                        argv or sys.argv[1:]),
                    "method": man["method"].replace("; koff/kdig placeholder share", "")
                    + f"; bonds and D_anchor from {args.base} (D_anchor twin-corrected); kon, "
                      "kloss, koff, kdig from the LPS-depletion profiles with the WP7 class "
                      "hierarchy over f = kdig/kloss and expected-loss decisions",
                    "hyper": h.__dict__})
        man["flags"]["kdig"] = "WP7: empirical-Bayes class hierarchy; L_ref from WP5"
        (out / "manifest.json").write_text(json.dumps(man, indent=2, default=str) + "\n")
        print(f"wrote {out}")
    return 0


def twin_check(h, cp, prior_g, classes, rel_g, L, wL) -> list[str]:
    """Answer the depletion twins with the real-data hyperparameters (07 § 12)."""
    prof = pd.read_csv(TABLES / "depletion_twin_conv_profiles.csv")
    rows = pd.read_csv(TABLES / "depletion_twin_conv_rows.csv").set_index("twin_id")
    L_hat = float(L[np.argmax(wL)])
    G = len(classes)
    out = []
    for tid, pr in prof.groupby("twin_id"):
        t = rows.loc[tid]
        pr = pr.sort_values("c_end")
        j = int(np.argmax(pr.ll_bind.to_numpy()))
        kl = float(pr.kloss_per_s.iloc[j])
        A = float(pr.A_total_bond_s.iloc[0])
        Lt = L * float(t.L0) / L_hat        # same relative uncertainty, centred on the truth
        cur = movie_curves(pr, kl, A, [1.0], Lt, wL)[1.0]
        g = classes.index(str(t.setting)[:3])
        r = np.zeros(G)
        r[g] = 1.0
        post, _ = movie_posterior(np.repeat(cur[0][None, :], G, 0), r, prior_g)
        a = answer(post, cur[1], cur[2], pr, kl)
        # WP5 interim prior for comparison
        pri = np.where(F_GRID == 0, PI0_INTERIM, (1 - PI0_INTERIM) / (F_GRID.size - 1))
        p_int = pri * np.exp(cur[0])
        p_int /= p_int.sum()
        f_int, _ = decide_pair(p_int, F_GRID, kl)
        kd_t, ko_t = float(t.kdig_true), float(t.koff_true)
        out.append({"twin": tid, "class": classes[g], "kdig_true": kd_t,
                    "counterfactual": bool(kd_t == 0 and cp["p_zero"][g] < 0.5),
                    "kdig": a["f_star"] * kl, "err_kdig": float(log_err(a["f_star"] * kl, kd_t)),
                    "err_koff": float(log_err((1 - a["f_star"]) * kl, ko_t)),
                    "err_kdig_interim": float(log_err(f_int * kl, kd_t)),
                    "err_koff_interim": float(log_err((1 - f_int) * kl, ko_t)),
                    "p_f0": a["p_f0"],
                    "kdig_in_90": bool(a["kdig_lo"] - 1e-12 <= kd_t <= a["kdig_hi"] + 1e-12)})
    tw = pd.DataFrame(out)
    lines = ["Depletion twins answered with the real-data hyperparameters (L_ref posterior "
             "moved to each twin's true L0):", "", tw.round(4).to_markdown(index=False), "",
             f"Mean log10 error: kdig {tw.err_kdig.mean():.3f} (interim prior "
             f"{tw.err_kdig_interim.mean():.3f}), koff {tw.err_koff.mean():.3f} (interim "
             f"{tw.err_koff_interim.mean():.3f}); kdig inside its 90 % interval in "
             f"{int(tw.kdig_in_90.sum())} of {len(tw)} twins.", "",
             "Split: class-consistent twins against counterfactual ones (kdig = 0 inside a class "
             "that cleaves in the real data), the latter also by class:", ""]
    grp = [("class-consistent", tw[~tw.counterfactual])] + [
        (f"counterfactual {c}", g) for c, g in tw[tw.counterfactual].groupby("class")] + [
        ("counterfactual, all", tw[tw.counterfactual])]
    split = pd.DataFrame([{"group": name, "n": len(g), "err_kdig": g.err_kdig.mean(),
                           "err_kdig_interim": g.err_kdig_interim.mean(),
                           "err_koff": g.err_koff.mean(),
                           "err_koff_interim": g.err_koff_interim.mean(),
                           "kdig_in_90": f"{int(g.kdig_in_90.sum())}/{len(g)}"}
                          for name, g in grp if len(g)])
    lines += [split.round(3).to_markdown(index=False), ""]
    return lines


if __name__ == "__main__":
    sys.exit(main())
