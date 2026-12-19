"""WP6: the maximum multivalency N of every movie by evidence, and class probabilities for test.

    scripts/py scripts/run_select.py fit --jobs 20            # N = 6 and N = 18 fits, all sets
    scripts/py scripts/run_select.py decide                   # tables, rule check, classes
    scripts/py scripts/run_select.py adopt --base v2 --out v4 # fit version with the chosen N

``fit``: for every movie and N ∈ {6, 18}, ``fit.fit_movie`` with δ free (as v2), σ² and p_gap
from ``bondkin.nuisance`` on the full movie; movies with dt < 1 s are thinned to ≈ 1 s
(``prep.thin_steps``, both N alike) to keep N = 18 affordable. The marginal log-likelihood over
the track scales (``select.marginal_loglik``, 7 Gauss–Hermite nodes) is stored with each fit in
data/processed/fits/nsel/<set>/<movie>_N<N>.json (+ _tracks.parquet). Resumable unless --force.
Deterministic (no random numbers).

``decide``: margin Λ = ℓ_18 − ℓ_6 per movie and N chosen by ``select.choose_n`` with prior odds
P(class ∈ {C01, C03}) from a class model on N-free features of the N = 6 fit (leave-one-out for
data/ movies, clipped to ``PRIOR_CLIP``; the equal-odds choice is reported alongside); the rule
is checked on every movie with a known N (data/ and examples); class
features from the chosen-N fit, a Gaussian class model trained on data/ (leave-one-out
accuracy reported), soft balanced assignment of the test movies (five per class). Writes
results/tables/n_selection.csv, results/tables/n_selection.md and
data/processed/test_classes.csv.

``adopt --base v2 --out v4``: a new fit version, the base with the chosen N (see cmd_adopt),
for scripts/run_decode.py and scripts/run_profiles.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import bondkin
from bondkin.constants import load_constants
from bondkin.fit import fit_movie, initial_guess
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import prepare_movie, thin_steps
from bondkin.provenance import code_version, now_utc
from bondkin.select import (N18_CLASSES, N_CANDIDATES, PRIOR_CLIP, PRIOR_FEATURES, balance, choose_n, class_features, class_logpost,
                            fit_class_model, marginal_loglik)

FIT_VERSION = "nsel"
SETS_ALL = ("data", "test", "examples_bonds", "examples_kinetics")
TABLES = bondkin.REPO_ROOT / "results" / "tables"


def out_dir(set_name: str):
    return bondkin.PROCESSED_DIR / "fits" / FIT_VERSION / set_name


def thin_factor(dt_s: float) -> int:
    return max(1, int(round(1.0 / dt_s))) if dt_s < 1.0 else 1


def run_one(set_name: str, movie_id: str, n_sites: int, consts: dict, force: bool) -> dict:
    js = out_dir(set_name) / f"{movie_id}_N{n_sites}.json"
    if js.exists() and not force:
        return {"set": set_name, "movie_id": movie_id, "n_sites": n_sites, "status": "skipped"}
    with threadpool_limits(1):
        t0 = time.perf_counter()
        st_full = prepare_movie(set_name, movie_id)
        nu = estimate_nuisance(st_full)
        factor = thin_factor(st_full.dt_s)
        delta0 = float(consts["ladder"]["delta"])
        init = initial_guess(st_full, n_sites, delta0, nu.sigma2_um2, nu.p_gap,
                             nu.D_first_um2_s, consts["baseline"]["half_window_frames"],
                             consts["first_step"]["ratio_to_D_anchor"])
        st = thin_steps(st_full, factor)
        fit = fit_movie(st, n_sites, delta0, nu.sigma2_um2, nu.p_gap, consts["scale"]["tau_D"],
                        init, free_delta=True)
        ell = marginal_loglik(st, fit)
    out = out_dir(set_name)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"track_id": st.track_ids, "x_hat": fit.x_hat, "x_sd": fit.x_sd}).to_parquet(
        out / f"{movie_id}_N{n_sites}_tracks.parquet", index=False)
    summary = {**fit.summary(), "marginal_loglik": ell, "thin_factor": factor,
               "n_steps_used": st.n_steps, "censored_share": float(np.mean(st_full.censored)),
               "condition_id": st_full.condition_id, "n_sites_known": st_full.n_sites,
               "nuisance": nu.as_dict(), "code": code_version(), "created_utc": now_utc(),
               "wall_seconds": time.perf_counter() - t0}
    js.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    return {"set": set_name, "movie_id": movie_id, "n_sites": n_sites, "status": "fitted",
            "seconds": round(summary["wall_seconds"], 1), "converged": fit.converged}


def cmd_fit(args) -> int:
    consts = load_constants()
    jobs = []
    for s in args.sets:
        mv = bondkin.load_movies(s, with_conditions=False)
        for _, r in mv.iterrows():
            if args.movies and r.movie_id not in args.movies:
                continue
            for n in N_CANDIDATES:
                cost = float(r.n_frames) * float(r.n_tracks) / thin_factor(float(r.dt_s)) ** 0.5
                jobs.append((s, r.movie_id, n, cost * (4.0 if n == 18 else 1.0)))
    jobs.sort(key=lambda j: -j[3])
    print(f"{now_utc()} WP6 fits: {len(jobs)} (movie, N) pairs, {args.jobs} workers, "
          f"code {code_version()}", flush=True)
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one)(s, m, n, consts, args.force) for s, m, n, _ in jobs)
    df = pd.DataFrame(rows)
    print(f"done in {time.perf_counter() - t0:.0f} s")
    print(df.groupby(["set", "n_sites", "status"]).size().to_string())
    return 0


def load_fits() -> pd.DataFrame:
    rows = []
    for s in SETS_ALL:
        for js in sorted(out_dir(s).glob("*_N*.json")):
            d = json.loads(js.read_text())
            rows.append({"set": s, "movie_id": d["movie_id"], "n_fit": d["n_sites"],
                         "ell": d["marginal_loglik"], "loglik": d["loglik"],
                         "kon_per_s": d["kon_per_s"], "kloss_per_s": d["kloss_per_s"],
                         "D_anchor_um2_s": d["D_anchor_um2_s"], "delta": d["delta"],
                         "sigma2_um2": d["sigma2_um2"], "censored_share": d["censored_share"],
                         "converged": d["converged"], "n_known": d["n_sites_known"],
                         "condition_id": d["condition_id"], "n_tracks_fit": d["n_tracks"]})
    return pd.DataFrame(rows)


def cmd_decide(args) -> int:
    fits = load_fits()
    wide = fits.pivot_table(index=["set", "movie_id"], columns="n_fit", values="ell")
    missing = wide[wide.isna().any(axis=1)]
    if len(missing):
        print(f"WARNING: {len(missing)} movies lack one of the two fits:", list(missing.index))
    wide = wide.dropna()
    meta = []
    for s in SETS_ALL:
        mv = bondkin.load_movies(s, with_conditions=s != "test").set_index("movie_id")
        mv["set"] = s
        meta.append(mv)
    meta = pd.concat(meta).reset_index().set_index(["set", "movie_id"])

    # ---- prior on N from the class of the N = 6 fit (leave-one-out for data/ movies)
    f6 = fits[fits.n_fit == 6].set_index(["set", "movie_id"]).loc[wide.index]
    f6 = f6.join(meta[["dt_s", "n_tracks", "label_fraction", "n_frames"]])
    pf = class_features(f6, PRIOR_FEATURES)
    cond = meta["condition_id"].reindex(pf.index) if "condition_id" in meta else None
    is_data = pf.index.get_level_values("set") == "data"
    p18 = pd.Series(np.nan, index=pf.index)
    mdl = fit_class_model(pf[is_data], cond[is_data])
    for i in pf.index:
        if i[0] == "data":
            keep = is_data & (pf.index != i)
            mdl_i = fit_class_model(pf[keep], cond[keep])
        else:
            mdl_i = mdl
        lp = class_logpost(mdl_i, pf.loc[[i]]).iloc[0]
        p18[i] = float(np.exp(lp[[c for c in N18_CLASSES if c in lp.index]]).sum())
    p18 = p18.clip(*PRIOR_CLIP)
    rows = []
    for i, r in wide.iterrows():
        d = choose_n({6: r[6], 18: r[18]}, prior_p18=float(p18[i]))
        rows.append({**d, "prior_p18": float(p18[i]), "n_equal_odds": choose_n(
            {6: r[6], 18: r[18]})["n_sites"], "set": i[0], "movie_id": i[1]})
    sel = pd.DataFrame(rows).set_index(["set", "movie_id"])
    sel = sel.join(meta[["dt_s", "n_tracks", "label_fraction", "n_frames"]])
    sel["condition_id"] = meta.get("condition_id")
    sel["n_known"] = meta.get("max_multivalency")
    f6 = fits[fits.n_fit == 6].set_index(["set", "movie_id"])
    sel["delta_at_6"] = f6["delta"]
    chosen = fits.merge(sel["n_sites"].reset_index(), on=["set", "movie_id"])
    chosen = chosen[chosen.n_fit == chosen.n_sites].set_index(["set", "movie_id"])
    for c in ("kon_per_s", "kloss_per_s", "D_anchor_um2_s", "delta", "sigma2_um2",
              "censored_share", "converged"):
        sel[c] = chosen[c]
    sel = sel.reset_index()

    # ---- rule check on movies with a known N
    known = sel[sel.n_known.notna()].copy()
    known["right"] = known.n_sites == known.n_known.astype(int)
    lines = [f"# WP6: N by evidence (generated by scripts/run_select.py decide, "
             f"code {code_version()}, {now_utc()})", "",
             "Margin Λ = ℓ_18 − ℓ_6: marginal log-likelihood (natural log) of the δ-free fit at "
             "N = 18 minus at N = 6; prior odds from the class (see select.py). Movies with dt < 1 s "
             "fitted "
             "thinned to 1 s.", "",
             f"With equal prior odds: {int((known.n_equal_odds == known.n_known).sum())} / "
             f"{len(known)} right. With the class prior (P(C01 or C03) from N-free features, "
             f"leave-one-out, clipped to {PRIOR_CLIP}):",
             f"Known N: {int(known.right.sum())} / {len(known)} right "
             f"({', '.join(f'{s}: {int(g.right.sum())}/{len(g)}' for s, g in known.groupby('set'))})."]
    for n in N_CANDIDATES:
        g = known[known.n_known == n]
        if len(g):
            lines.append(f"- true N = {n} ({len(g)} movies): Λ from {g.margin_ll.min():.1f} to "
                         f"{g.margin_ll.max():.1f}, smallest |Λ| {g.margin_ll.abs().min():.1f}")
    test = sel[sel.set == "test"]
    lines += ["", f"Test: {int((test.n_sites == 18).sum())} of {len(test)} movies get N = 18; "
              f"smallest |Λ| {test.margin_ll.abs().min():.1f}; "
              f"{int((test.margin_ll.abs() < 10).sum())} movies with |Λ| < 10.", "",
              "| movie | dt (s) | Λ | prior P(N=18) | P(N=18) | N | δ at N=6 | δ at chosen N |",
              "|---|---|---|---|---|---|---|---|"]
    for r in test.sort_values("margin_ll", ascending=False).itertuples():
        lines.append(f"| {r.movie_id} | {r.dt_s:g} | {r.margin_ll:.1f} | {r.prior_p18:.3g} | "
                     f"{r.p_n18:.3g} | "
                     f"{r.n_sites} | {r.delta_at_6:.3f} | {r.delta:.3f} |")
    lines += ["", "Known movies:", "",
              "| set | movie | condition | N true | Λ | prior P(N=18) | N chosen |",
              "|---|---|---|---|---|---|---|"]
    for r in known.sort_values(["n_known", "margin_ll"]).itertuples():
        lines.append(f"| {r.set} | {r.movie_id} | {r.condition_id} | {int(r.n_known)} | "
                     f"{r.margin_ll:.1f} | {r.prior_p18:.3g} | {r.n_sites} |")

    # ---- classes
    data = sel[sel.set == "data"].set_index("movie_id")
    fdata = class_features(data)
    model = fit_class_model(fdata, data.condition_id)
    loo = []
    for m in data.index:
        mdl = fit_class_model(fdata.drop(m), data.condition_id.drop(m))
        lp = class_logpost(mdl, fdata.loc[[m]]).iloc[0]
        loo.append({"movie_id": m, "true": data.condition_id[m], "pred": lp.idxmax(),
                    "p_true": float(np.exp(lp.get(data.condition_id[m], -np.inf)))})
    loo = pd.DataFrame(loo)
    twins = {"C04", "C09", "C12"}
    loo["right_group"] = [(t == p) or (t in twins and p in twins)
                          for t, p in zip(loo.true, loo.pred)]
    tst = sel[sel.set == "test"].set_index("movie_id")
    ftest = class_features(tst)
    lp_test = class_logpost(model, ftest)
    p_bal = balance(lp_test, per_class=len(tst) / lp_test.shape[1])
    lines += ["", "## Classes", "",
              f"Gaussian class model on {len(fdata.columns)} features "
              f"({', '.join(fdata.columns)}), pooled diagonal variance, trained on {len(data)} "
              f"data/ movies. Leave-one-out on data/: {int((loo.true == loo.pred).sum())} / "
              f"{len(loo)} exact class, {int(loo.right_group.sum())} / {len(loo)} counting "
              f"C04/C09/C12 as one group (identical known settings); median P(true class) "
              f"{loo.p_true.median():.2f}.", "",
              "Test movies, expected count per class after the soft balance (raw → balanced): "
              + ", ".join(f"{c} {np.exp(lp_test[c]).sum():.1f}→{p_bal[c].sum():.1f}"
                          for c in p_bal.columns), ""]
    out = pd.DataFrame(index=tst.index)
    out["dt_s"] = tst.dt_s
    out["n_sites"] = tst.n_sites
    out["margin_ll"] = tst.margin_ll
    out["prior_p18"] = tst.prior_p18
    out["p_n18"] = tst.p_n18
    out["class_map"] = p_bal.idxmax(axis=1)
    out["p_class_map"] = p_bal.max(axis=1)
    conds = bondkin.load_conditions()
    out["rel_lps_conc_expected"] = p_bal @ conds.loc[p_bal.columns, "rel_lps_conc"]
    out["p_rel_lps_6"] = p_bal[[c for c in p_bal.columns
                                if conds.loc[c, "rel_lps_conc"] == 6]].sum(axis=1)
    out["p_rel_lps_1_6"] = p_bal[[c for c in p_bal.columns
                                  if conds.loc[c, "rel_lps_conc"] < 1]].sum(axis=1)
    for c in p_bal.columns:
        out[f"p_{c}"] = p_bal[c]
    TABLES.mkdir(parents=True, exist_ok=True)
    sel.to_csv(TABLES / "n_selection.csv", index=False)
    loo.to_csv(TABLES / "class_loo.csv", index=False)
    dest = bondkin.PROCESSED_DIR / "test_classes.csv"
    out.reset_index().to_csv(dest, index=False, float_format="%.6g")
    (TABLES / "n_selection.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(lines[-3])
    print(f"wrote {dest}")
    return 0


def cmd_adopt(args) -> int:
    """New fit version = base fit version with the WP6 N: every movie whose chosen N differs
    from the base fit's N gets the nsel fit at the chosen N (same code path, δ free). Only
    unthinned nsel fits can be adopted (the decoder needs every position)."""
    sel = pd.read_csv(TABLES / "n_selection.csv")
    n_changed = 0
    for s in SETS_ALL:
        src, dst = (bondkin.PROCESSED_DIR / "fits" / v / s for v in (args.base, args.out))
        dst.mkdir(parents=True, exist_ok=True)
        for js in sorted(src.glob("*.json")):
            m = js.stem
            d = json.loads(js.read_text())
            row = sel[(sel.set == s) & (sel.movie_id == m)]
            tracks = src / f"{m}_tracks.parquet"
            if len(row) and int(row.n_sites.iloc[0]) != int(d["n_sites"]):
                n = int(row.n_sites.iloc[0])
                nj = json.loads((out_dir(s) / f"{m}_N{n}.json").read_text())
                if nj["thin_factor"] != 1:
                    raise SystemExit(f"{s}/{m}: chosen N = {n} but its nsel fit is thinned")
                d = {**nj, "n_sites_source": f"wp6_evidence (margin {row.margin_ll.iloc[0]:.1f})",
                     "particle": d.get("particle", "unknown"), "delta_source": "free",
                     "delta_start": float(load_constants()["ladder"]["delta"])}
                tracks = out_dir(s) / f"{m}_N{n}_tracks.parquet"
                n_changed += 1
            elif len(row):
                d = {**d, "n_sites_source": d["n_sites_source"] if s != "test"
                     else f"wp6_evidence (margin {row.margin_ll.iloc[0]:.1f})"}
            (dst / js.name).write_text(json.dumps(d, indent=1, default=float) + "\n")
            shutil.copyfile(tracks, dst / f"{m}_tracks.parquet")
    print(f"fits {args.out} = {args.base} with the WP6 N: {n_changed} movies take the other N")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("adopt")
    a.add_argument("--base", default="v2")
    a.add_argument("--out", default="v4")
    f = sub.add_parser("fit")
    f.add_argument("--sets", nargs="+", default=list(SETS_ALL), choices=SETS_ALL)
    f.add_argument("--movies", nargs="*")
    f.add_argument("--jobs", type=int, default=20)
    f.add_argument("--force", action="store_true")
    sub.add_parser("decide")
    args = ap.parse_args(argv)
    return {"fit": cmd_fit, "decide": cmd_decide, "adopt": cmd_adopt}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
