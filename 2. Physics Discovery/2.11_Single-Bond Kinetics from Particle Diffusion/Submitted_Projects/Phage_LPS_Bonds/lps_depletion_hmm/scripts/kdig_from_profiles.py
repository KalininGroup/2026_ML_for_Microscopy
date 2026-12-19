"""WP5: from the depletion profiles to L_ref and to per-movie (kon, koff, kdig) answers.

    scripts/py scripts/kdig_from_profiles.py --profiles v2 --base v2 --out v3 --temper 1.0

Model (07 § 6–7). A movie's binding-clock profile ℓ_m(c_end) (bondkin.depletion, stored by
scripts/run_profiles.py) is turned into a likelihood of kdig through

    kdig = κ · L0 = (1 − c_end) · L_ref · rel_lps_conc / A_m(T)

with A_m(T) the movie's total bond load (bond·s). L_ref (LPS molecules in the field at the
reference concentration) is one global number:

1. **calibration**: ℓ_cal(L) = ℓ_SAUJ7P(c(kdig_true, L)) + ℓ_X6BIQ3(c(kdig_true, L)); FZKVZK
   (kdig = 0) is the control (its profile should peak at c_end = 1);
2. **population bound**: koff ≥ 0 means kdig ≤ kloss, i.e. c_end ≥ 1 − kloss·A/(L·rel); a movie
   whose profile excludes c_end = 1 penalises large L. ℓ_pop(L) = Σ_m [max over the allowed
   c_end − max over all c_end] over the data/ movies (rel_lps_conc known), divided by the
   χ²/dof of the data/ movies around the depletion law 1 − c = floor + slope·kloss·A/rel
   (the profiles understate the between-movie scatter; the sum would be over-confident).

Gate G5: if the bound's upper 95 % end is below the calibration estimate divided by 1.5, the
two disagree; both stay in the log (the plan's fallback: a wide prior, decision layer hedges).

Per movie, integrated over L_ref's joint likelihood (calibration × bound): the profile (divided by ``--temper``, calibrated on the
twin) times a prior on f = kdig/kloss — a point mass π0 at f = 0 and a uniform density on
(0, 1] (interim, until the hierarchy of WP7) — gives a posterior of f on a grid; (koff, kdig)
is the pair that minimises the expected score loss of 07 § 9.2; kon and kloss are the
posterior means (in log) of the profile's re-fitted values. rel_lps_conc of a test movie is
unknown: provisional rule (WP6 will replace it) from kon0 (the binding rate at c = 1, i.e. at
the profile's maximum: the v2 kon is a time average, pulled down in strongly depleted movies),
kloss and the landing count, calibrated on the data/ conditions (kon0 > 0.05 → 6; kon0 < 0.0045
with kloss > 0.008 and more than 600 labelled-corrected tracks → 1/6; else 1).

Writes results/tables/lref_calibration.md, results/tables/kdig_<out>.csv,
data/processed/lref_posterior.csv (the L_ref log-likelihoods on their grid) and, with ``--out``,
the prediction store data/processed/predictions/<out>/ (bonds linked from ``--base``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys

import numpy as np
import pandas as pd

import bondkin
from bondkin.constants import load_constants, write_constants
from bondkin.provenance import code_version, now_utc

EPS = 1e-4
C_FINE = np.round(np.arange(0.02, 1.00001, 0.0025), 4)
L_GRID = np.logspace(4.0, 7.0, 601)
KDIG_TRUTH = {"SAUJ7P": 0.011214, "X6BIQ3": 0.007749}
PI0 = 0.25   # interim prior mass at kdig = 0 (one example of three has kdig = 0)


def load_profiles(version: str) -> dict:
    out = {}
    root = bondkin.PROCESSED_DIR / "profiles" / version
    for s in bondkin.SETS:
        for f in sorted((root / s).glob("*.csv")):
            if f.stem.endswith("_land") or not f.with_suffix(".json").exists():
                continue
            pr = pd.read_csv(f).sort_values("c_end")
            js = json.loads(f.with_suffix(".json").read_text())
            out[f.stem] = {"set": s, "profile": pr, "summary": js}
    return out


def fine_profile(pr: pd.DataFrame, col: str = "ll_bind") -> np.ndarray:
    """ℓ on C_FINE relative to its maximum: linear interpolation inside the scanned range,
    linear extrapolation (with at least 6 log units per 0.05) below it."""
    c, y = pr.c_end.to_numpy(), pr[col].to_numpy()
    y = y - y.max()
    out = np.interp(C_FINE, c, y)
    below = C_FINE < c.min()
    if below.any():
        slope = (y[1] - y[0]) / (c[1] - c[0]) if c.size > 1 else 120.0
        slope = max(slope, 120.0)
        out[below] = y[0] - slope * (c.min() - C_FINE[below])
    return out


def at(fine: np.ndarray, c: np.ndarray) -> np.ndarray:
    """ℓ at arbitrary c (−inf below the grid)."""
    c = np.asarray(c, float)
    v = np.interp(np.clip(c, C_FINE[0], 1.0), C_FINE, fine)
    return np.where(c < C_FINE[0], -np.inf, v)


def interval(L: np.ndarray, ll: np.ndarray, level: float = 1.92) -> tuple[float, float, float]:
    j = int(np.argmax(ll))
    ok = ll >= ll[j] - level
    return float(L[j]), float(L[ok].min()), float(L[ok].max())


def rel_lps_test(kon0: float, kloss: float, landings: float) -> float:
    """Provisional rel_lps_conc of a test movie from kon0 (1/s, binding rate at c = 1), kloss
    (1/s) and the number of landings corrected for label_fraction."""
    if kon0 > 0.05:
        return 6.0
    if kon0 < 0.0045 and kloss > 0.008 and landings > 600:
        return 1.0 / 6.0
    return 1.0


def decide_f(post_f: np.ndarray, f_grid: np.ndarray, kloss: float) -> float:
    """f* minimising E|log10((f* kloss + ε)/(f kloss + ε))| + same for (1 − f) (07 § 9.2)."""
    kd = f_grid * kloss + EPS
    ko = (1 - f_grid) * kloss + EPS
    best, f_best = np.inf, 0.0
    for fs in f_grid:
        loss = (np.abs(np.log10((fs * kloss + EPS) / kd))
                + np.abs(np.log10(((1 - fs) * kloss + EPS) / ko))) @ post_f
        if loss < best:
            best, f_best = loss, fs
    return float(f_best)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profiles", default="v2")
    ap.add_argument("--base", default="v2", help="prediction version giving bonds and D_anchor")
    ap.add_argument("--out", default=None, help="new prediction version to write")
    ap.add_argument("--temper", type=float, default=1.0, help="profile divided by this")
    ap.add_argument("--pi0", type=float, default=PI0)
    ap.add_argument("--write-constants", action="store_true",
                    help="write the [lps] table of config/constants.toml")
    args = ap.parse_args(argv)
    if args.out and args.out == args.base:
        raise SystemExit("--out must differ from --base (the output folder is replaced)")

    P = load_profiles(args.profiles)
    movies = pd.concat([bondkin.load_movies(s) for s in bondkin.SETS], ignore_index=True)
    movies = movies.set_index("movie_id")
    base = pd.read_csv(bondkin.PROCESSED_DIR / "predictions" / args.base / "params.csv")
    base = base.set_index("movie_id")
    fine = {m: fine_profile(d["profile"]) / args.temper for m, d in P.items()}
    peak = {m: int(np.argmax(d["profile"].ll_bind.to_numpy())) for m, d in P.items()}
    kon0 = pd.Series({m: float(d["profile"].kon_per_s.iloc[peak[m]]) for m, d in P.items()})
    kloss0 = pd.Series({m: float(d["profile"].kloss_per_s.iloc[peak[m]]) for m, d in P.items()})
    A = {m: float(d["profile"].A_total_bond_s.iloc[0]) for m, d in P.items()}

    # 1. calibration of L_ref on the two kinetics examples with kdig > 0
    ll_cal = np.zeros_like(L_GRID)
    for m, kd in KDIG_TRUTH.items():
        rel = float(movies.loc[m, "rel_lps_conc"])
        ll_cal += at(fine[m], 1 - kd * A[m] / (L_GRID * rel))
    L_cal = interval(L_GRID, ll_cal)
    control = float(fine["FZKVZK"][-1]) if "FZKVZK" in fine else float("nan")

    # 2. population bound from data/ movies
    ll_pop = np.zeros_like(L_GRID)
    bound_rows = []
    reg_rows = []
    for m, d in P.items():
        if d["set"] != "data":
            continue
        rel = float(movies.loc[m, "rel_lps_conc"])
        pr = d["profile"]
        kl = float(pr.kloss_per_s.iloc[int(np.argmax(pr.ll_bind.to_numpy()))])
        c_min = 1 - kl * A[m] / (L_GRID * rel)          # allowed: c_end ≥ c_min
        f = fine[m]
        pen = np.array([f[C_FINE >= cm].max() if (C_FINE >= cm).any() else f[-1]
                        for cm in c_min])
        ll_pop += pen
        s = d["summary"]
        reg_rows.append({"y": 1 - s["bind_c_hat"], "x": kl * A[m] / rel,
                         "sd": max((s["bind_c_hi"] - s["bind_c_lo"]) / 3.92, 0.02)})
        if s["bind_c_hi"] < 1:
            bound_rows.append({"movie_id": m, "condition_id": movies.loc[m, "condition_id"],
                               "c_hat": s["bind_c_hat"], "c_hi": s["bind_c_hi"],
                               "L_max": kl * A[m] / ((1 - s["bind_c_hi"]) * rel)})
    # over-dispersion of the data/ movies around the depletion law 1 − c = slope·kloss·A/rel
    # (+ floor): the profiles' own intervals understate the between-movie scatter, so the sum
    # of 75 penalties is over-confident; it is tempered by the measured χ²/dof (≥ 1)
    reg = pd.DataFrame(reg_rows)
    w = 1 / reg.sd.to_numpy() ** 2
    X = np.c_[np.ones(len(reg)), reg.x.to_numpy()]
    M = X.T @ (X * w[:, None])
    b_reg = np.linalg.solve(M, X.T @ (w * reg.y.to_numpy()))
    se_reg = np.sqrt(np.diag(np.linalg.inv(M)))
    chi2_dof = float((((reg.y.to_numpy() - X @ b_reg) / reg.sd.to_numpy()) ** 2).sum()
                     / (len(reg) - 2))
    pop_temper = max(1.0, chi2_dof)
    ll_pop = ll_pop / pop_temper
    L_pop = interval(L_GRID, ll_pop)
    # joint: calibration × population bound (both are likelihoods of L_ref)
    ll_joint = ll_cal + ll_pop
    L_joint = interval(L_GRID, ll_joint)
    pd.DataFrame({"L_ref": L_GRID, "ll_cal": ll_cal, "ll_pop": ll_pop, "ll_joint": ll_joint}
                 ).to_csv(bondkin.PROCESSED_DIR / "lref_posterior.csv", index=False,
                          float_format="%.8g")   # read by scripts/run_hierarchy.py (WP7)
    wL = np.exp(ll_joint - ll_joint.max())
    sub = slice(None, None, 10)                      # 61 values of L for the per-movie mixture
    L_sub, wL_sub = L_GRID[sub], wL[sub] / wL[sub].sum()
    L_hat = L_joint[0]
    ratio = L_pop[2] / L_cal[0] if np.isfinite(L_pop[2]) else np.inf
    g5 = "pass" if L_pop[2] >= L_cal[0] / 1.5 else "fail"   # plan § 6 WP5: factor 1.5

    # 3. per-movie answers
    f_grid = np.round(np.arange(0.0, 1.00001, 0.005), 4)
    rows = []
    for m, d in P.items():
        pr = d["profile"]
        s = d["set"]
        b = base.loc[m]
        prior = np.where(f_grid == 0, args.pi0, (1 - args.pi0) / (f_grid.size - 1))
        if "n_binders" in b and int(d["summary"]["n_sites"]) != int(b.n_binders):
            # the profile was computed at another N than the base fit (WP6 changed N): it is
            # not used; kon and kloss from the base fit, f from the prior alone (interim)
            f_star = decide_f(prior / prior.sum(), f_grid, float(b.kloss))
            rows.append({"set": s, "movie_id": m, "rel_lps_conc": np.nan,
                         "rel_lps_source": f"no profile at N = {int(b.n_binders)}",
                         "A_total_bond_s": np.nan, "bind_c_hat": np.nan,
                         "bind_drop_at_1": np.nan, "p_f0": float(args.pi0),
                         "f_mean": float((prior / prior.sum()) @ f_grid), "f_star": f_star,
                         "kon": float(b.kon), "kloss": float(b.kloss),
                         "koff": (1 - f_star) * float(b.kloss), "kdig": f_star * float(b.kloss),
                         "kon_v2": float(b.kon), "kloss_v2": float(b.kloss)})
            continue
        if s == "test":
            rel = rel_lps_test(kon0[m], kloss0[m],
                               float(b.n_tracks) / float(movies.loc[m, "label_fraction"]))
            rel_src = "provisional rule"
        else:
            rel, rel_src = float(movies.loc[m, "rel_lps_conc"]), "conditions"
        j = int(np.argmax(pr.ll_bind.to_numpy()))
        kl_hat = float(pr.kloss_per_s.iloc[j])
        prior = np.where(f_grid == 0, args.pi0, (1 - args.pi0) / (f_grid.size - 1))
        # joint posterior over (L_ref, f), marginalised over L_ref
        c_Lf = 1 - f_grid[None, :] * kl_hat * A[m] / (L_sub[:, None] * rel)
        lf = at(fine[m], c_Lf.ravel()).reshape(c_Lf.shape)
        w = np.where(np.isfinite(lf), np.exp(lf - lf[np.isfinite(lf)].max()), 0.0)
        w = w * prior[None, :] * wL_sub[:, None]
        w /= w.sum()
        post = w.sum(0)
        f_star = decide_f(post, f_grid, kl_hat)
        # kon, kloss: posterior means in log over the profile's re-fitted values
        kon_c = np.interp(c_Lf.ravel(), pr.c_end, np.log(pr.kon_per_s)).reshape(c_Lf.shape)
        kloss_c = np.interp(c_Lf.ravel(), pr.c_end, np.log(pr.kloss_per_s)).reshape(c_Lf.shape)
        kon = float(np.exp((w * kon_c).sum()))
        kloss = float(np.exp((w * kloss_c).sum()))
        rows.append({"set": s, "movie_id": m, "rel_lps_conc": rel, "rel_lps_source": rel_src,
                     "A_total_bond_s": A[m], "bind_c_hat": d["summary"]["bind_c_hat"],
                     "bind_drop_at_1": d["summary"]["bind_drop_at_1"],
                     "p_f0": float(post[0]), "f_mean": float(post @ f_grid), "f_star": f_star,
                     "kon": kon, "kloss": kloss, "koff": (1 - f_star) * kloss,
                     "kdig": f_star * kloss, "kon_v2": float(b.kon), "kloss_v2": float(b.kloss)})
    res = pd.DataFrame(rows).sort_values(["set", "movie_id"])
    tables = bondkin.REPO_ROOT / "results" / "tables"
    res.to_csv(tables / f"kdig_{args.out or 'dry'}.csv", index=False, float_format="%.6g")

    truth = bondkin.load_kinetics_truth().set_index("movie_id")
    lines = [f"# L_ref calibration and population bound (WP5)", "",
             f"Generated {now_utc()}, code {code_version()}, profiles {args.profiles}, "
             f"temper {args.temper}, π0 {args.pi0}. In-sample: the calibration uses the true kdig "
             "of SAUJ7P and X6BIQ3.", "",
             f"- calibration L_ref = {L_cal[0]:.3g} (95 %: {L_cal[1]:.3g} – {L_cal[2]:.3g})",
             f"- control FZKVZK (kdig = 0): profile at c_end = 1 is {control:.2f} below its "
             "maximum",
             f"- population bound (soft, {sum(1 for d in P.values() if d['set'] == 'data')} data "
             f"movies, tempered by χ²/dof = {pop_temper:.2f}): L_ref ≤ {L_pop[2]:.3g} (95 %); "
             f"its own maximum {L_pop[0]:.3g}",
             f"- depletion law over the data/ movies, 1 − c = floor + slope·kloss·A/rel (weighted "
             f"by the profile intervals): floor {b_reg[0]:.3f} ± {se_reg[0]:.3f}, L_ref/mean f = "
             f"{1 / b_reg[1]:.3g} (slope {b_reg[1]:.3g} ± {se_reg[1]:.2g}), χ²/dof "
             f"{chi2_dof:.2f}",
             f"- gate G5 (upper 95 % of the bound ≥ calibration estimate / 1.5): **{g5}** (ratio "
             f"bound/estimate {ratio:.2f})",
             f"- joint (calibration × bound), used for the answers, integrated over: L_ref = "
             f"{L_joint[0]:.3g} (95 %: {L_joint[1]:.3g} – {L_joint[2]:.3g})", "",
             "Movies whose binding profile excludes c_end = 1 (95 %), with the L_ref each allows:",
             "", pd.DataFrame(bound_rows).sort_values("L_max").round(4).to_markdown(index=False)
             if bound_rows else "(none)", ""]
    # gate G4: do the two clocks agree on the strong-depletion classes?
    g4 = []
    for m, d in P.items():
        if d["set"] != "data":
            continue
        r = movies.loc[m]
        if r.rel_particle_conc == 6 or r.rel_lps_conc == 6:
            js = d["summary"]
            g4.append({"movie_id": m, "condition_id": r.condition_id,
                       "bind": f"{js['bind_c_hat']:.2f} [{js['bind_c_lo']:.2f}, {js['bind_c_hi']:.2f}]",
                       "land": f"{js['land_c_hat']:.2f} [{js['land_c_lo']:.2f}, {js['land_c_hi']:.2f}]",
                       "agree": bool(js["bind_c_lo"] <= js["land_c_hi"]
                                     and js["land_c_lo"] <= js["bind_c_hi"])})
    if g4:
        g4 = pd.DataFrame(g4).sort_values(["condition_id", "movie_id"])
        lines += [f"Gate G4, two clocks on the strong-depletion classes (95 % intervals overlap): "
                  f"{int(g4.agree.sum())} of {len(g4)} agree", "",
                  g4.to_markdown(index=False), ""]
    # evidence for the provisional rel_lps_conc rule of test movies: kon scales with LPS
    known = base[base.set.isin(["data", "examples_kinetics", "examples_bonds"])].join(
        movies[["condition_id", "rel_lps_conc", "rel_particle_conc", "label_fraction"]],
        rsuffix="_m")
    known["landings_all"] = known.n_tracks / known.label_fraction_m if (
        "label_fraction_m" in known) else known.n_tracks / known.label_fraction
    known["kon0"], known["kloss0"] = kon0.reindex(known.index), kloss0.reindex(known.index)
    known = known.dropna(subset=["kon0"])
    by_c = known.groupby("condition_id").agg(
        rel_lps=("rel_lps_conc", "first"), rel_particles=("rel_particle_conc", "first"),
        kon0_min=("kon0", "min"), kon0_max=("kon0", "max"), kloss0_median=("kloss0", "median"),
        landings_median=("landings_all", "median"))
    rule = [rel_lps_test(r.kon0, r.kloss0, r.landings_all) for r in known.itertuples()]
    hits = int(np.sum(np.isclose(rule, known.rel_lps_conc.to_numpy(), rtol=1e-2)))
    lines += [f"Provisional rel_lps_conc rule for test movies (base {args.base} fits; WP6 will "
              f"replace it): right for {hits} of {len(known)} movies with known conditions", "",
              by_c.round(4).to_markdown(), "",
              "Test movies by rule: " + ", ".join(
                  f"{v:g}: {int((res[res.set == 'test'].rel_lps_conc == v).sum())}"
                  for v in (6.0, 1.0, 1 / 6)), ""]
    ex = res[res.movie_id.isin(truth.index)].set_index("movie_id")
    if len(ex):
        cmp = ex[["kon", "koff", "kdig", "p_f0", "f_star", "bind_c_hat"]].join(
            truth[["kon", "koff", "kdig"]], rsuffix="_true")
        lines += ["Kinetics examples (in-sample for L_ref):", "", cmp.round(5).to_markdown(), ""]
    (tables / "lref_calibration.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    if len(ex):
        print(cmp.round(5).to_string())

    if args.write_constants:
        consts = load_constants()
        consts["lps"] = {
            "L_ref": L_joint[0], "L_ref_lo95": L_joint[1], "L_ref_hi95": L_joint[2],
            "L_ref_calibration": L_cal[0], "L_ref_calibration_lo95": L_cal[1],
            "L_ref_calibration_hi95": L_cal[2],
            "L_ref_pop_bound_hi95": L_pop[2], "gate_G5": g5, "pop_temper": pop_temper, "temper": args.temper,
            "pi0_kdig_zero": args.pi0,
            "status": "fitted (WP5), in-sample: calibrated on the true kdig of SAUJ7P and X6BIQ3",
            "source": f"scripts/py scripts/kdig_from_profiles.py {' '.join(argv or sys.argv[1:])} "
                      f"(code {code_version()}, {now_utc()}); results/tables/lref_calibration.md",
            "model": "kdig = (1 - c_end) * L_ref * rel_lps_conc / A(T); c(t) = 1 - kappa*A(t)",
        }
        write_constants(consts)
        print("wrote [lps] to config/constants.toml")

    if args.out:
        out = bondkin.PROCESSED_DIR / "predictions" / args.out
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(bondkin.PROCESSED_DIR / "predictions" / args.base / "bonds", out / "bonds")
        new = base.copy()
        r = res.set_index("movie_id")
        for c in ("kon", "koff", "kdig", "kloss"):
            new.loc[r.index, c] = r[c]
        new["rel_lps_conc_used"] = r["rel_lps_conc"].reindex(new.index)
        new.reset_index().to_csv(out / "params.csv", index=False)
        man = json.loads((bondkin.PROCESSED_DIR / "predictions" / args.base /
                          "manifest.json").read_text())
        man.update({"version": args.out, "created_utc": now_utc(), "code": code_version(),
                    "command": "scripts/py scripts/kdig_from_profiles.py " + " ".join(
                        argv or sys.argv[1:]),
                    "method": man["method"].replace("; koff/kdig placeholder share", "")
                    + f"; bonds and D_anchor from {args.base}; kon, kloss, koff, kdig from the "
                      "LPS-depletion profiles (WP5): L_ref calibrated on the kinetics examples, "
                      f"prior mass {args.pi0} at kdig = 0, expected-loss decision",
                    "L_ref": L_hat})
        man["flags"]["kdig"] = ("WP5 interim: profile likelihood with calibrated L_ref; "
                                "test rel_lps_conc by a provisional rule")
        (out / "manifest.json").write_text(json.dumps(man, indent=2, default=str) + "\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
