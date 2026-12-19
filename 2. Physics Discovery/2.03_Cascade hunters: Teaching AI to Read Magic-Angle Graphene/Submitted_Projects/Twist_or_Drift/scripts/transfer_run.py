"""Layers A and B of the transfer study: learn a correction of the IPT spectrum at one temperature and test it at the
other temperature on filling intervals that were not used for learning.

Protocol: results/transfer_model/PREREG_TRANSFER.md, which must be stamped before this script runs (it is the first
code of ours that reads the 46.4 K CT-QMC reference).

    python scripts/transfer_run.py                                   # -> results/transfer_model/confirm.json
    python scripts/transfer_run.py --kappa 2 --out results/transfer_model/confirm_kappa2.json
"""
import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "src"))
import transfer_common as tc
from chreal import features as ft

ap = argparse.ArgumentParser()
ap.add_argument("--kappa", type=float, default=1.0, help="weight of A_c in the IPT total")
ap.add_argument("--out", default="results/transfer_model/confirm.json")
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--dry", action="store_true", help="smoke test: the 11.6 K CT-QMC file stands in for the 46.4 K one; no stamp needed")
a = ap.parse_args()

if a.dry:                                                            # never touches cascade_plot_6
    tc.QMC_FILES[46.4] = tc.QMC_FILES[11.6]
    stamp = dict(dry_run=True)
else:
    stamp = json.loads((tc.OUT / "prereg_stamp.json").read_text())
    assert stamp["prereg_sha256"] == tc.sha256(tc.OUT / "PREREG_TRANSFER.md"), "protocol changed after the stamp"

TS = (11.6, 46.4)
METHODS = ("C0", "C1", "C2", "W", "C3", "C4")
E75 = np.arange(-75.0, 75.0 + 1e-9, 0.25)
tg = tc.TARGETS
iv = tc.interval_of(tg)
ipt = {T: tc.load_ipt(T) for T in TS}
src = {T: tc.Source(ipt[T], a.kappa) for T in TS}
Q = {T: tc.qmc_rows(T) for T in TS}
Qw = {T: tc.qmc_rows(T, E=tc.W_WIDE, normalize=False) for T in TS}
Qf = {T: tc.qmc_rows(T, smooth=0.0, E=tc.E_FEAT, normalize=False) for T in TS}
Qs = {T: dict(wide=tc.qmc_rows(T, E=E75), raw=tc.qmc_rows(T, smooth=0.0)) for T in TS}
ipt_rows = {T: src[T].has_row(tg) for T in TS}                      # IPT converged at the target filling itself
qmc_ok = {T: tc.qmc_support(T, tg) for T in TS}                      # CT-QMC brackets the target within QMC_MAX_GAP
usable = ipt_rows[TS[0]] & ipt_rows[TS[1]] & qmc_ok[TS[0]] & qmc_ok[TS[1]]   # common support, frozen before any fit
frac = tg - np.floor(tg + 1e-9)
mid = (frac >= 0.35 - 1e-9) & (frac <= 0.65 + 1e-9)
r4 = lambda v: [None if not np.isfinite(x) else round(float(x), 4) for x in np.atleast_1d(v)]


def feats(M):
    return ft.ridge(M, tc.E_FEAT, 60.0, 1.5), ft.side_branch(M, tc.E_FEAT, 60.0, 1.5, 6.0)


def tv_all(Tl, Tt, R, fitted, tab):
    """Cost per row at temperature Tt for every method and reference; fallback flags of the warped methods."""
    out, fb_any = {}, np.zeros(len(R), bool)
    for m in fitted:
        P, fb = src[Tt].predict(m, fitted[m]["x"], tg[R]); out[m] = tc.tv_rows(P, Q[Tt][R]); fb_any |= fb
    if tab is not None:
        out["N1"] = tc.tv_rows(src[Tt].predict("N1", None, tg[R], table=tab)[0], Q[Tt][R])
    out["P"] = tc.tv_rows(Q[Tl][R], Q[Tt][R])
    c0t, c0l = src[Tt].predict("C0", [], tg[R])[0], src[Tl].predict("C0", [], tg[R])[0]
    Rr = np.clip(Q[Tl][R] + c0t - c0l, 0.0, None)
    out["R"] = tc.tv_rows(Rr / np.trapezoid(Rr, tc.E_EVAL, axis=1)[:, None], Q[Tt][R])
    return out, fb_any


def learn(Tl, rows, methods=METHODS, with_table=True):
    fitted = {}
    for m in methods:
        t0 = time.perf_counter(); x, c, ne = tc.fit(src[Tl], m, Q[Tl], tg, rows)
        fitted[m] = dict(x=[round(float(v), 4) for v in x], learn_cost=round(c, 5), n_eval=ne, seconds=round(time.perf_counter() - t0, 1))
    return fitted, (tc.ot_table(src[Tl], Qw[Tl], tg, rows) if with_table else None)


def cell(job):
    Tl, Tt, fold = job
    tr, te = tc.FOLDS[fold]
    r_l = np.where(np.isin(iv, tr) & usable)[0]; r_t = np.where(np.isin(iv, te) & usable)[0]; r_b = np.where((iv == -1) & usable)[0]
    fitted, tab = learn(Tl, r_l)
    out = dict(learn_T=Tl, test_T=Tt, fold=fold, learn_intervals=list(tr), test_intervals=list(te), fitted=fitted,
               n_learn=len(r_l), n_test=len(r_t), test_fillings=tg[r_t].tolist(), ot_displacement_at=dict(
                   w=[-60, -40, -20, -10, 0, 10, 20, 40, 60], d=r4(np.interp([-60, -40, -20, -10, 0, 10, 20, 40, 60], tab[0], tab[1]))))
    tv, fb = tv_all(Tl, Tt, r_t, fitted, tab)
    out["test"] = dict(mean={m: round(float(v.mean()), 5) for m, v in tv.items()}, by_row={m: r4(v) for m, v in tv.items()},
                       n_fallback=int(fb.sum()), fallback_fillings=tg[r_t][fb].tolist(),
                       strict_mean={m: (round(float(v[~fb].mean()), 5) if (~fb).any() else None) for m, v in tv.items()},
                       by_interval={str(k): dict(n=int((iv[r_t] == k).sum()), **{m: round(float(v[iv[r_t] == k].mean()), 5) for m, v in tv.items()})
                                    for k in te if (iv[r_t] == k).any()})
    out["boundary"] = {m: round(float(v.mean()), 5) for m, v in tv_all(Tl, Tt, r_b, fitted, tab)[0].items()}
    out["same_T_out_of_block"] = {m: round(float(v.mean()), 5) for m, v in tv_all(Tl, Tl, r_t, fitted, tab)[0].items() if m not in ("P", "R")}
    out["other_T_in_block"] = {m: round(float(v.mean()), 5) for m, v in tv_all(Tl, Tt, r_l, fitted, tab)[0].items()}
    sens = {}
    for key, kw, E in (("wide75", dict(E=E75), E75), ("raw", dict(smooth=0.0), tc.E_EVAL)):
        Qt = Qs[Tt]["wide" if key == "wide75" else "raw"][r_t]; Ql = Qs[Tl]["wide" if key == "wide75" else "raw"][r_t]
        sens[key] = {m: round(float(tc.tv_rows(src[Tt].predict(m, fitted[m]["x"], tg[r_t], **kw)[0], Qt, E).mean()), 5) for m in ("C0", "C1", "C2", "C3")}
        sens[key]["P"] = round(float(tc.tv_rows(Ql, Qt, E).mean()), 5)
    out["sensitivity"] = sens
    # Layer B: features on the test rows at the test temperature
    rq, bq = feats(Qf[Tt][r_t]); rp, bp = feats(Qf[Tl][r_t])
    fe = dict(target=dict(ridge=r4(rq), branch=r4(bq)), P=dict(ridge=r4(rp), branch=r4(bp)), mid_rows=tg[r_t][mid[r_t]].tolist())
    for m in list(fitted) + ["N1"]:
        M = src[Tt].predict(m, fitted[m]["x"] if m in fitted else None, tg[r_t], table=tab if m == "N1" else None, smooth=0.0, E=tc.E_FEAT, normalize=False)[0]
        rm, bm = feats(M)
        fe[m] = dict(ridge=r4(rm), branch=r4(bm))
    out["features"] = fe
    return out


def deploy(Tl):
    """All-observed fit: every usable non-integer row of one temperature (used for the equal-information control and by Layers C, D)."""
    r_all = np.where((iv >= 0) & usable)[0]
    fitted, tab = learn(Tl, r_all, methods=("C0", "C1", "C2", "C3"))
    Tt = TS[1] if Tl == TS[0] else TS[0]
    out = dict(learn_T=Tl, n_learn=len(r_all), fitted=fitted, other_T=Tt)
    tv, fb = tv_all(Tl, Tt, r_all, fitted, tab)
    out["other_T_all_rows"] = dict(mean={m: round(float(v.mean()), 5) for m, v in tv.items()}, n_fallback=int(fb.sum()),
                                   by_interval={str(k): dict(n=int((iv[r_all] == k).sum()), **{m: round(float(v[iv[r_all] == k].mean()), 5) for m, v in tv.items()})
                                                for k in range(4) if (iv[r_all] == k).any()})
    out["same_T_all_rows"] = {m: round(float(v.mean()), 5) for m, v in tv_all(Tl, Tl, r_all, fitted, tab)[0].items() if m not in ("P", "R")}
    return out


PARTS = tc.ROOT / (a.out[:-5] + "_parts")                             # finite, resumable batches (one file per job)
SIG = dict(common=tc.sha256(HERE / "transfer_common.py"), run=tc.sha256(Path(__file__)), kappa=a.kappa, dry=bool(a.dry))


def run_task(task):
    """One cell or one all-observed fit. A finished job is stored and reused only if code and options are unchanged."""
    kind, job = task
    f = PARTS / (kind + "_" + "_".join(str(v) for v in (job if isinstance(job, tuple) else (job,))) + ".json")
    if f.exists():
        z = json.loads(f.read_text())
        if z["sig"] == SIG:
            return z["result"]
    r = cell(job) if kind == "cell" else deploy(job)
    PARTS.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(dict(sig=SIG, result=r))); tmp.replace(f)
    return json.loads(json.dumps(r))


def branch_error(c, m):
    t = np.array([np.nan if v is None else v for v in c["features"]["target"]["branch"]], float)
    p = np.array([np.nan if v is None else v for v in c["features"][m]["branch"]], float)
    sel = np.isin(np.round(c["test_fillings"], 1), np.round(c["features"]["mid_rows"], 1)) & np.isfinite(t) & np.isfinite(p)
    return np.abs(p - t)[sel]


def pinned_disagreement(c, m):
    t = np.array(c["features"]["target"]["ridge"], float); p = np.array(c["features"][m]["ridge"], float)
    return float(np.mean((np.abs(t) <= 4.0) != (np.abs(p) <= 4.0))), float(np.mean(np.abs(t - p)))


if __name__ == "__main__":
    t0 = time.perf_counter()
    jobs = [(Tl, Tt, f) for Tl, Tt in ((11.6, 46.4), (46.4, 11.6)) for f in tc.FOLDS]
    with get_context("fork").Pool(a.workers) as pool:
        done = pool.map(run_task, [("cell", j) for j in jobs] + [("deploy", T) for T in TS], chunksize=1)
    cells, deploys = done[:len(jobs)], done[len(jobs):]
    L = lambda c, m: c["test"]["mean"][m]
    red = [1 - L(c, "C3") / L(c, "C0") for c in cells]
    verdict = dict(
        H1_C3_below_C0_all_cells=all(L(c, "C3") < L(c, "C0") for c in cells), H1_C3_below_C1_all_cells=all(L(c, "C3") < L(c, "C1") for c in cells),
        H1_mean_relative_reduction=round(float(np.mean(red)), 4), H1_reduction_by_cell=[round(float(v), 4) for v in red],
        H1b_C3_below_C2_all_cells=all(L(c, "C3") < L(c, "C2") for c in cells), H2_C3_below_P_all_cells=all(L(c, "C3") < L(c, "P") for c in cells),
        overfit_flag_by_cell=[bool(c["fitted"]["C4"]["learn_cost"] < c["fitted"]["C3"]["learn_cost"] and not L(c, "C4") < L(c, "C3")) for c in cells])
    verdict["H1"] = bool(verdict["H1_C3_below_C0_all_cells"] and verdict["H1_C3_below_C1_all_cells"] and verdict["H1_mean_relative_reduction"] >= 0.25)
    verdict["H2"] = bool(verdict["H1"] and verdict["H2_C3_below_P_all_cells"])
    # robustness, not a criterion: every test interval weighted equally instead of every row
    Le = lambda c, m: float(np.mean([v[m] for v in c["test"]["by_interval"].values()]))
    verdict["equal_interval_weighting"] = dict(
        by_cell=[{m: round(Le(c, m), 5) for m in ("C0", "C1", "C2", "W", "C3", "C4", "N1", "P", "R")} for c in cells],
        C3_below_C0_all_cells=all(Le(c, "C3") < Le(c, "C0") for c in cells), C3_below_C1_all_cells=all(Le(c, "C3") < Le(c, "C1") for c in cells),
        C3_below_C2_all_cells=all(Le(c, "C3") < Le(c, "C2") for c in cells), C3_below_P_all_cells=all(Le(c, "C3") < Le(c, "P") for c in cells),
        mean_relative_reduction=round(float(np.mean([1 - Le(c, "C3") / Le(c, "C0") for c in cells])), 4))
    # equal-information control for H2: all-observed fit against persistence on the same rows
    verdict["all_observed_C3_below_P"] = [bool(d["other_T_all_rows"]["mean"]["C3"] < d["other_T_all_rows"]["mean"]["P"]) for d in deploys]
    h3 = {}
    for Tl, Tt in ((11.6, 46.4), (46.4, 11.6)):
        cs = [c for c in cells if c["learn_T"] == Tl]
        e = {m: np.concatenate([branch_error(c, m) for c in cs]) for m in ("C0", "C1", "C2", "C3", "N1", "P")}
        h3[f"{Tl}->{Tt}"] = dict(n={m: int(len(v)) for m, v in e.items()}, mean_abs_error_meV={m: (round(float(v.mean()), 3) if len(v) else None) for m, v in e.items()},
                                  pinned_disagreement={m: round(float(np.mean([pinned_disagreement(c, m)[0] for c in cs])), 4) for m in ("C0", "C1", "C2", "W", "C3", "N1", "P")},
                                  ridge_mae_meV={m: round(float(np.mean([pinned_disagreement(c, m)[1] for c in cs])), 3) for m in ("C0", "C1", "C2", "W", "C3", "N1", "P")})
    ok3 = [(d["mean_abs_error_meV"]["C3"] is not None and d["mean_abs_error_meV"]["C0"] is not None
            and d["mean_abs_error_meV"]["C3"] <= 0.5 * d["mean_abs_error_meV"]["C0"]) for d in h3.values()]
    verdict["H3"] = bool(all(ok3)); verdict["H3_by_direction"] = ok3
    ph = {T: tc.qmc_ph_consistency(T, tg) for T in TS}
    res = dict(protocol=stamp, kappa=a.kappa, usable_fillings=tg[usable].tolist(), n_usable=int(usable.sum()),
               support=dict(ipt_rows={str(T): tg[ipt_rows[T]].tolist() for T in TS}, qmc_supported={str(T): tg[qmc_ok[T]].tolist() for T in TS},
                            qmc_table={str(T): tc.qmc_info(T) for T in TS}, n_by_interval={str(k): int(((iv == k) & usable).sum()) for k in (-1, 0, 1, 2, 3)}),
               qmc_particle_hole_cost={str(T): dict(n=int(np.isfinite(ph[T][usable]).sum()), mean=round(float(np.nanmean(ph[T][usable])), 5),
                                                     max=round(float(np.nanmax(ph[T][usable])), 5), by_row=r4(ph[T])) for T in TS},
               hashes=dict(common=SIG["common"], run=SIG["run"],
                           code_matches_stamp=bool(stamp.get("files", {}).get("scripts/transfer_common.py") == SIG["common"]
                                                   and stamp.get("files", {}).get("scripts/transfer_run.py") == SIG["run"]),
                           qmc={str(T): tc.sha256(tc.data_dir() / "theory/qmc" / tc.QMC_FILES[T][0] / tc.QMC_FILES[T][1]) for T in TS}),
               cells=cells, deploy=deploys, features=h3, verdict=verdict, seconds=round(time.perf_counter() - t0, 1),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (tc.ROOT / a.out).write_text(json.dumps(res, indent=1))
    for c in cells:
        print(f"{c['learn_T']}->{c['test_T']} {c['fold']:4s} n={c['n_test']:2d} fb={c['test']['n_fallback']} | " + " ".join(f"{m} {c['test']['mean'][m]:.3f}" for m in ("C0", "C1", "C2", "W", "C3", "C4", "N1", "P", "R"))
              + f" | C1 {c['fitted']['C1']['x']} C3 {c['fitted']['C3']['x']} C4 {c['fitted']['C4']['x']}")
        print("      same-T out-of-block:", c["same_T_out_of_block"], "| learn cost:", {m: c["fitted"][m]["learn_cost"] for m in METHODS})
    for d in deploys:
        print("deploy", d["learn_T"], {m: d["fitted"][m]["x"] for m in ("C1", "C2", "C3")}, "-> other T all rows:", d["other_T_all_rows"]["mean"])
    print("features:", json.dumps(h3))
    print("verdict:", json.dumps(verdict))
    print("seconds", res["seconds"])
