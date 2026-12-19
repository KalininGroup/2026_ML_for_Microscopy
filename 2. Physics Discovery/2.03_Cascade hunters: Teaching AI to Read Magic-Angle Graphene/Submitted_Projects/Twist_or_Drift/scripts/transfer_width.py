"""POST HOC, EXPLORATORY (not part of the stamped protocol): is the remaining disagreement a matter of width?

Written after the confirmatory run and after looking at held-out spectra (docs/figures/transfer_spectra.png): the
CT-QMC spectra are much broader than the IPT ones, and a monotone map of the energy axis cannot broaden a peak
(a compression even narrows it). This script adds ONE parameter, a Gaussian broadening g (meV) applied to the IPT
spectrum after the energy map, and repeats the design of Layer A unchanged: same rows, folds, cells, cost, fitting on
learning rows only.

    B      broadening only                       1 parameter
    C1+B   one energy scale, then broadening     2 parameters
    C3+B   the registered C3, then broadening    5 parameters (local refinement started from the stored C3 fit)

Nothing here changes a registered verdict. The family was chosen after seeing test rows, the kernel shape (Gaussian)
was not explored, and no fresh data were available to confirm it: read the numbers as a description of where the
residual sits, not as a validated correction.

    python scripts/transfer_width.py            # -> results/transfer_model/posthoc_width.json
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import transfer_common as tc

G_MAX = 15.0
TS = (11.6, 46.4)
conf = json.loads((tc.OUT / "confirm.json").read_text())
tg = tc.TARGETS
iv = tc.interval_of(tg)
usable = np.isin(np.round(tg, 1), np.round(conf["usable_fillings"], 1))
src = {T: tc.Source(tc.load_ipt(T)) for T in TS}
Q = {T: tc.qmc_rows(T) for T in TS}
BASE = {"B": "C0", "C1+B": "C1", "C3+B": "C3"}


def predict(T, base, x, g, rows):
    A, _ = src[T].corrected(base, x, tg[rows])
    if g > 0:
        A = gaussian_filter1d(A, g / (src[T].w[1] - src[T].w[0]), axis=-1, mode="nearest")
    return tc.to_eval(A, src[T].w)


def cost(T, base, x, g, rows, Tq=None):
    return tc.tv_rows(predict(T, base, x, g, rows), Q[Tq or T][rows])


def fit(T, fam, rows, x_stored):
    base = BASE[fam]
    ne = tc.SPECS[base][1] + 2 * tc.SPECS[base][2]

    def f(p):
        if not (0.0 <= p[-1] <= G_MAX) or not tc.feasible(base, p[:ne]):
            return 2.0
        return float(cost(T, base, p[:ne], p[-1], rows).mean())

    starts = {"B": [[1.0], [3.0], [6.0]], "C1+B": [[s, g] for s in (x_stored["C1"][0], 1.0) for g in (2.0, 5.0)],
              "C3+B": [list(x_stored["C3"]) + [g] for g in (2.0, 5.0)] + [[1.0, 1.0, 0.25, 0.75, 4.0]]}[fam]
    best = None
    for p0 in starts:
        r = minimize(f, np.array(p0, float), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=900))
        if best is None or r.fun < best.fun - 1e-9:
            best = r
    return [round(float(v), 4) for v in best.x], round(float(best.fun), 5)


def cell(job):
    Tl, Tt, fold = job
    tr, te = tc.FOLDS[fold]
    r_l = np.where(np.isin(iv, tr) & usable)[0]; r_t = np.where(np.isin(iv, te) & usable)[0]; r_b = np.where((iv == -1) & usable)[0]
    c0 = [c for c in conf["cells"] if c["learn_T"] == Tl and c["fold"] == fold][0]
    stored = {m: c0["fitted"][m]["x"] for m in ("C1", "C3")}
    out = dict(learn_T=Tl, test_T=Tt, fold=fold, test_intervals=list(te), n_test=len(r_t), fitted={}, learn_cost={}, test={}, boundary={}, same_T_out_of_block={}, by_interval={})
    for fam in BASE:
        p, c = fit(Tl, fam, r_l, stored)
        ne = len(p) - 1
        out["fitted"][fam] = p; out["learn_cost"][fam] = c
        tv = cost(Tt, BASE[fam], p[:ne], p[-1], r_t)
        out["test"][fam] = round(float(tv.mean()), 5)
        out["by_interval"][fam] = {str(k): round(float(tv[iv[r_t] == k].mean()), 5) for k in te}
        out["boundary"][fam] = round(float(cost(Tt, BASE[fam], p[:ne], p[-1], r_b).mean()), 5)
        out["same_T_out_of_block"][fam] = round(float(cost(Tl, BASE[fam], p[:ne], p[-1], r_t).mean()), 5)
    for m in ("C0", "C1", "C3"):                                    # recomputed with this code path: must equal confirm.json
        out["test"][m] = round(float(cost(Tt, m, c0["fitted"][m]["x"], 0.0, r_t).mean()), 5)
    out["test"]["P"] = c0["test"]["mean"]["P"]
    out["check_equals_confirm"] = bool(all(abs(out["test"][m] - c0["test"]["mean"][m]) < 2e-5 for m in ("C0", "C1", "C3")))
    return out


def deploy(Tl):
    r_all = np.where((iv >= 0) & usable)[0]
    Tt = TS[1] if Tl == TS[0] else TS[0]
    d0 = [d for d in conf["deploy"] if d["learn_T"] == Tl][0]
    stored = {m: d0["fitted"][m]["x"] for m in ("C1", "C3")}
    out = dict(learn_T=Tl, fitted={}, same_T_all_rows={}, other_T_all_rows=dict(P=d0["other_T_all_rows"]["mean"]["P"], C3=d0["other_T_all_rows"]["mean"]["C3"], C0=d0["other_T_all_rows"]["mean"]["C0"]))
    for fam in BASE:
        p, c = fit(Tl, fam, r_all, stored)
        out["fitted"][fam] = p; out["same_T_all_rows"][fam] = c
        out["other_T_all_rows"][fam] = round(float(cost(Tt, BASE[fam], p[:-1], p[-1], r_all).mean()), 5)
    return out


def run(task):
    return cell(task[1]) if task[0] == "cell" else deploy(task[1])


if __name__ == "__main__":
    t0 = time.perf_counter()
    jobs = [("cell", (Tl, Tt, f)) for Tl, Tt in ((11.6, 46.4), (46.4, 11.6)) for f in tc.FOLDS] + [("deploy", T) for T in TS]
    with get_context("fork").Pool(2) as pool:
        done = pool.map(run, jobs, chunksize=1)
    cells, deploys = done[:4], done[4:]
    fams = ("C0", "C1", "C3", "B", "C1+B", "C3+B", "P")
    summary = dict(mean_cost={m: round(float(np.mean([c["test"][m] for c in cells])), 4) for m in fams},
                   mean_relative_reduction_vs_C0={m: round(float(np.mean([1 - c["test"][m] / c["test"]["C0"] for c in cells])), 4) for m in fams if m != "C0"},
                   below_C3_cells={m: int(sum(c["test"][m] < c["test"]["C3"] for c in cells)) for m in ("B", "C1+B", "C3+B")},
                   below_P_cells={m: int(sum(c["test"][m] < c["test"]["P"] for c in cells)) for m in ("B", "C1+B", "C3+B")},
                   broadening_meV={f"{c['learn_T']} K, {c['fold']}": {fam: c["fitted"][fam][-1] for fam in BASE} for c in cells},
                   broadening_all_rows_meV={str(d["learn_T"]): {fam: d["fitted"][fam][-1] for fam in BASE} for d in deploys},
                   recomputed_costs_equal_confirm=bool(all(c["check_equals_confirm"] for c in cells)))
    res = dict(status="POST HOC, EXPLORATORY; written after the confirmatory run and after looking at held-out spectra; changes no registered verdict",
               stamped_protocol=conf["protocol"]["prereg_sha256"], kernel="Gaussian, width g in meV, applied after the energy map", g_max=G_MAX,
               cells=cells, deploy=deploys, summary=summary, seconds=round(time.perf_counter() - t0, 1), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (tc.OUT / "posthoc_width.json").write_text(json.dumps(res, indent=1))
    for c in cells:
        print(f"{c['learn_T']}->{c['test_T']} {c['fold']:4s} | " + " ".join(f"{m} {c['test'][m]:.3f}" for m in fams) + f" | g: {[c['fitted'][f][-1] for f in BASE]} | C3+B {c['fitted']['C3+B']} | same-T {c['same_T_out_of_block']}")
    for d in deploys:
        print("all rows", d["learn_T"], d["fitted"], "same T", d["same_T_all_rows"], "other T", d["other_T_all_rows"])
    print("summary", json.dumps(summary))
