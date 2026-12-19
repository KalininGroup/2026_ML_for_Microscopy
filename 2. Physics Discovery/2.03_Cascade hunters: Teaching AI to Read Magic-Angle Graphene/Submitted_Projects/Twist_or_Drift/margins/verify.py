"""Self-check of the margin confirmation test from the recorded sufficient statistics (stats.jsonl).

Independent code path: nothing here calls mcommon.statistics or any function of analyze.py.
1. Lock: digests of the protocol, code and fitter modules equal LOCK.json; every row is later than the lock.
2. Structure: 248 unique rows, 62 per block, group and material counts, L and M rows share their instrument draw,
   M rows miss exactly the removed member, all other rows hold 86 x 4 finite chi^2 values.
3. Row statistics recomputed from the stored chi^2 tables: best member, angle, margin, loss, wrong, edge.
4. Headline numbers of summary.json recomputed with separate code (counts, calibrated thresholds, rule tables,
   pairwise AUC by brute force, verdicts K1 to K4).
5. Optional (--refit N with --offgrid/--boundary): N rows, chosen with a fixed seed across groups, are rendered and
   fitted again and compared with the stored tables.

Usage: python verify.py [--stats stats.jsonl] [--summary summary.json] [--refit 6 --offgrid DIR --boundary DIR]
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import cascade_hunters as ch

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--stats", default=str(HERE / "stats.jsonl")); ap.add_argument("--summary", default=str(HERE / "summary.json"))
ap.add_argument("--refit", type=int, default=0); ap.add_argument("--offgrid"); ap.add_argument("--boundary")
ap.add_argument("--out", default=str(HERE / "verify.json"))
a = ap.parse_args()
checks = []


def check(name, ok, detail=""):
    checks.append(dict(check=name, ok=bool(ok), detail=str(detail)))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
# ---- 1. lock
lock = json.loads((HERE / "LOCK.json").read_text())
for n in ("PREREG.md", "mcommon.py", "run_test.py", "analyze.py"):
    check(f"lock digest {n}", sha(HERE / n) == lock["sha256"][n], lock["sha256"][n][:16])
import chid.fit, chid.posterior, chid.render, chreal.library
for m in (chid.fit, chid.posterior, chid.render, chreal.library):
    check(f"fitter digest {m.__name__}", sha(m.__file__) == lock["fitter"][m.__name__], lock["fitter"][m.__name__][:16])
rows = [json.loads(s) for s in Path(a.stats).read_text().splitlines() if s.strip()]
check("every row written after the lock", min(r["utc"] for r in rows) > lock["utc"], f"lock {lock['utc']}, first row {min(r['utc'] for r in rows)}, last row {max(r['utc'] for r in rows)}")

# ---- 2. structure
ids = [r["id"] for r in rows]
check("248 unique rows", len(ids) == 248 and len(set(ids)) == 248, len(ids))
blk = {}
for r in rows:
    blk[(r["cond"], r["rep"])] = blk.get((r["cond"], r["rep"]), 0) + 1
check("4 complete blocks of 62", blk == {("clean", 0): 62, ("task", 0): 62, ("task", 1): 62, ("task", 2): 62}, blk)
gm = {g: len({r["material"] for r in rows if r["group"] == g}) for g in "LMUOQ"}
check("materials per group", gm == dict(L=8, M=8, U=8, O=4, Q=3), gm)
check("L and M use the same 8 spectra", {r["material"] for r in rows if r["group"] == "L"} == {r["material"] for r in rows if r["group"] == "M"})
check("23 distinct spectra", len({r["material"] for r in rows}) == 23)
par = {}
same = True
for r in rows:
    k = (r["material"], r["cond"], r["rep"])
    same &= par.setdefault(k, r["params"]) == r["params"]
check("one instrument draw per (material, block), shared by windows and by L and M", same, len(par))
draws = {json.dumps(p, sort_keys=True) for (m, c, rep), p in par.items() if c == "task"}
check("69 distinct task instrument draws", len(draws) == 69, len(draws))
check("r_cf = 1 in every map", all(r["params"]["r_cf"] == 1.0 for r in rows))
check("clean maps are noiseless nominal", all(r["params"]["noise_white"] == 0 and r["params"]["V_cnp"] == 0 and r["params"]["T_exp"] == 11.6 for r in rows if r["cond"] == "clean"))
check("windows: 1600 pixels", all(r["npix"] == 1600 for r in rows))

# ---- 3. row statistics from the stored tables
idx = ch.theory_index()
names = sorted(x["name"] for x in idx)
lab = {x["name"]: (x["theta"], x["eps"], x["w0w1"]) for x in idx}
theta = np.array([lab[n][0] for n in names])
worst = 0.0
bad = []
struct_ok = True
for r in rows:
    T = np.array([[np.nan] * 4 if x is None else x for x in r["chi2"]], float)
    miss = np.isnan(T).all(1)
    if r["group"] == "M":
        struct_ok &= miss.sum() == 1 and names[int(np.flatnonzero(miss)[0])] == r["exclude"]
        struct_ok &= lab[r["exclude"]] == tuple(r["truth"])
    else:
        struct_ok &= miss.sum() == 0 and r["exclude"] is None
    c = np.nanmin(np.where(miss[:, None], np.inf, T), axis=1)
    order = np.argsort(c, kind="stable")
    k = int(order[0])
    j = next(int(i) for i in order[1:] if abs(theta[i] - theta[k]) > 1e-9)
    m = (c[j] - c[k]) / c[k]
    wrong = abs(theta[k] - r["truth"][0]) > 0.021
    edge = theta[k] in (theta.min(), theta.max())
    ok = (names[k] == r["best"] and names[j] == r["second"] and abs(theta[k] - r["theta_hat"]) < 1e-12 and wrong == r["wrong"]
          and edge == r["edge"] and abs(m - r["margin"]) <= 1e-12 * max(1, abs(m)) and abs(c[k] / r["npix"] - r["loss_pp"]) <= 1e-15)
    worst = max(worst, abs(m - r["margin"]))
    if not ok:
        bad.append(r["id"])
    r["_m"], r["_loss"], r["_wrong"], r["_edge"], r["_theta"] = float(m), float(c[k] / r["npix"]), bool(wrong), bool(edge), float(theta[k])
check("chi^2 tables: 86 x 4, removed member only in M", struct_ok)
check("row statistics recomputed from the tables", not bad, f"largest margin difference {worst:.2e}; mismatches {bad[:3]}")

# ---- 4. headline numbers, separate code
S = json.loads(Path(a.summary).read_text())
TH = 0.10
for r in rows:   # calibrated thresholds, own material left out
    ref = [x for x in rows if x["group"] == "L" and x["cond"] == r["cond"] and x["window"] == r["window"] and x["material"] != r["material"]]
    r["_tau"] = max(x["_loss"] for x in ref); r["_taum"] = min(x["_m"] for x in ref)


def pair_auc(pos, neg):
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


mism = []


def cmp(path, mine, theirs, tol=1e-12):
    if isinstance(mine, float) and theirs is not None:
        ok = abs(mine - theirs) <= tol
    else:
        ok = mine == theirs
    if not ok:
        mism.append((path, mine, theirs))


n_cmp = 0
for cond in ("clean", "task"):
    C = S["conditions"][cond]
    obs = [r for r in rows if r["cond"] == cond]
    for g in "LMUOQ":
        o = [r for r in obs if r["group"] == g]; G = C["groups"][g]
        flagged = sorted(mat for mat in {r["material"] for r in o}
                         if 2 * sum(r["_m"] < TH for r in o if r["material"] == mat) >= sum(1 for r in o if r["material"] == mat))
        for key, val in (("n_obs", len(o)), ("n_flag", sum(r["_m"] < TH for r in o)), ("n_wrong", sum(r["_wrong"] for r in o)),
                         ("n_flag_and_wrong", sum(r["_m"] < TH and r["_wrong"] for r in o)),
                         ("n_flag_loss", sum(r["_loss"] > r["_tau"] for r in o)),
                         ("margin_median", float(np.median([r["_m"] for r in o]))), ("margin_min", min(r["_m"] for r in o)),
                         ("margin_max", max(r["_m"] for r in o))):
            cmp(f"{cond}.{g}.{key}", val, G[key]); n_cmp += 1
        cmp(f"{cond}.{g}.flagged", flagged, sorted(G["materials_flagged_majority"])); n_cmp += 1
    for sname, groups in (("off_library_ipt", "MUO"), ("in_range_off_library_ipt", "MU"), ("all_ipt", "LMUO"), ("unseen_ipt", "UO")):
        o = [r for r in obs if r["group"] in groups]; X = C["sets"][sname]
        rules = {"R1_margin_0.10": lambda r: r["_m"] >= TH, "R2_margin_0.10_and_not_edge": lambda r: r["_m"] >= TH and not r["_edge"],
                 "RC_calibrated_loss": lambda r: r["_loss"] <= r["_tau"], "RM_calibrated_margin": lambda r: r["_m"] >= r["_taum"]}
        for rn, f in rules.items():
            t = [r for r in o if f(r)]
            for key, val in (("n", len(o)), ("n_wrong", sum(r["_wrong"] for r in o)), ("n_trusted", len(t)),
                             ("wrong_trusted", sum(r["_wrong"] for r in t)), ("n_flagged", len(o) - len(t)),
                             ("wrong_flagged", sum(r["_wrong"] for r in o) - sum(r["_wrong"] for r in t))):
                cmp(f"{cond}.{sname}.{rn}.{key}", val, X["rules"][rn][key]); n_cmp += 1
        w = [r for r in o if r["_wrong"]]; ok_ = [r for r in o if not r["_wrong"]]
        for key, val in (("auc_margin", pair_auc([-r["_m"] for r in w], [-r["_m"] for r in ok_])),
                         ("auc_loss_ratio", pair_auc([r["_loss"] / r["_tau"] for r in w], [r["_loss"] / r["_tau"] for r in ok_])),
                         ("auc_p_near", pair_auc([-r["p_near"] for r in w], [-r["p_near"] for r in ok_]))):
            cmp(f"{cond}.{sname}.{key}", val, X["ranking"][key], 1e-10); n_cmp += 1
    q2 = [r for r in obs if r["material"] == "qmc_plot2"]; u = [r for r in obs if r["group"] == "U"]
    nU = len([1 for mat in {r["material"] for r in u} if 2 * sum(r["_m"] < TH for r in u if r["material"] == mat) >= sum(1 for r in u if r["material"] == mat)])
    q_ok = 2 * sum(r["_m"] < TH for r in q2) >= len(q2)
    verdict = "SUPPORTED" if (q_ok and nU <= 1) else ("REFUTED" if (nU >= 3 or not q_ok) else "INCONCLUSIVE")
    for key, val in (("plot2_flagged", sum(r["_m"] < TH for r in q2)), ("U_materials_flagged_majority", nU), ("condition_verdict", verdict),
                     ("plot2_margin_max", max(r["_m"] for r in q2)), ("U_margin_min", min(r["_m"] for r in u)),
                     ("auc_plot2_vs_U_margin", pair_auc([-r["_m"] for r in q2], [-r["_m"] for r in u])),
                     ("auc_plot2_vs_U_loss", pair_auc([r["_loss"] / r["_tau"] for r in q2], [r["_loss"] / r["_tau"] for r in u]))):
        cmp(f"{cond}.K2.{key}", val, C["K2"][key], 1e-10); n_cmp += 1
    o = [r for r in obs if r["material"] in ("ipt_096_60_80", "ipt_114_60_80")]
    for key, val in (("n", len(o)), ("wrong", sum(r["_wrong"] for r in o)), ("trusted_by_R1", sum(r["_m"] >= TH for r in o)),
                     ("at_edge", sum(r["_edge"] for r in o)), ("trusted_by_loss", sum(r["_loss"] <= r["_tau"] for r in o))):
        cmp(f"{cond}.K4.{key}", val, C["K4"][key]); n_cmp += 1
check(f"summary.json reproduced by separate code ({n_cmp} numbers)", not mism, mism[:4])

# ---- 5. optional refit of a few rows
if a.refit:
    import mcommon as mc
    from chid.fit import Fitter
    rng = np.random.default_rng(20261719)
    pick = []
    for g in ("L", "M", "U", "O", "Q"):
        o = [r for r in rows if r["group"] == g and r["cond"] == "task"]
        pick += [o[int(i)] for i in rng.choice(len(o), size=max(1, a.refit // 5), replace=False)]
    pick += [r for r in rows if r["id"] == "clean0|Q|qmc_plot2|w1"]
    fitter = Fitter("hard"); v, g_ = mc.axes(); masks = mc.window_masks(v, g_)
    dmax = 0.0
    for r in pick:
        mat = mc.MATERIALS[r["material_index"]]
        Z, p, _, _ = mc.render(mc.cascade_of(mat, a.offgrid, a.boundary), r["cond"], r["material_index"], r["rep"], v, g_)
        mb, mg = masks[r["window"]]
        T, npix = mc.fit_window(fitter, Z[np.ix_(mb, mg)], v[mb], g_[mg], exclude=r["exclude"])
        T0 = np.array([[np.nan] * 4 if x is None else x for x in r["chi2"]], float)
        d = np.nanmax(np.abs(T - T0) / np.abs(T0))
        dmax = max(dmax, float(d))
    check(f"{len(pick)} rows rendered and fitted again", dmax < 1e-9, f"largest relative chi^2 difference {dmax:.2e}; rows {[r['id'] for r in pick]}")

ok = all(c["ok"] for c in checks)
Path(a.out).write_text(json.dumps(dict(all_pass=ok, n_checks=len(checks), checks=checks), indent=1))
print("ALL PASS" if ok else "FAILURES", len(checks), "checks")
sys.exit(0 if ok else 1)
