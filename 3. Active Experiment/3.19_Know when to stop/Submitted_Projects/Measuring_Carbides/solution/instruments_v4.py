"""V4_INSTRUMENT_PLAN.md test 1: the frozen v4 decision layer on other microscopes.

Inputs: run folders from run_v4_instruments.slurm (evaluate_v3.py --test-extras). The
error model and view ratios are fitted on each run set's training cross-fit rows, exactly
as decision_v4.py; held-out labels only score. Cost of a view = its recorded dwell time
(dataset metadata) x 1,048,576 px; a view a group lacks cannot be bought.

  python instruments_v4.py RUN_DIR [RUN_DIR ...] --out OUT_DIR --tag C
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import openpyxl
from scipy.stats import spearmanr

import decision_v4 as D

HERE = Path(__file__).resolve().parent
META = HERE.parent / "starter" / "data" / "raw" / "Metadata_All_Samples.xlsx"
INDEX = HERE / "results_v3" / "extras_index.json"
PX = 1024 * 1024
LAM = 0.01
STARTER_SET = ("Helios NanoLab", 10000)  # the starter's microscope and voltage


def dwell_by_file():
    ws = openpyxl.load_workbook(META, read_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    h = rows[0]
    return {r[0]: float(dict(zip(h, r))["Dwell Time"]) for r in rows[1:]}


def dp_avail(table, model, ratios, tol, lam, a_over_w=D.A_OVER_W):
    """decision_v4.dp_policy, except that views missing from the group cannot be bought."""
    S, trace = D.BL, []
    base = table[D.BL]["cost"]
    while True:
        u_now = table[S]["u"]
        memo = {}

        def V(vs, u):
            key = (vs, round(u, 2))
            if key in memo:
                return memo[key]
            best = (min(1 - model.p_good(round(u, 2), tol), a_over_w), None)
            for v in D.EXTRA:
                if v in vs.split("+"):
                    continue
                nxt = D.canon((*vs.split("+"), v))
                if nxt not in table:
                    continue
                c = (table[nxt]["cost"] - table[vs]["cost"]) / base
                val = lam * c + np.mean([V(nxt, u * r)[0] for r in ratios[(vs, nxt)]])
                if val < best[0] - 1e-12:
                    best = (val, nxt)
            memo[key] = best
            return best

        val, nxt = V(S, u_now)
        p = model.p_good(u_now, tol)
        trace.append(dict(views=S, p_good=round(p, 3)))
        if nxt is None:
            return S, 1 - p <= a_over_w, table[S]["cost"], trace
        S = nxt


def load_extras(run_dirs, dwell, groups):
    T = defaultdict(list)
    for d in run_dirs:
        for r in csv.DictReader(open(Path(d) / "extras_viewset_table.csv")):
            T[(r["variant"], r["group"], r["views"])].append(
                (100 * float(r["fraction"]), 100 * float(r["ref"]), r))
    tabs = defaultdict(dict)
    for (variant, g, vs), x in T.items():
        f = np.array([a for a, _, _ in x])
        fid = groups[g]["file_ids"]
        tabs[(variant, g)][vs] = dict(f=f.mean(), u=max(f.std(), D.U_MIN), ref=x[0][1], n=len(f),
                                      cost=sum(dwell[fid[v]] * 1e6 * PX for v in vs.split("+")))
    return tabs


def summarize(rows, tol):
    acc = [r for r in rows if r["accepted"]]
    within = [r["error_pp"] <= tol for r in acc]
    return dict(groups=len(rows), accepted=len(acc), wrong_stops=int(len(acc) - sum(within)),
                share_within=round(float(np.mean(within)), 3) if acc else None,
                mae_accepted=round(float(np.mean([r["error_pp"] for r in acc])), 2) if acc else None,
                mean_cost_x=round(float(np.mean([r["cost_x"] for r in rows])), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="C")
    a = ap.parse_args()
    groups = {g["region"]: g for g in json.loads(INDEX.read_text())["regions"]}
    dwell = dwell_by_file()
    starter, train = D.load(a.runs)
    starter_ref = {roi: t[D.BL]["ref"] for spec in starter for roi, t in starter[spec].items()}
    tabs = load_extras(a.runs, dwell, groups)
    models = {}
    for spec in sorted({g["specimen"] for g in groups.values()}):
        cs = train[spec]["cross_specimen"]
        assert cs and all(r["target"] != spec for r in cs)
        models[spec] = (D.ErrorModel(cs), D.u_ratios(cs))
    fixed, policy = [], []
    for (variant, g), tab in sorted(tabs.items()):
        info = groups[g]
        sset = "starter_microscope" if (info["sem"], info["voltage"]) == STARTER_SET else "new"
        model, ratios = models[info["specimen"]]
        for vs, d in tab.items():
            fixed.append(dict(variant=variant, set=sset, group=g, sem=info["sem"],
                              voltage=info["voltage"], specimen=info["specimen"], views=vs,
                              error_pp=abs(d["f"] - d["ref"]), u_pp=d["u"], ref_pp=d["ref"]))
        for tol in D.TOLS:
            vs, acc, cost, trace = dp_avail(tab, model, ratios, tol, LAM)
            policy.append(dict(variant=variant, set=sset, group=g, sem=info["sem"],
                               voltage=info["voltage"], specimen=info["specimen"], tol=tol,
                               views=vs, accepted=acc, cost_x=cost / tab[D.BL]["cost"],
                               error_pp=abs(tab[vs]["f"] - tab[vs]["ref"]),
                               p_good=trace[-1]["p_good"]))
    res = dict(runs=[str(p) for p in a.runs], lam=LAM, defaults=dict(
        S_TAU=D.S_TAU, A_OVER_W=D.A_OVER_W, U_MIN=D.U_MIN),
        tau_post_mean_pp={s: m.tau_mean for s, (m, _) in models.items()}, sets={})
    for variant in ("crop", "full"):
        for sset in ("new", "starter_microscope"):
            F = [r for r in fixed if r["variant"] == variant and r["set"] == sset]
            P = [r for r in policy if r["variant"] == variant and r["set"] == sset]
            if not F:
                continue
            key = f"{variant}/{sset}"
            out = dict(n_groups=len({r["group"] for r in F}), fixed={}, stop_rule={}, per_sem={})
            for vs in ("bse_low", "bse_low+se_low", D.ALL4):
                e = [r["error_pp"] for r in F if r["views"] == vs]
                out["fixed"][vs] = dict(n=len(e), mae=round(float(np.mean(e)), 2))
            out["spearman_u_vs_error"] = round(float(spearmanr([r["u_pp"] for r in F],
                                                                [r["error_pp"] for r in F])[0]), 3)
            for tol in D.TOLS:
                out["stop_rule"][f"{tol:g}"] = summarize([r for r in P if r["tol"] == tol], tol)
            for sem in sorted({r["sem"] for r in F}):
                out["per_sem"][sem] = dict(
                    bse_low_se_low_mae=round(float(np.mean([r["error_pp"] for r in F
                                                            if r["sem"] == sem and r["views"] == "bse_low+se_low"])), 2),
                    **{f"stop@{tol:g}": summarize([r for r in P if r["sem"] == sem and r["tol"] == tol], tol)
                       for tol in D.TOLS})
            res["sets"][key] = out
    dref = [abs(t[D.BL]["ref"] - starter_ref[groups[g]["specimen"] + "_" + groups[g]["kind"] + "_"
                                              + groups[g]["key"][4]])
            for (variant, g), t in tabs.items() if variant == "crop"]
    res["crop_alignment_max_ref_diff_pp"] = round(float(max(dref)), 3)
    prim = res["sets"]["crop/new"]["stop_rule"]["10"]
    res["criterion"] = dict(rule="crop/new at 10 pp: share of accepted within 10 pp >= 0.8",
                            share_within=prim["share_within"], accepted=prim["accepted"],
                            holds=None if not prim["accepted"] else prim["share_within"] >= 0.8)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"instruments_{a.tag}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for name, rows in (("fixed", fixed), ("policy", policy)):
        with open(a.out / f"instruments_{name}_rows_{a.tag}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_sem"} for k, v in res["sets"].items()}, indent=1))
    print(json.dumps(res["criterion"]))
    print(json.dumps(res["tau_post_mean_pp"]), "crop ref diff (pp):", res["crop_alignment_max_ref_diff_pp"])


if __name__ == "__main__":
    main()
