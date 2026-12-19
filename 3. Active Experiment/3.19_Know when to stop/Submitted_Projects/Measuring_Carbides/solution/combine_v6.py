"""v6: v4 arm B combined with the v5 pool (V6_PLAN.md). CPU only, existing runs.

Post-hoc. Candidates are scored by the decision layer's loss on cross-validated training
rows; the lowest is v6 (it must beat the pool by more than one abstention). Held-out
labels only score. The decision layer is decision_v4.py unchanged.

  python combine_v6.py --out results_v6
  python combine_v6.py --out results_v6/replication --seeds-b 5-9 --seeds-e 5-9 --only SELECTED
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import decision_v4 as D
import instruments_v4 as I

HERE = Path(__file__).resolve().parent
ROOTS = {"B": HERE / "results_v4/instrument_runs", "C": HERE / "results_v4/instrument_runs",
         "D": HERE / "results_v5/runs", "E": HERE / "results_v5/runs", "F": HERE / "results_v5/runs"}
PREFIX = {"B": "inst_v4B", "C": "inst_v4C", "D": "v5D", "E": "v5E", "F": "v5F"}
LAM, A_OVER_W, GUARD = 0.01, D.A_OVER_W, (2.0, 98.0)
CANDIDATES = ("pool", "B-check", "B-spread", "pool -> B-check", "pool -> B-spread")
REFERENCES = ("v4 B",)


def run_dirs(arm, seeds, extra_roots=()):
    out = []
    for s in seeds:
        hits = [r / f"{PREFIX[arm]}_s{s}" for r in (ROOTS[arm], *extra_roots)
                if (r / f"{PREFIX[arm]}_s{s}").exists()]
        assert len(hits) >= 1, (arm, s)
        out.append(hits[0])
    return out


def load_set(dirs, dwell, groups):
    """test[fold][roi][vs], cs[fold] rows, extras[fold][(variant, group)][vs]."""
    test, train = D.load(dirs)
    exf = defaultdict(dict)
    for key, tab in I.load_extras(dirs, dwell, groups).items():
        exf[groups[key[1]]["specimen"]][key] = tab
    return dict(test=test, cs={f: train[f]["cross_specimen"] for f in test}, extras=exf)


def combine_table(b, o, p, mode):
    """One region's tables -> candidate table (f from B; u by mode)."""
    out = {}
    for vs in b:
        if vs not in o or vs not in p:
            continue
        if mode == "B-check":
            u = np.hypot(b[vs]["u"], b[vs]["f"] - o[vs]["f"])
        else:  # B-spread
            u = max(b[vs]["u"], p[vs]["u"])
        out[vs] = dict(b[vs], u=max(float(u), D.U_MIN))
    return out


def combine_rows(b_rows, o_rows, p_rows, mode):
    key = lambda r: (r["roi"], r["vs"])
    O, P = {key(r): r for r in o_rows}, {key(r): r for r in p_rows}
    out = []
    for r in b_rows:
        k = key(r)
        if mode == "B-check":
            u = np.hypot(r["u"], r["f"] - O[k]["f"])
        else:
            u = max(r["u"], P[k]["u"])
        out.append(dict(r, u=max(float(u), D.U_MIN)))
    return out


def build(seeds_b, seeds_e, extra_roots):
    groups = {g["region"]: g for g in json.loads(I.INDEX.read_text())["regions"]}
    dwell = I.dwell_by_file()
    seeds = {a: range(5) for a in "CDF"}
    seeds["B"], seeds["E"] = seeds_b, seeds_e
    dirs = {a: run_dirs(a, seeds[a], extra_roots) for a in "BCDEF"}
    S = {"v4 B": load_set(dirs["B"], dwell, groups),
         "O": load_set([d for a in "CDEF" for d in dirs[a]], dwell, groups),
         "pool": load_set([d for a in "BCDEF" for d in dirs[a]], dwell, groups)}
    b, o, p = S["v4 B"], S["O"], S["pool"]
    for mode in ("B-check", "B-spread"):
        S[mode] = dict(
            test={f: {roi: combine_table(b["test"][f][roi], o["test"][f][roi], p["test"][f][roi], mode)
                      for roi in b["test"][f]} for f in b["test"]},
            cs={f: combine_rows(b["cs"][f], o["cs"][f], p["cs"][f], mode) for f in b["cs"]},
            extras={f: {k: combine_table(t, o["extras"][f].get(k, {}), p["extras"][f].get(k, {}), mode)
                        for k, t in b["extras"][f].items()} for f in b["extras"]})
    return S, groups, {a: [d.name for d in v] for a, v in dirs.items()}


# ------------------------------------------------------------- rules ----

def fit(rows):
    return D.ErrorModel(rows), D.u_ratios(rows)


def run_single(tab, fitted, tol, avail):
    model, ratios = fitted
    dp = I.dp_avail if avail else D.dp_policy
    vs, acc, cost, _ = dp(tab, model, ratios, tol, LAM)
    return vs, acc


def decide(name, tabs, fits, tol, avail=False):
    """Returns dict(views, accepted, estimate, ref, cost_x, by)."""
    def out(tab, vs, acc, cost_vs, by):
        return dict(views=vs, accepted=acc, estimate=tab[vs]["f"], ref=tab[vs]["ref"],
                    cost_x=tabs["pool"][cost_vs]["cost"] / tabs["pool"][D.BL]["cost"], by=by)

    if "->" not in name:
        vs, acc = run_single(tabs[name], fits[name], tol, avail)
        return out(tabs[name], vs, acc, vs, name)
    first, second = [s.strip() for s in name.split("->")]
    v1, a1 = run_single(tabs[first], fits[first], tol, avail)
    if a1:
        return out(tabs[first], v1, True, v1, first)
    v2, a2 = run_single(tabs[second], fits[second], tol, avail)
    union = D.canon(set(v1.split("+")) | set(v2.split("+")))
    return out(tabs[second], v2, a2, union, second if a2 else "abstain")


def needs(name):
    return [s.strip() for s in name.split("->")]


# -------------------------------------------------------- evaluation ----

def training_cv(S, names):
    """V6_PLAN.md selection: per fold and training specimen t, fit on the other one."""
    cost = {}
    for f, rois in S["pool"]["test"].items():
        for roi, tab in rois.items():
            cost[roi] = {vs: d["cost"] for vs, d in tab.items()}
    res = {n: dict(loss=0.0, accepted={}, wrong={}, regions=0) for n in names}
    for fold in S["pool"]["cs"]:
        targets = sorted({r["target"] for r in S["pool"]["cs"][fold]})
        for t in targets:
            comps = {c for n in names for c in needs(n)}
            fits = {c: fit([r for r in S[c]["cs"][fold] if r["target"] != t]) for c in comps}
            tabs_by_roi = defaultdict(dict)
            for c in comps | {"pool"}:
                for r in S[c]["cs"][fold]:
                    if r["target"] == t:
                        tabs_by_roi[r["roi"]].setdefault(c, {})[r["vs"]] = dict(
                            f=r["f"], u=r["u"], ref=r["truth"], cost=cost[r["roi"]][r["vs"]])
            for roi, tabs in tabs_by_roi.items():
                for n in names:
                    res[n]["regions"] += 1
                    for tol in D.TOLS:
                        d = decide(n, tabs, fits, tol)
                        wrong = d["accepted"] and abs(d["estimate"] - d["ref"]) > tol
                        res[n]["loss"] += 1.0 * wrong + A_OVER_W * (not d["accepted"])
                        k = f"{tol:g}"
                        res[n]["accepted"][k] = res[n]["accepted"].get(k, 0) + int(d["accepted"])
                        res[n]["wrong"][k] = res[n]["wrong"].get(k, 0) + int(wrong)
    for n in names:
        res[n]["loss"] = round(res[n]["loss"], 2)
    return res


def heldout(S, names):
    rows = []
    for fold in sorted(S["pool"]["test"]):
        comps = {c for n in names for c in needs(n)} | {"pool"}
        fits = {c: fit(S[c]["cs"][fold]) for c in comps}
        for roi in sorted(S["pool"]["test"][fold]):
            tabs = {c: S[c]["test"][fold][roi] for c in comps}
            for n in names:
                for tol in D.TOLS:
                    d = decide(n, tabs, fits, tol)
                    rows.append(dict(rule=n, fold=fold, roi=roi, tol=tol, **d,
                                     error_pp=abs(d["estimate"] - d["ref"])))
    return rows


def summarize_heldout(rows, names):
    out = {}
    for n in names:
        o = {}
        for tol in D.TOLS:
            P = [r for r in rows if r["rule"] == n and r["tol"] == tol]
            acc = [r for r in P if r["accepted"]]
            by = defaultdict(list)
            for r in acc:
                by[r["fold"]].append(r["error_pp"])
            o[f"{tol:g}"] = dict(
                accepted=len(acc), wrong=int(sum(r["error_pp"] > tol for r in acc)),
                mae_accepted_macro=round(D.macro(by), 2) if acc else None,
                mean_cost_x=round(float(np.mean([r["cost_x"] for r in P])), 2),
                accepted_rois=sorted(f"{r['roi']} ({r['by']})" for r in acc))
        out[n] = o
    return out


def fixed(S, names):
    out = {}
    for n in names:
        if "->" in n:
            continue
        e = defaultdict(list)
        for fold, rois in S[n]["test"].items():
            for roi, tab in rois.items():
                for vs in ("bse_low", "bse_low+se_low", D.ALL4):
                    e[vs].append(abs(tab[vs]["f"] - tab[vs]["ref"]))
        out[n] = {vs: round(float(np.mean(v)), 2) for vs, v in e.items()}
    return out


WRONG = []  # wrong stops on other microscopes, every rule (diagnostics)


def instruments(S, groups, names):
    out = {}
    for n in names:
        P = []
        for fold in sorted(S["pool"]["test"]):
            comps = set(needs(n)) | {"pool"}
            fits = {c: fit(S[c]["cs"][fold]) for c in comps}
            for key, ptab in S["pool"]["extras"].get(fold, {}).items():
                var, g = key
                info = groups[g]
                if var != "crop" or (info["sem"], info["voltage"]) == I.STARTER_SET or D.BL not in ptab:
                    continue
                tabs = {c: S[c]["extras"][fold].get(key, {}) for c in comps}
                if any(D.BL not in t for t in tabs.values()):
                    continue
                for tol in D.TOLS:
                    d = decide(n, tabs, fits, tol, avail=True)
                    err = abs(d["estimate"] - d["ref"])
                    P.append(dict(sem=info["sem"], tol=tol, accepted=d["accepted"], error_pp=err,
                                  cost_x=d["cost_x"], guard_ok=GUARD[0] <= d["estimate"] <= GUARD[1]))
                    if d["accepted"] and err > tol:  # diagnostics only
                        vs = d["views"]
                        WRONG.append(dict(rule=n, tol=tol, sem=info["sem"], voltage=info["voltage"],
                                          group=g, decided_by=d["by"], views=vs,
                                          estimate=round(d["estimate"], 1), ref=round(d["ref"], 1),
                                          error_pp=round(err, 1),
                                          f_B=round(S["v4 B"]["extras"][fold][key][vs]["f"], 1),
                                          f_O=round(S["O"]["extras"][fold][key][vs]["f"], 1),
                                          f_P=round(ptab[vs]["f"], 1), u_P=round(ptab[vs]["u"], 1)))
        o = {}
        for tol in D.TOLS:
            T = [r for r in P if r["tol"] == tol]
            o[f"{tol:g}"] = I.summarize(T, tol)
            o[f"{tol:g}+guard"] = I.summarize([dict(r, accepted=r["accepted"] and r["guard_ok"])
                                               for r in T], tol)
        out[n] = o
    return out


def seeds_arg(s):
    a, b = s.split("-")
    return range(int(a), int(b) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds-b", type=seeds_arg, default=range(5))
    ap.add_argument("--seeds-e", type=seeds_arg, default=range(5))
    ap.add_argument("--extra-roots", type=Path, nargs="*", default=[],
                    help="further folders holding run folders (fresh seeds)")
    ap.add_argument("--only", default=None, help="evaluate one rule (replication), no selection")
    a = ap.parse_args()
    S, groups, used = build(a.seeds_b, a.seeds_e, a.extra_roots)
    names = [a.only] if a.only else list(CANDIDATES)
    res = dict(runs=used, lam=LAM)
    if not a.only:
        cv = training_cv(S, names)
        best = min(names, key=lambda n: (cv[n]["loss"], names.index(n)))
        if best != "pool" and cv[best]["loss"] >= cv["pool"]["loss"] - A_OVER_W:
            best = "pool"
        res.update(training_cv=cv, selected=best)
        names = names + list(REFERENCES)
    rows = heldout(S, names)
    res["heldout"] = summarize_heldout(rows, names)
    res["fixed_mae"] = fixed(S, names)
    res["instrument_test"] = instruments(S, groups, names)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "combine_v6.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(a.out / "heldout_rows_v6.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(a.out / "candidates_v6.md", "w") as f:
        f.write("| Rule | Training loss | Held-out 5 pp: acc / wrong | 7.5 pp | 10 pp | Cost at 10 pp | "
                "Other microscopes 10 pp | 5 pp |\n|---|---:|---|---|---|---:|---|---|\n")
        for n in names:
            h, it = res["heldout"][n], res["instrument_test"][n]
            cvl = res.get("training_cv", {}).get(n, {}).get("loss", "–")
            f.write(f"| {n} | {cvl} | {h['5']['accepted']} / {h['5']['wrong']} | "
                    f"{h['7.5']['accepted']} / {h['7.5']['wrong']} | {h['10']['accepted']} / {h['10']['wrong']} | "
                    f"{h['10']['mean_cost_x']}× | {it['10']['accepted']} / {it['10']['wrong_stops']} | "
                    f"{it['5']['accepted']} / {it['5']['wrong_stops']} |\n")
    with open(a.out / "instrument_wrong_stops_v6.csv", "w", newline="") as f:
        cols = ["rule", "tol", "sem", "voltage", "group", "decided_by", "views", "estimate", "ref",
                "error_pp", "f_B", "f_O", "f_P", "u_P"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(WRONG)
    print(open(a.out / "candidates_v6.md").read())
    if not a.only:
        print("selected:", res["selected"])
        print(json.dumps({n: {k: res["training_cv"][n][k] for k in ("loss", "accepted", "wrong")}
                          for n in res["training_cv"]}, indent=1))


if __name__ == "__main__":
    main()
