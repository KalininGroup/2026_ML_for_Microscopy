"""v5 candidates, training-only selection per outer fold, decision layer (V5_PLAN.md).

Post-hoc. Single arms, pooled ensembles and a per-view-set switch are scored on each
outer fold's cross-specimen training rows only; the lowest score is that fold's model.
Held-out labels only score. The decision layer is decision_v4.py unchanged.

  python combine_v5.py --runs RUNS_DIR --out results_v5
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import decision_v4 as D
import instruments_v4 as I

ARMS = {"B": "inst_v4B", "C": "inst_v4C", "D": "v5D", "E": "v5E", "F": "v5F"}
POOLS = {"pool(B,C)": "BC", "pool(D,F)": "DF", "pool(B,C,D,E,F)": "BCDEF"}
FIXED = ("bse_low", "bse_low+se_low", D.ALL4)
LAM, TIE = 0.01, 0.05
GUARD = (2.0, 98.0)  # amendment: accepted estimates outside 2-98 % carbide -> abstain
N_DRAWS = 2000


def score(rows):
    return float(np.mean([abs(r["f"] - r["truth"]) for r in rows]))


def build(runs, arms):
    """Per candidate: test[fold][roi][vs], cs[fold] rows, extras[fold][(variant, group)][vs]."""
    groups = {g["region"]: g for g in json.loads(I.INDEX.read_text())["regions"]}
    dwell = I.dwell_by_file()
    C = {}

    def from_dirs(dirs):
        test, train = D.load(dirs)
        ex = I.load_extras(dirs, dwell, groups) if all(
            (d / "extras_viewset_table.csv").exists() for d in dirs) else {}
        exf = defaultdict(dict)
        for key, tab in ex.items():
            exf[groups[key[1]]["specimen"]][key] = tab
        return dict(test=test, cs={f: train[f]["cross_specimen"] for f in test}, extras=exf,
                    n=len(dirs))

    def dirs(arm):
        found = sorted(d for root in runs for d in root.glob(f"{ARMS[arm]}_s[0-4]"))
        assert len(found) == 5, (arm, found)
        return found

    for a in arms:
        C[a] = from_dirs(dirs(a))
    for name, members in POOLS.items():
        if all(m in arms for m in members):
            C[name] = from_dirs([d for m in members for d in dirs(m)])
    C["switch"] = switch(C, arms)
    return C, groups


def switch(C, arms):
    """Per fold and view set, the single arm with the lowest training error for that view
    set. Score cross-validated over the fold's two training target specimens."""
    out = dict(test={}, cs={}, extras={}, n=5, choice={}, cv_score={})
    for fold in C[arms[0]]["test"]:
        rows = {a: C[a]["cs"][fold] for a in arms}
        targets = sorted({r["target"] for r in rows[arms[0]]})

        def pick(target_ok):
            ch = {}
            for vs in D.SUBSETS:
                ch[vs] = min(arms, key=lambda a: (score([r for r in rows[a] if r["vs"] == vs
                                                         and target_ok(r["target"])]), a))
            return ch

        errs = []
        for t in targets:  # choose on the other training specimen, score on t
            ch = pick(lambda g, t=t: g != t)
            errs += [abs(r["f"] - r["truth"]) for vs, a in ch.items()
                     for r in rows[a] if r["vs"] == vs and r["target"] == t]
        ch = pick(lambda g: True)
        out["choice"][fold], out["cv_score"][fold] = ch, float(np.mean(errs))
        out["test"][fold] = {roi: {vs: C[ch[vs]]["test"][fold][roi][vs] for vs in D.SUBSETS}
                             for roi in C[arms[0]]["test"][fold]}
        out["cs"][fold] = [r for vs, a in ch.items() for r in rows[a] if r["vs"] == vs]
        exs = {}
        for key in C[arms[0]]["extras"].get(fold, {}):
            exs[key] = {vs: C[a]["extras"][fold][key][vs] for vs, a in ch.items()
                        if vs in C[a]["extras"][fold].get(key, {})}
        out["extras"][fold] = exs
    return out


def evaluate(cand, folds):
    """Decision layer per fold on the candidate's tables; returns rows."""
    fixed, pol = [], []
    for fold in folds:
        test, cs = cand["test"][fold], cand["cs"][fold]
        model, ratios = D.ErrorModel(cs), D.u_ratios(cs)
        for roi, tab in sorted(test.items()):
            for vs, d in tab.items():
                fixed.append(dict(fold=fold, roi=roi, views=vs, error_pp=abs(d["f"] - d["ref"]),
                                  u_pp=d["u"], **{f"p_good@{t:g}": model.p_good(round(d["u"], 2), t)
                                                  for t in D.TOLS}))
            for tol in D.TOLS:
                vs, acc, cost, trace = D.dp_policy(tab, model, ratios, tol, LAM)
                pol.append(dict(fold=fold, roi=roi, tol=tol, views=vs, accepted=acc,
                                cost_x=cost / tab[D.BL]["cost"], p_good=trace[-1]["p_good"],
                                error_pp=abs(tab[vs]["f"] - tab[vs]["ref"]), estimate=tab[vs]["f"],
                                accepted_guard=acc and GUARD[0] <= tab[vs]["f"] <= GUARD[1]))
    return fixed, pol


def summarize(fixed, pol, tau):
    out = dict(tau_post_mean_pp=tau, fixed={}, stop={})
    for vs in FIXED:
        e = [r for r in fixed if r["views"] == vs]
        out["fixed"][vs] = dict(
            mae=round(float(np.mean([r["error_pp"] for r in e])), 2),
            **{f"accept@{t:g}": [int(sum(r[f"p_good@{t:g}"] >= 0.8 for r in e)),
                                 int(sum(r[f"p_good@{t:g}"] >= 0.8 and r["error_pp"] > t for r in e))]
               for t in D.TOLS})
    out["spearman_u_vs_error"] = round(float(spearmanr([r["u_pp"] for r in fixed],
                                                       [r["error_pp"] for r in fixed])[0]), 3)
    for tol in D.TOLS:
        P = [r for r in pol if r["tol"] == tol]
        acc = [r for r in P if r["accepted"]]
        by = defaultdict(list)
        for r in acc:
            by[r["fold"]].append(r["error_pp"])
        out["stop"][f"{tol:g}"] = dict(
            accepted=len(acc), wrong=int(sum(r["error_pp"] > tol for r in acc)),
            wrong_share=round(sum(r["error_pp"] > tol for r in acc) / len(acc), 3) if acc else None,
            mae_accepted_macro=round(D.macro(by), 2) if acc else None,
            mean_cost_x=round(float(np.mean([r["cost_x"] for r in P])), 2),
            accepted_rois=sorted(r["roi"] for r in acc),
            guard_accepted=sum(r["accepted_guard"] for r in P),
            guard_wrong=int(sum(r["accepted_guard"] and r["error_pp"] > tol for r in P)))
    return out


def random_targeting(cand, pol, folds, rng):
    """The rule's final view sets dealt to the 12 regions at random (same cost and mix)."""
    models = {f: D.ErrorModel(cand["cs"][f]) for f in folds}
    res = {}
    for tol in D.TOLS:
        P = [r for r in pol if r["tol"] == tol]
        regions = [(r["fold"], r["roi"]) for r in P]
        sets = [r["views"] for r in P]
        acc_n, wrong_n, mae = [], [], []
        for _ in range(N_DRAWS):
            perm = rng.permutation(len(sets))
            a = w = 0
            errs = []
            for (fold, roi), j in zip(regions, perm):
                d = cand["test"][fold][roi][sets[j]]
                if models[fold].p_good(round(d["u"], 2), tol) >= 0.8:
                    e = abs(d["f"] - d["ref"])
                    a, w = a + 1, w + (e > tol)
                    errs.append(e)
            acc_n.append(a)
            wrong_n.append(w)
            if errs:
                mae.append(np.mean(errs))
        res[f"{tol:g}"] = dict(accepted_mean=round(float(np.mean(acc_n)), 2),
                               wrong_mean=round(float(np.mean(wrong_n)), 2),
                               p_draws_with_wrong=round(float(np.mean(np.array(wrong_n) > 0)), 3),
                               mae_accepted_mean=round(float(np.mean(mae)), 2) if mae else None)
    return res


def instruments(cand, folds, groups):
    """V4_INSTRUMENT_PLAN.md metrics on the candidate (crop variant, other microscopes)."""
    out = {}
    for variant in ("crop", "full"):
        F, P = [], []
        for fold in folds:
            model, ratios = D.ErrorModel(cand["cs"][fold]), D.u_ratios(cand["cs"][fold])
            for (var, g), tab in cand["extras"].get(fold, {}).items():
                info = groups[g]
                if var != variant or (info["sem"], info["voltage"]) == I.STARTER_SET or D.BL not in tab:
                    continue
                for vs in FIXED:
                    if vs in tab:
                        F.append(dict(sem=info["sem"], views=vs, error_pp=abs(tab[vs]["f"] - tab[vs]["ref"]),
                                      u_pp=tab[vs]["u"]))
                for tol in D.TOLS:
                    vs, acc, cost, trace = I.dp_avail(tab, model, ratios, tol, LAM)
                    P.append(dict(sem=info["sem"], tol=tol, accepted=acc,
                                  error_pp=abs(tab[vs]["f"] - tab[vs]["ref"]),
                                  cost_x=cost / tab[D.BL]["cost"],
                                  guard_ok=GUARD[0] <= tab[vs]["f"] <= GUARD[1]))
        if not F:
            continue
        o = dict(groups=len(P) // len(D.TOLS),
                 fixed={vs: round(float(np.mean([r["error_pp"] for r in F if r["views"] == vs])), 2)
                        for vs in FIXED if any(r["views"] == vs for r in F)},
                 per_sem_bl_sl={s: round(float(np.mean([r["error_pp"] for r in F if r["sem"] == s
                                                       and r["views"] == "bse_low+se_low"])), 2)
                                for s in sorted({r["sem"] for r in F})})
        for tol in D.TOLS:
            o[f"stop@{tol:g}"] = I.summarize([r for r in P if r["tol"] == tol], tol)
            o[f"stop@{tol:g}+guard"] = I.summarize([dict(r, accepted=r["accepted"] and r["guard_ok"])
                                                     for r in P if r["tol"] == tol], tol)
            o[f"per_sem_stop@{tol:g}+guard"] = {
                s: I.summarize([dict(r, accepted=r["accepted"] and r["guard_ok"]) for r in P
                                if r["tol"] == tol and r["sem"] == s], tol)
                for s in sorted({r["sem"] for r in P})}
        out[variant] = o
    return out


def metadata(cand, folds):
    """Exploratory: SE-low benefit |e(BL)| - |e(BL+SL)| by etchant and scale."""
    out = {}
    for where in ("training rows", "held-out"):
        b = defaultdict(list)
        for fold in folds:
            if where == "held-out":
                items = [(roi, {vs: (d["f"], d["ref"]) for vs, d in t.items()})
                         for roi, t in cand["test"][fold].items()]
            else:
                by = defaultdict(dict)
                for r in cand["cs"][fold]:
                    by[r["roi"]][r["vs"]] = (r["f"], r["truth"])
                items = list(by.items())
            for roi, t in items:
                if D.BL in t and "bse_low+se_low" in t:
                    gain = abs(t[D.BL][0] - t[D.BL][1]) - abs(t["bse_low+se_low"][0] - t["bse_low+se_low"][1])
                    kind, etch = roi.split("_")[-2:]
                    b[etch].append(gain)
                    b[kind].append(gain)
        out[where] = {k: dict(n=len(v), mean_gain_pp=round(float(np.mean(v)), 2)) for k, v in b.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True,
                    help="folders holding the run folders (B and C reruns: results_v4/instrument_runs)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default="BCDEF", help="arms whose 5 seeds finished")
    a = ap.parse_args()
    arms = list(a.arms)
    C, groups = build(a.runs, arms)
    folds = sorted(C[arms[0]]["test"])
    nmod = {k: (25 if k == "pool(B,C,D,E,F)" else 10 if k.startswith("pool") else 5) for k in C}
    scores = {k: {f: (c["cv_score"][f] if k == "switch" else score(c["cs"][f])) for f in folds}
              for k, c in C.items()}
    chosen = {}
    for f in folds:
        best = min(scores[k][f] for k in C)
        chosen[f] = min((k for k in C if scores[k][f] <= best + TIE), key=lambda k: (nmod[k], scores[k][f]))
    sel = dict(test={f: C[chosen[f]]["test"][f] for f in folds},
               cs={f: C[chosen[f]]["cs"][f] for f in folds},
               extras={f: C[chosen[f]]["extras"].get(f, {}) for f in folds})
    C["selected"] = sel
    res = dict(arms=arms, chosen_per_fold=chosen, lam=LAM,
               training_scores={k: {f: round(v, 3) for f, v in s.items()} for k, s in scores.items()},
               switch_choice=C["switch"]["choice"], candidates={})
    rows_out = {}
    for k, c in C.items():
        fixed, pol = evaluate(c, folds)
        tau = {f: round(D.ErrorModel(c["cs"][f]).tau_mean, 2) for f in folds}
        res["candidates"][k] = summarize(fixed, pol, tau)
        rows_out[k] = (fixed, pol)
    iou = {}
    for arm in arms:
        v = defaultdict(list)
        for d in sorted(d for root in a.runs for d in root.glob(f"{ARMS[arm]}_s[0-4]")):
            for r in csv.DictReader(open(d / "heldout_viewset_table.csv")):
                if r["views"] in FIXED:
                    v[(r["views"], "all")].append(float(r["iou"]))
                    if r["specimen"] == "AsCast":
                        v[(r["views"], "AsCast")].append(float(r["iou"]))
        iou[arm] = {f"{vs} / {grp}": round(float(np.mean(x)), 3) for (vs, grp), x in v.items()}
    res["iou_mean_over_seeds"] = iou
    res["ascast_fixed_mae"] = {k: {vs: round(float(np.mean([r["error_pp"] for r in rows_out[k][0]
                                                             if r["fold"] == "AsCast" and r["views"] == vs])), 2)
                                   for vs in FIXED} for k in C}
    rng = np.random.default_rng(0)
    res["random_targeting"] = {k: random_targeting(C[k], rows_out[k][1], folds, rng)
                               for k in ("selected", "C")}
    res["instrument_test"] = {k: instruments(C[k], folds, groups) for k in C}
    res["metadata_exploratory"] = metadata(sel, folds)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "combine_v5.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k in ("selected",):
        for name, rows in zip(("fixed", "policy"), rows_out[k]):
            with open(a.out / f"{name}_rows_{k}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    with open(a.out / "candidates_v5.md", "w") as f:
        f.write("| Candidate | Training score per fold (pp) | BSE low | BSE low + SE low | All four | "
                "Stop 10 pp: accepted / wrong | 7.5 pp | 5 pp | Spearman u-error |\n"
                "|---|---|---:|---:|---:|---|---|---|---:|\n")
        for k, s in res["candidates"].items():
            sc = "–" if k == "selected" else ", ".join(f"{scores[k][f]:.2f}" for f in folds)
            st = s["stop"]
            f.write(f"| {k} | {sc} | {s['fixed']['bse_low']['mae']} | {s['fixed']['bse_low+se_low']['mae']} | "
                    f"{s['fixed'][D.ALL4]['mae']} | {st['10']['accepted']} / {st['10']['wrong']} | "
                    f"{st['7.5']['accepted']} / {st['7.5']['wrong']} | {st['5']['accepted']} / {st['5']['wrong']} | "
                    f"{s['spearman_u_vs_error']} |\n")
    print(open(a.out / "candidates_v5.md").read())
    print("chosen per fold:", chosen)
    print(json.dumps({k: res["candidates"][k]["stop"] for k in ("selected",)}, indent=1, default=float))
    print(json.dumps(res["random_targeting"], indent=1, default=float))


if __name__ == "__main__":
    main()
