"""v8 screen: other ways to turn the pool's 25 fractions into an estimate and an error
model, scored on training rows only (no held-out or other-microscope number is computed).

Post-hoc and exploratory. Same cross-validated training-row loss as V6_PLAN.md and
V7_PLAN.md (1 per wrong stop + 0.2 per abstention over 5, 7.5 and 10 pp; error model fitted
on the other training specimen of each fold). Estimators:
  mean   - the v5 pool (mean and SD of the 25 fractions)
  median - median, and 1.4826 x median absolute deviation as the spread
  wmean  - weighted mean of the five arm means, weights 1 / MSE of each arm on the other
           training specimen's rows (nested: never on the rows being scored); SD of the 25
Error model: as v4 (one bias per specimen), or one bias per specimen and view set.

  python screen_v8.py --out results_v8
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import combine_v6 as C6
import decision_v4 as D

ARMS = "BCDEF"
LAM = 0.01


def target(roi):
    return roi.rsplit("_", 2)[0]


def raw_cs(dirs):
    """fold -> (roi, views) -> fractions (pp); truth[(fold, roi, views)]."""
    out, truth = defaultdict(lambda: defaultdict(list)), {}
    for d in dirs:
        for r in csv.DictReader(open(Path(d) / "crossfit_training.csv")):
            if r["kind"] == "cross_specimen":
                k = (r["roi"], r["views"])
                out[r["outer_fold"]][k].append(100 * float(r["fraction"]))
                truth[(r["outer_fold"], *k)] = 100 * float(r["truth"])
    return out, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dirs = {arm: C6.run_dirs(arm, range(5)) for arm in ARMS}
    arm_cs = {arm: raw_cs(dirs[arm])[0] for arm in ARMS}
    truth = raw_cs(dirs["B"])[1]
    pool = {f: {k: sum((arm_cs[arm][f][k] for arm in ARMS), []) for k in arm_cs["B"][f]}
            for f in arm_cs["B"]}
    costs = {(r["roi"], r["views"]): float(r["cost"])
             for r in csv.DictReader(open(dirs["B"][0] / "heldout_viewset_table.csv"))}

    def weights(fold, fit_target):
        mse = [np.mean([(np.mean(x) - truth[(fold, roi, vs)]) ** 2
                        for (roi, vs), x in arm_cs[arm][fold].items() if target(roi) == fit_target])
               for arm in ARMS]
        w = 1 / np.array(mse)
        return w / w.sum()

    def rows(fold, tgt, est, w):
        out = []
        for (roi, vs), xs in pool[fold].items():
            if target(roi) != tgt:
                continue
            x = np.array(xs)
            if est == "mean":
                f, u = x.mean(), x.std()
            elif est == "median":
                f = np.median(x)
                u = 1.4826 * np.median(np.abs(x - f))
            else:
                f = float((w * [np.mean(arm_cs[arm][fold][(roi, vs)]) for arm in ARMS]).sum())
                u = x.std()
            out.append(dict(roi=roi, target=tgt, vs=vs, f=f, u=max(u, D.U_MIN),
                            truth=truth[(fold, roi, vs)]))
        return out

    res = {}
    for est in ("mean", "median", "wmean"):
        for vsbias in (False, True):
            loss, acc, wrong = 0.0, defaultdict(int), defaultdict(int)
            for fold in pool:
                tg = sorted({target(roi) for roi, _ in pool[fold]})
                for t in tg:
                    other = [x for x in tg if x != t][0]
                    w = weights(fold, other) if est == "wmean" else None
                    fit = rows(fold, other, est, w)
                    mrows = [dict(r, target=f"{r['target']}|{r['vs']}") for r in fit] if vsbias else fit
                    model, ratios = D.ErrorModel(mrows), D.u_ratios(fit)
                    tabs = defaultdict(dict)
                    for r in rows(fold, t, est, w):
                        tabs[r["roi"]][r["vs"]] = dict(f=r["f"], u=r["u"], ref=r["truth"],
                                                       cost=costs[(r["roi"], r["vs"])])
                    for tab in tabs.values():
                        for tol in D.TOLS:
                            vs, ok, _, _ = D.dp_policy(tab, model, ratios, tol, LAM)
                            bad = ok and abs(tab[vs]["f"] - tab[vs]["ref"]) > tol
                            loss += bad + D.A_OVER_W * (not ok)
                            acc[f"{tol:g}"] += int(ok)
                            wrong[f"{tol:g}"] += int(bad)
            name = est + (" + bias per view set" if vsbias else "")
            res[name] = dict(loss=round(float(loss), 2), accepted=dict(acc), wrong=dict(wrong))
            print(name, res[name], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "screen_v8.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
