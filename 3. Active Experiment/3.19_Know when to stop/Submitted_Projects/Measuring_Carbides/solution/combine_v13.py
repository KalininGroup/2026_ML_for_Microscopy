"""v13: a model-free reinforcement-learning stop rule (V13_PLAN.md). CPU only, v5 runs.

Post-hoc. Fitted Q-iteration (batch RL) over view sets on the fold's cross-specimen rows,
against the v5 pool's model-based dynamic program. Held-out labels only score.

  python combine_v13.py --out results_v13
  python combine_v13.py --out results_v13/replication --seeds 5-9 --replication
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

import combine_v6 as C6
import combine_v11 as C11
import decision_v4 as D
import instruments_v4 as I

CANDIDATES = ("pool", "pool-RL1", "pool-RL2")
FEATS = {"pool-RL1": 1, "pool-RL2": 2}
COST = {}  # COST[roi][vs]: acquisition cost of every region and view set (from the test tables)


def nviews(vs):
    return len(vs.split("+"))


def x(d, vs, tol, k):
    """State features: log(tol / u) and, for RL2, the drift |f(S) - f(BSE low)| / tol."""
    f = [np.log(tol / d[vs]["u"])]
    if k == 2:
        f.append(abs(d[vs]["f"] - d[D.BL]["f"]) / tol)
    return f


class RLPolicy:
    """Fitted Q-iteration over view sets (losses, minimised). Model-free: no error model."""

    def __init__(self, rows, k):
        self.k = k
        by = defaultdict(dict)
        for r in rows:
            by[r["roi"]][r["vs"]] = dict(f=r["f"], u=r["u"], truth=r["truth"])
        eps = {roi: d for roi, d in by.items() if len(d) == len(D.SUBSETS)}
        X, y = [], []
        for d in eps.values():
            for vs in D.SUBSETS:
                for tol in D.TOLS:
                    X.append(x(d, vs, tol, k))
                    y.append(int(abs(d[vs]["f"] - d[vs]["truth"]) <= tol))
        if len(set(y)) < 2:
            self.const = (sum(y) + 1) / (len(y) + 2)
        else:
            self.const = None
            self.critic = LogisticRegression(C=1.0).fit(np.array(X), np.array(y))
        self.cont = {}
        V = {}
        for vs in sorted(D.SUBSETS, key=nviews, reverse=True):
            for v in D.EXTRA:  # continuation models out of vs (next sets already valued)
                if v in vs.split("+"):
                    continue
                nxt = D.canon((*vs.split("+"), v))
                Xc = [x(d, vs, tol, k) for roi, d in eps.items() for tol in D.TOLS]
                yc = [V[(roi, nxt, tol)] for roi in eps for tol in D.TOLS]
                self.cont[(vs, nxt)] = Ridge(alpha=1.0).fit(np.array(Xc), np.array(yc))
            for roi, d in eps.items():
                for tol in D.TOLS:
                    V[(roi, vs, tol)] = self.step(d, vs, tol, COST[roi], avail=False)[0]

    def p_within(self, d, vs, tol):
        if self.const is not None:
            return self.const
        return float(self.critic.predict_proba(np.array([x(d, vs, tol, self.k)]))[0, 1])

    def step(self, d, vs, tol, cost, avail):
        """(value, next view set or None, P(within)) at state vs."""
        p = self.p_within(d, vs, tol)
        best = (min(1 - p, D.A_OVER_W), None)
        for v in D.EXTRA:
            if v in vs.split("+"):
                continue
            nxt = D.canon((*vs.split("+"), v))
            if (vs, nxt) not in self.cont or (avail and nxt not in d):
                continue
            c = (cost[nxt] - cost[vs]) / cost[D.BL]
            val = C6.LAM * c + float(self.cont[(vs, nxt)].predict(np.array([x(d, vs, tol, self.k)]))[0])
            if val < best[0] - 1e-12:
                best = (val, nxt)
        return best[0], best[1], p

    def run(self, tab, tol, avail):
        cost = {vs: t["cost"] for vs, t in tab.items()}
        S = D.BL
        while True:
            _, nxt, p = self.step(tab, S, tol, cost, avail)
            if nxt is None:
                return S, 1 - p <= D.A_OVER_W
            S = nxt


_fit, _run = C6.fit, C6.run_single


def fit(rows):
    k = rows[0].get("_rl") if rows else None
    return RLPolicy(rows, k) if k else _fit(rows)


def run_single(tab, fitted, tol, avail):
    if isinstance(fitted, RLPolicy):
        return fitted.run(tab, tol, avail)
    return _run(tab, fitted, tol, avail)


C6.fit, C6.run_single = fit, run_single


def build(seeds):
    groups = {g["region"]: g for g in json.loads(I.INDEX.read_text())["regions"]}
    dwell = I.dwell_by_file()
    d = C11.dirs_for(seeds)
    other = d["C"] + d["D"] + d["E"] + d["F"]
    for r in d["B"] + other:
        assert (r / "summary.json").exists(), r
    load = lambda ds: C6.load_set(ds, dwell, groups)
    S = {"v4 B": load(d["B"]), "O": load(other), "pool": load(d["B"] + other)}
    for rois in S["pool"]["test"].values():
        for roi, tab in rois.items():
            COST[roi] = {vs: t["cost"] for vs, t in tab.items()}
    for n, k in FEATS.items():
        S[n] = dict(S["pool"], cs={f: [dict(r, _rl=k) for r in rows] for f, rows in S["pool"]["cs"].items()})
    used = {k: [r.name for r in v] for k, v in dict(B=d["B"], C=d["C"], D=d["D"], E=d["E"], F=d["F"]).items()}
    return S, groups, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=C6.seeds_arg, default=range(5))
    ap.add_argument("--replication", action="store_true", help="no selection (V13_PLAN.md)")
    a = ap.parse_args()
    names = list(CANDIDATES)
    S, groups, used = build(a.seeds)
    res = dict(runs=used, lam=C6.LAM)
    if not a.replication:
        cv = C6.training_cv(S, names)
        best = min(names, key=lambda n: (cv[n]["loss"], names.index(n)))
        if best != "pool" and cv[best]["loss"] >= cv["pool"]["loss"] - C6.A_OVER_W:
            best = "pool"
        res.update(training_cv=cv, selected=best)
    rows = C6.heldout(S, names)
    res["heldout"] = C6.summarize_heldout(rows, names)
    res["fixed_mae"] = C6.fixed(S, ["pool"])
    res["instrument_test"] = C6.instruments(S, groups, names)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "combine_v13.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(a.out / "heldout_rows_v13.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Rule | Training loss | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | "
             "Other microscopes, 10 / 7.5 / 5 pp |", "|---|---:|---|---:|---|"]
    for n in names:
        h, it = res["heldout"][n], res["instrument_test"][n]
        cvl = res.get("training_cv", {}).get(n, {}).get("loss", "–")
        lines.append(f"| {n} | {cvl} | " + ", ".join(f"{h[t]['accepted']} / {h[t]['wrong']}" for t in ("5", "7.5", "10"))
                     + f" | {h['10']['mean_cost_x']}× | "
                     + ", ".join(f"{it[t]['accepted']} / {it[t]['wrong_stops']}" for t in ("10", "7.5", "5")) + " |")
    (a.out / "candidates_v13.md").write_text("\n".join(lines) + "\n")
    with open(a.out / "instrument_wrong_stops_v13.csv", "w", newline="") as f:
        cols = ["rule", "tol", "sem", "voltage", "group", "decided_by", "views", "estimate", "ref",
                "error_pp", "f_B", "f_O", "f_P", "u_P"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(C6.WRONG)
    print("\n".join(lines))
    if not a.replication:
        print("selected:", res["selected"])
        print(json.dumps({n: {k: res["training_cv"][n][k] for k in ("loss", "accepted", "wrong")}
                          for n in res["training_cv"]}, indent=1))


if __name__ == "__main__":
    main()
