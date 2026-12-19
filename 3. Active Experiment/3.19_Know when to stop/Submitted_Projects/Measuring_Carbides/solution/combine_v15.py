"""v15: RL stop rules with ten times more training episodes (V15_PLAN.md). CPU, v15 runs.

Post-hoc. The cross-specimen calibration models also measured the other training specimen's
extra acquisitions (crossfit_extras.csv, evaluate_v3.py --cs-extras); these join the 8
starter episodes per fold for the RL parts and for the selection loss. The model-based
critic keeps its starter-only fit. Held-out labels only score.

  python combine_v15.py --out results_v15
  python combine_v15.py --out results_v15/replication --seeds 5-9 --replication
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

import combine_v13 as C13
import combine_v14 as C14
import combine_v6 as C6
import combine_v8 as C8
import decision_v4 as D
import instruments_v4 as I

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results_v15/runs"
SETS = ("pool", "pool+BN16")
RULES = ("DP", "HYB", "HYBx", "RLx")
NAMES = [m if r == "DP" else f"{m} | {r}" for m in SETS for r in RULES]
C8.FILES = tuple(C8.FILES) + ("crossfit_extras.csv",)


def run_dirs(seeds, drop=()):
    d = {a: [RUNS / f"v15cx_{a}_s{s}" for s in seeds] for a in "BE"}
    d.update({a: [RUNS / f"v15cx_{a}_s{s}" for s in range(5)] for a in "CDF"})
    return {a: [r for r in rs if r.name.split("_", 1)[1] not in drop] for a, rs in d.items()}


def load_cx(dirs):
    """Cross-specimen extras episodes per fold: ensemble mean and SD over the runs (pp)."""
    T = defaultdict(list)
    for d in dirs:
        for r in csv.DictReader(open(Path(d) / "crossfit_extras.csv")):
            if r["variant"] == "crop":
                T[(r["outer_fold"], r["group"], r["specimen"], r["views"])].append(
                    (100 * float(r["fraction"]), 100 * float(r["ref"])))
    out = defaultdict(list)
    for (fold, g, spec, vs), x in T.items():
        assert len(x) == len(dirs), (fold, g, vs, len(x))
        f = np.array([a for a, _ in x])
        out[fold].append(dict(roi=g, target=spec, vs=vs, f=float(f.mean()),
                              u=max(float(f.std()), D.U_MIN), truth=x[0][1], _x=True))
    return out


class HybX(C13.RLPolicy):
    """Model-based critic fitted on the starter episodes; continuation on all episodes."""

    def __init__(self, starter, rows):
        self.em = D.ErrorModel(starter)
        super().__init__(rows, 2)

    def p_within(self, d, vs, tol):
        return self.em.p_good(round(d[vs]["u"], 2), tol)


def fit(rows):
    tag = rows[0].get("_rule") if rows else None
    starter = [r for r in rows if not r.get("_x")]
    if tag == "HYB":
        return C14.HybPolicy(starter)
    if tag == "HYBx":
        return HybX(starter, rows)
    if tag == "RLx":
        return C13.RLPolicy(rows, 2)
    return C13._fit(starter)  # DP: v5's rule, starter episodes only


C6.fit = fit


def training_cv_x(S, names):
    """combine_v6.training_cv over all cross-specimen episodes (starter + extras)."""
    res = {n: dict(loss=0.0, loss_starter=0.0, loss_extras=0.0, accepted={}, wrong={},
                   episodes=0) for n in names}
    for fold in S["pool"]["cs"]:
        targets = sorted({r["target"] for r in S["pool"]["cs"][fold]})
        for t in targets:
            comps = {c for n in names for c in C6.needs(n)} | {"pool"}
            fits = {c: fit([r for r in S[c]["cs"][fold] if r["target"] != t]) for c in comps}
            eps = defaultdict(dict)
            for c in comps:
                for r in S[c]["cs"][fold]:
                    if r["target"] == t:
                        eps[(r["roi"], bool(r.get("_x")))].setdefault(c, {})[r["vs"]] = dict(
                            f=r["f"], u=r["u"], ref=r["truth"], cost=C13.COST[r["roi"]][r["vs"]])
            for (roi, is_x), tabs in eps.items():
                avail = len(tabs["pool"]) < len(D.SUBSETS)
                for n in names:
                    res[n]["episodes"] += 1
                    for tol in D.TOLS:
                        d = C6.decide(n, tabs, fits, tol, avail)
                        wrong = d["accepted"] and abs(d["estimate"] - d["ref"]) > tol
                        loss = 1.0 * wrong + C6.A_OVER_W * (not d["accepted"])
                        res[n]["loss"] += loss
                        res[n]["loss_extras" if is_x else "loss_starter"] += loss
                        k = f"{tol:g}"
                        res[n]["accepted"][k] = res[n]["accepted"].get(k, 0) + int(d["accepted"])
                        res[n]["wrong"][k] = res[n]["wrong"].get(k, 0) + int(wrong)
    for n in names:
        for k in ("loss", "loss_starter", "loss_extras"):
            res[n][k] = round(res[n][k], 2)
    return res


def plumbing_b():
    """Arm B is bit-reproducible: plain held-out fractions of v15 B vs the v4 B runs."""
    diff = 0.0
    for s in range(5):
        a = {(r["roi"], r["views"]): float(r["fraction"]) for r in
             csv.DictReader(open(HERE / f"results_v4/instrument_runs/inst_v4B_s{s}/heldout_viewset_table.csv"))}
        b = {(r["roi"], r["views"]): float(r["fraction"]) for r in
             csv.DictReader(open(RUNS / f"v15cx_B_s{s}/heldout_viewset_table.csv"))}
        assert a.keys() == b.keys()
        diff = max(diff, max(abs(a[k] - b[k]) for k in a))
    return diff


def build(seeds, tmp, drop=()):
    groups = {g["region"]: g for g in json.loads(I.INDEX.read_text())["regions"]}
    dwell = I.dwell_by_file()
    d = run_dirs(seeds, drop)
    allr = [r for rs in d.values() for r in rs]
    for r in allr:
        assert (r / "summary.json").exists() and (r / "crossfit_extras.csv").exists(), r
    bn = [C8.reading_dir(r, "fraction_bn16", tmp) for r in d["B"]]
    other = d["C"] + d["D"] + d["E"] + d["F"]
    load = lambda ds: C6.load_set(ds, dwell, groups)
    S = {"v4 B": load(d["B"]), "O": load(other), "pool": load(d["B"] + other),
         "pool+BN16": load(bn + other)}
    cx = {"pool": load_cx(d["B"] + other), "pool+BN16": load_cx(bn + other)}
    for m in SETS:
        S[m]["cs"] = {f: S[m]["cs"][f] + cx[m].get(f, []) for f in S[m]["cs"]}
    for rois in S["pool"]["test"].values():
        for roi, tab in rois.items():
            C13.COST[roi] = {vs: t["cost"] for vs, t in tab.items()}
    for tabs in S["pool"]["extras"].values():
        for (var, g), tab in tabs.items():
            if var == "crop":
                C13.COST[g] = {vs: t["cost"] for vs, t in tab.items()}
    for m in SETS:
        for r in RULES[1:]:
            S[f"{m} | {r}"] = dict(S[m], cs={f: [dict(x, _rule=r) for x in rows]
                                             for f, rows in S[m]["cs"].items()})
    n_x = {f: sum(1 for r in S["pool"]["cs"][f] if r.get("_x")) // len(D.SUBSETS) for f in S["pool"]["cs"]}
    used = {k: [r.name for r in v] for k, v in d.items()}
    return S, groups, dict(runs=used, extras_episodes_per_fold=n_x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=C6.seeds_arg, default=range(5))
    ap.add_argument("--replication", action="store_true", help="no selection (V15_PLAN.md)")
    ap.add_argument("--drop", default="", help="runs to leave out, e.g. C_s1,D_s0 (deviation: "
                    "4 runs hit the time limit; preliminary analysis only)")
    a = ap.parse_args()
    names = list(NAMES)
    with tempfile.TemporaryDirectory() as tmp:
        S, groups, info = build(a.seeds, tmp, set(filter(None, a.drop.split(","))))
        res = dict(info, lam=C6.LAM)
        if not a.replication:
            res["plumbing_B_max_abs_diff"] = plumbing_b()
            cv = training_cv_x(S, names)
            best = min(names, key=lambda n: (cv[n]["loss"], names.index(n)))
            if best != "pool" and cv[best]["loss"] >= cv["pool"]["loss"] - C6.A_OVER_W:
                best = "pool"
            res.update(training_cv=cv, selected=best)
        rows = C6.heldout(S, names)
        res["heldout"] = C6.summarize_heldout(rows, names)
        res["fixed_mae"] = C6.fixed(S, list(SETS))
        res["instrument_test"] = C6.instruments(S, groups, names)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "combine_v15.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(a.out / "heldout_rows_v15.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Rule | Training loss (starter / extras) | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | "
             "Cost at 10 pp | Other microscopes, 10 / 7.5 / 5 pp |", "|---|---:|---|---:|---|"]
    for n in names:
        h, it = res["heldout"][n], res["instrument_test"][n]
        cv = res.get("training_cv", {}).get(n)
        cvl = f"{cv['loss']} ({cv['loss_starter']} / {cv['loss_extras']})" if cv else "–"
        lines.append(f"| {n.replace(' | ', ' + ')} | {cvl} | "
                     + ", ".join(f"{h[t]['accepted']} / {h[t]['wrong']}" for t in ("5", "7.5", "10"))
                     + f" | {h['10']['mean_cost_x']}× | "
                     + ", ".join(f"{it[t]['accepted']} / {it[t]['wrong_stops']}" for t in ("10", "7.5", "5")) + " |")
    (a.out / "candidates_v15.md").write_text("\n".join(lines) + "\n")
    with open(a.out / "instrument_wrong_stops_v15.csv", "w", newline="") as f:
        cols = ["rule", "tol", "sem", "voltage", "group", "decided_by", "views", "estimate", "ref",
                "error_pp", "f_B", "f_O", "f_P", "u_P"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(C6.WRONG)
    print("\n".join(lines))
    print("extras episodes per fold:", info["extras_episodes_per_fold"])
    if not a.replication:
        print("plumbing B max |diff|:", res["plumbing_B_max_abs_diff"], "| selected:", res["selected"])


if __name__ == "__main__":
    main()
