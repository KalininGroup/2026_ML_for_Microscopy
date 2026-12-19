"""v7: arm B with 25 seeds, alone and combined with the v5 pool (V7_PLAN.md). CPU only.

Post-hoc. Same selection, decision layer and tests as combine_v6.py (whose functions this
reuses); only the model sets differ. Held-out labels only score.

  python combine_v7.py --out results_v7
  python combine_v7.py --out results_v7/replication --seeds-b 25-49 --seeds-e 5-9 --replication
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import combine_v6 as C6
import decision_v4 as D
import instruments_v4 as I

HERE = Path(__file__).resolve().parent
EXTRA_ROOTS = (HERE / "results_v6/fresh_runs", HERE / "results_v7/fresh_runs")
CANDIDATES = ("pool", "B-25", "pool-45", "pool -> B25-check")
REFERENCES = ("v4 B", "pool -> B-check")


def checked(b, o, p):
    """The v6 B-check: f from b, u = hypot(u_b, f_b - f_O)."""
    m = "B-check"
    return dict(
        test={f: {roi: C6.combine_table(b["test"][f][roi], o["test"][f][roi], p["test"][f][roi], m)
                  for roi in b["test"][f]} for f in b["test"]},
        cs={f: C6.combine_rows(b["cs"][f], o["cs"][f], p["cs"][f], m) for f in b["cs"]},
        extras={f: {k: C6.combine_table(t, o["extras"][f].get(k, {}), p["extras"][f].get(k, {}), m)
                    for k, t in b["extras"][f].items()} for f in b["extras"]})


def build(seeds_b, seeds_e):
    groups = {g["region"]: g for g in json.loads(I.INDEX.read_text())["regions"]}
    dwell = I.dwell_by_file()
    seeds = {a: range(5) for a in "CDF"}
    seeds["E"] = seeds_e
    b25 = C6.run_dirs("B", seeds_b, EXTRA_ROOTS)
    assert len(b25) == 25, len(b25)
    others = [d for a in "CDEF" for d in C6.run_dirs(a, seeds[a], EXTRA_ROOTS)]
    load = lambda dirs: C6.load_set(dirs, dwell, groups)
    S = {"v4 B": load(b25[:5]), "B-25": load(b25), "O": load(others),
         "pool": load(b25[:5] + others), "pool-45": load(b25 + others)}
    S["B-check"] = checked(S["v4 B"], S["O"], S["pool"])
    S["B25-check"] = checked(S["B-25"], S["O"], S["pool"])
    return S, groups, dict(B=[d.name for d in b25], other=[d.name for d in others])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds-b", type=C6.seeds_arg, default=range(25))
    ap.add_argument("--seeds-e", type=C6.seeds_arg, default=range(5))
    ap.add_argument("--replication", action="store_true", help="no selection (V7_PLAN.md, 4)")
    a = ap.parse_args()
    S, groups, used = build(a.seeds_b, a.seeds_e)
    names = list(CANDIDATES)
    res = dict(runs=used, lam=C6.LAM)
    if not a.replication:
        cv = C6.training_cv(S, names)
        best = min(names, key=lambda n: (cv[n]["loss"], names.index(n)))
        if best != "pool" and cv[best]["loss"] >= cv["pool"]["loss"] - C6.A_OVER_W:
            best = "pool"
        res.update(training_cv=cv, selected=best)
    names += list(REFERENCES)
    rows = C6.heldout(S, names)
    res["heldout"] = C6.summarize_heldout(rows, names)
    res["fixed_mae"] = C6.fixed(S, names)
    res["instrument_test"] = C6.instruments(S, groups, names)
    for w in C6.WRONG:  # add the 25-seed B mean to the diagnostics
        fold = groups[w["group"]]["specimen"]
        w["f_B25"] = round(S["B-25"]["extras"][fold][("crop", w["group"])][w["views"]]["f"], 1)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "combine_v7.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(a.out / "heldout_rows_v7.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(a.out / "candidates_v7.md", "w") as f:
        f.write("| Rule | Training loss | Held-out 5 pp: acc / wrong | 7.5 pp | 10 pp | Cost at 10 pp | "
                "Other microscopes 10 pp | 7.5 pp | 5 pp |\n|---|---:|---|---|---|---:|---|---|---|\n")
        for n in names:
            h, it = res["heldout"][n], res["instrument_test"][n]
            cvl = res.get("training_cv", {}).get(n, {}).get("loss", "–")
            f.write(f"| {n} | {cvl} | {h['5']['accepted']} / {h['5']['wrong']} | "
                    f"{h['7.5']['accepted']} / {h['7.5']['wrong']} | {h['10']['accepted']} / {h['10']['wrong']} | "
                    f"{h['10']['mean_cost_x']}× | {it['10']['accepted']} / {it['10']['wrong_stops']} | "
                    f"{it['7.5']['accepted']} / {it['7.5']['wrong_stops']} | "
                    f"{it['5']['accepted']} / {it['5']['wrong_stops']} |\n")
    with open(a.out / "instrument_wrong_stops_v7.csv", "w", newline="") as f:
        cols = ["rule", "tol", "sem", "voltage", "group", "decided_by", "views", "estimate", "ref",
                "error_pp", "f_B", "f_B25", "f_O", "f_P", "u_P"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(C6.WRONG)
    print(open(a.out / "candidates_v7.md").read())
    if not a.replication:
        print("selected:", res["selected"])
        print(json.dumps({n: {k: res["training_cv"][n][k] for k in ("loss", "accepted", "wrong")}
                          for n in res["training_cv"]}, indent=1))


if __name__ == "__main__":
    main()
