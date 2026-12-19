"""v9: the pool with its bias between specimens corrected for the number of training
specimens (V9_PLAN.md). CPU only, existing runs.

Post-hoc. The calibration pools are trained on one specimen, the deployed pool on two; under
exchangeable specimen offsets the deployed bias variance is (1 + 1/2) / (1 + 1/1) = 3/4 of
the calibrated one. pool-k is the v5 pool with the bias SD in P(good) scaled by sqrt(3/4).
No training-row selection (the correction is 1 on training rows). Held-out labels only score.

  python combine_v9.py --out results_v9
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import combine_v6 as C6
import combine_v8 as C8
import decision_v4 as D
import instruments_v4 as I

HERE = Path(__file__).resolve().parent
K_SCALE = float(np.sqrt((1 + 1 / 2) / (1 + 1 / 1)))  # deployed on 2 specimens, calibrated on 1
NAMES = ("pool", "pool-k")
TESTS = ("main", "replication A", "replication B")


def fit(rows):
    """C6.fit with the v9 scale carried by the rows (pool-k rows only)."""
    scale = rows[0].get("bias_scale", 1.0) if rows else 1.0
    return D.ErrorModel(rows, bias_scale=scale), D.u_ratios(rows)


C6.fit = fit  # every C6 rule function looks `fit` up at call time


def add_k(S):
    p = S["pool"]
    S["pool-k"] = dict(p, cs={f: [dict(r, bias_scale=K_SCALE) for r in rows] for f, rows in p["cs"].items()})
    return S


def build(test):
    if test == "main":
        S, groups, used = C6.build(range(5), range(5), [])
    elif test == "replication A":
        S, groups, used = C6.build(range(5, 10), range(5, 10), [HERE / "results_v6/fresh_runs"])
    else:  # replication B: the v8 runs, usual fraction
        groups = {g["region"]: g for g in json.loads(I.INDEX.read_text())["regions"]}
        dwell = I.dwell_by_file()
        runs = {a: [C8.RUNS / f"v8bn_{a}_s{s}" for s in range(5)] for a in "BCDEF"}
        load = lambda dirs: C6.load_set(dirs, dwell, groups)
        S = {"pool": load([r for a in "BCDEF" for r in runs[a]]), "v4 B": load(runs["B"]),
             "O": load([r for a in "CDEF" for r in runs[a]])}
        used = {a: [r.name for r in rs] for a, rs in runs.items()}
    return add_k(S), groups, used


def assumption_check(S):
    """Per fold: the two calibration pools' mean error at BSE low + SE low (pp)."""
    out = {}
    for fold, rows in S["pool"]["cs"].items():
        by = {}
        for r in rows:
            if r["vs"] == "bse_low+se_low":
                by.setdefault(r["target"], []).append(r["f"] - r["truth"])
        m = {t: round(float(np.mean(v)), 2) for t, v in sorted(by.items())}
        fitted = D.ErrorModel(rows)
        out[fold] = dict(mean_error_by_target=m, sum=round(sum(m.values()), 2),
                         tau_mean=round(fitted.tau_mean, 2), tau_mean_deployed=round(K_SCALE * fitted.tau_mean, 2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res, all_rows = dict(k_scale=K_SCALE), []
    for test in TESTS:
        S, groups, used = build(test)
        C6.WRONG.clear()
        rows = C6.heldout(S, list(NAMES))
        it = C6.instruments(S, groups, list(NAMES))
        res[test] = dict(runs=used, heldout=C6.summarize_heldout(rows, list(NAMES)), instrument_test=it,
                         wrong_stops_other_microscopes=list(C6.WRONG))
        if test == "main":
            res["assumption_check"] = assumption_check(S)
        all_rows += [dict(test=test, **r) for r in rows]
        print(test, "done", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "combine_v9.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(a.out / "heldout_rows_v9.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    lines = ["| Test | Rule | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | "
             "Other microscopes, 10 / 7.5 / 5 pp |", "|---|---|---|---:|---|"]
    for test in TESTS:
        for n in NAMES:
            h, it = res[test]["heldout"][n], res[test]["instrument_test"][n]
            lines.append(f"| {test} | {n} | " + ", ".join(f"{h[t]['accepted']} / {h[t]['wrong']}" for t in ("5", "7.5", "10"))
                         + f" | {h['10']['mean_cost_x']}× | "
                         + ", ".join(f"{it[t]['accepted']} / {it[t]['wrong_stops']}" for t in ("10", "7.5", "5")) + " |")
    (a.out / "candidates_v9.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(res["assumption_check"], indent=1))


if __name__ == "__main__":
    main()
