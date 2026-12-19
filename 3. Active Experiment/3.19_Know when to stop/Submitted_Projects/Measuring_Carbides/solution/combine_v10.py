"""v10: the pool read from the probabilities, mean(p), instead of the thresholded mask
(V10_PLAN.md). CPU only, from the v10 runs.

Post-hoc. Every v10 run records the usual fraction and fraction_soft from the same
prediction. A reading's tables are the run's tables with `fraction` replaced (temporary
copies, combine_v8.reading_dir), so selection, decision layer and tests are combine_v6.py's,
unchanged. Held-out labels only score.

  python combine_v10.py --out results_v10
  python combine_v10.py --out results_v10/replication --seeds-be 5-9 --replication
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import combine_v6 as C6
import combine_v8 as C8
import instruments_v4 as I

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results_v10/runs"
PREFIX = "v10soft"
READINGS = {"pool-plain": "fraction", "pool-soft": "fraction_soft"}
CANDIDATES = tuple(READINGS)


def build(seeds_be, tmp):
    groups = {g["region"]: g for g in json.loads(I.INDEX.read_text())["regions"]}
    dwell = I.dwell_by_file()
    seeds = {"B": seeds_be, "C": range(5), "D": range(5), "E": seeds_be, "F": range(5)}
    runs = {a: [RUNS / f"{PREFIX}_{a}_s{s}" for s in seeds[a]] for a in "BCDEF"}
    for rs in runs.values():
        for r in rs:
            assert (r / "summary.json").exists(), r
    load = lambda dirs: C6.load_set(dirs, dwell, groups)
    S = {name: load([C8.reading_dir(r, col, tmp) for a in "BCDEF" for r in runs[a]])
         for name, col in READINGS.items()}
    S["pool"] = S["pool-plain"]  # costs, folds and diagnostics in combine_v6's functions
    S["v4 B"] = load(runs["B"])
    S["O"] = load([r for a in "CDEF" for r in runs[a]])
    return S, groups, {a: [r.name for r in rs] for a, rs in runs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds-be", type=C6.seeds_arg, default=range(5), help="seeds of arms B and E")
    ap.add_argument("--replication", action="store_true", help="no selection (V10_PLAN.md)")
    a = ap.parse_args()
    names = list(CANDIDATES)
    with tempfile.TemporaryDirectory() as tmp:
        S, groups, used = build(a.seeds_be, tmp)
        res = dict(runs=used, lam=C6.LAM)
        if not a.replication:
            cv = C6.training_cv(S, names)
            best = min(names, key=lambda n: (cv[n]["loss"], names.index(n)))
            if best != "pool-plain" and cv[best]["loss"] >= cv["pool-plain"]["loss"] - C6.A_OVER_W:
                best = "pool-plain"
            res.update(training_cv=cv, selected=best)
        rows = C6.heldout(S, names)
        res["heldout"] = C6.summarize_heldout(rows, names)
        res["fixed_mae"] = C6.fixed(S, names)
        res["instrument_test"] = C6.instruments(S, groups, names)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "combine_v10.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(a.out / "heldout_rows_v10.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Rule | Training loss | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | "
             "Other microscopes, 10 / 7.5 / 5 pp | MAE BL / BL+SL / all four |", "|---|---:|---|---:|---|---|"]
    for n in names:
        h, it, fm = res["heldout"][n], res["instrument_test"][n], res["fixed_mae"][n]
        cvl = res.get("training_cv", {}).get(n, {}).get("loss", "–")
        lines.append(f"| {n} | {cvl} | " + ", ".join(f"{h[t]['accepted']} / {h[t]['wrong']}" for t in ("5", "7.5", "10"))
                     + f" | {h['10']['mean_cost_x']}× | "
                     + ", ".join(f"{it[t]['accepted']} / {it[t]['wrong_stops']}" for t in ("10", "7.5", "5"))
                     + " | " + " / ".join(f"{v:.1f}" for v in fm.values()) + " |")
    (a.out / "candidates_v10.md").write_text("\n".join(lines) + "\n")
    with open(a.out / "instrument_wrong_stops_v10.csv", "w", newline="") as f:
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
