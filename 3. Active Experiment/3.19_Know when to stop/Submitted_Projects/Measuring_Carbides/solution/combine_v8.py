"""v8: the pool with test-time BatchNorm adaptation (V8_PLAN.md). CPU only, from the v8 runs.

Post-hoc and exploratory. Every v8 run records the usual fraction and two adapted ones
(fraction_bn0, fraction_bn16) from the same model. A reading's tables are the run's
tables with `fraction` replaced by that reading (in temporary copies), so selection,
decision layer and tests are combine_v6.py's, unchanged. Held-out labels only score.

  python combine_v8.py --out results_v8
  python combine_v8.py --out results_v8/replication --seeds-be 5-9 --replication
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import combine_v6 as C6
import instruments_v4 as I

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results_v8/runs"
READINGS = {"pool-plain": "fraction", "pool-BN-full": "fraction_bn0", "pool-BN-16": "fraction_bn16"}
CANDIDATES = tuple(READINGS)
FILES = ("heldout_viewset_table.csv", "crossfit_training.csv", "extras_viewset_table.csv")


def reading_dir(run, col, tmp):
    """A copy of the run's tables with `fraction` taken from column `col` where recorded
    (spatial hold-out rows and the full-frame variant keep the usual fraction; unused)."""
    if col == "fraction":
        return run
    out = Path(tmp) / col / run.name
    out.mkdir(parents=True)
    for name in FILES:
        rows = list(csv.DictReader(open(run / name)))
        for r in rows:
            if r.get(col):
                r["fraction"] = r[col]
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return out


def build(seeds_be, tmp):
    groups = {g["region"]: g for g in json.loads(I.INDEX.read_text())["regions"]}
    dwell = I.dwell_by_file()
    seeds = {"B": seeds_be, "C": range(5), "D": range(5), "E": seeds_be, "F": range(5)}
    runs = {a: [RUNS / f"v8bn_{a}_s{s}" for s in seeds[a]] for a in "BCDEF"}
    for a, rs in runs.items():
        for r in rs:
            assert (r / "summary.json").exists(), r
    load = lambda dirs: C6.load_set(dirs, dwell, groups)
    S = {}
    for name, col in READINGS.items():
        S[name] = load([reading_dir(r, col, tmp) for a in "BCDEF" for r in runs[a]])
    S["pool"] = S["pool-plain"]  # costs, folds and diagnostics in combine_v6's functions
    S["v4 B"] = load(runs["B"])
    S["O"] = load([r for a in "CDEF" for r in runs[a]])
    return S, groups, {a: [r.name for r in rs] for a, rs in runs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds-be", type=C6.seeds_arg, default=range(5), help="seeds of arms B and E")
    ap.add_argument("--replication", action="store_true", help="no selection (V8_PLAN.md)")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        S, groups, used = build(a.seeds_be, tmp)
        names = list(CANDIDATES)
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
    (a.out / "combine_v8.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(a.out / "heldout_rows_v8.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(a.out / "candidates_v8.md", "w") as f:
        f.write("| Rule | Training loss | Held-out 5 pp: acc / wrong | 7.5 pp | 10 pp | Cost at 10 pp | "
                "Other microscopes 10 pp | 7.5 pp | 5 pp | MAE BL / BL+SL / all four |\n"
                "|---|---:|---|---|---|---:|---|---|---|---|\n")
        for n in names:
            h, it, fm = res["heldout"][n], res["instrument_test"][n], res["fixed_mae"][n]
            cvl = res.get("training_cv", {}).get(n, {}).get("loss", "–")
            f.write(f"| {n} | {cvl} | {h['5']['accepted']} / {h['5']['wrong']} | "
                    f"{h['7.5']['accepted']} / {h['7.5']['wrong']} | {h['10']['accepted']} / {h['10']['wrong']} | "
                    f"{h['10']['mean_cost_x']}× | {it['10']['accepted']} / {it['10']['wrong_stops']} | "
                    f"{it['7.5']['accepted']} / {it['7.5']['wrong_stops']} | "
                    f"{it['5']['accepted']} / {it['5']['wrong_stops']} | " + " / ".join(f"{v:.1f}" for v in fm.values()) + " |\n")
    with open(a.out / "instrument_wrong_stops_v8.csv", "w", newline="") as f:
        cols = ["rule", "tol", "sem", "voltage", "group", "decided_by", "views", "estimate", "ref",
                "error_pp", "f_B", "f_O", "f_P", "u_P"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(C6.WRONG)
    print(open(a.out / "candidates_v8.md").read())
    if not a.replication:
        print("selected:", res["selected"])
        print(json.dumps({n: {k: res["training_cv"][n][k] for k in ("loss", "accepted", "wrong")}
                          for n in res["training_cv"]}, indent=1))


if __name__ == "__main__":
    main()
