"""v12: the v5 pool with the v11 B variants added (V12_PLAN.md). CPU only, saved runs.

Post-hoc. Candidates pool (25), pool+Bshift (30), pool+BN16 (30), pool+both (35); selection
by combine_v6's training-row loss. Held-out labels only score.

  python combine_v12.py --out results_v12
  python combine_v12.py --out results_v12/replication --seeds 5-9 --replication
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import combine_v6 as C6
import combine_v8 as C8
import combine_v11 as C11
import instruments_v4 as I

CANDIDATES = ("pool", "pool+Bshift", "pool+BN16", "pool+both")


def build(seeds, tmp):
    groups = {g["region"]: g for g in json.loads(I.INDEX.read_text())["regions"]}
    dwell = I.dwell_by_file()
    d = C11.dirs_for(seeds)
    bn_runs = d["B-BN16"][0]
    for r in d["B"] + d["B-shift"] + bn_runs + d["C"] + d["D"] + d["E"] + d["F"]:
        assert (r / "summary.json").exists(), r
    bn = [C8.reading_dir(r, "fraction_bn16", tmp) for r in bn_runs]
    other = d["C"] + d["D"] + d["E"] + d["F"]
    load = lambda ds: C6.load_set(ds, dwell, groups)
    S = {"v4 B": load(d["B"]), "O": load(other), "pool": load(d["B"] + other),
         "pool+Bshift": load(d["B"] + d["B-shift"] + other),
         "pool+BN16": load(d["B"] + bn + other),
         "pool+both": load(d["B"] + d["B-shift"] + bn + other)}
    used = {k: [r.name for r in v] for k, v in
            dict(B=d["B"], Bshift=d["B-shift"], BN16=bn_runs, C=d["C"], D=d["D"], E=d["E"], F=d["F"]).items()}
    return S, groups, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=C6.seeds_arg, default=range(5))
    ap.add_argument("--replication", action="store_true", help="no selection (V12_PLAN.md)")
    a = ap.parse_args()
    names = list(CANDIDATES)
    with tempfile.TemporaryDirectory() as tmp:
        S, groups, used = build(a.seeds, tmp)
        res = dict(runs=used, lam=C6.LAM)
        if not a.replication:
            cv = C6.training_cv(S, names)
            best = min(names, key=lambda n: (cv[n]["loss"], names.index(n)))
            if best != "pool" and cv[best]["loss"] >= cv["pool"]["loss"] - C6.A_OVER_W:
                best = "pool"
            res.update(training_cv=cv, selected=best)
        rows = C6.heldout(S, names)
        res["heldout"] = C6.summarize_heldout(rows, names)
        res["fixed_mae"] = C6.fixed(S, names)
        res["instrument_test"] = C6.instruments(S, groups, names)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "combine_v12.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(a.out / "heldout_rows_v12.csv", "w", newline="") as f:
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
    (a.out / "candidates_v12.md").write_text("\n".join(lines) + "\n")
    with open(a.out / "instrument_wrong_stops_v12.csv", "w", newline="") as f:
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
