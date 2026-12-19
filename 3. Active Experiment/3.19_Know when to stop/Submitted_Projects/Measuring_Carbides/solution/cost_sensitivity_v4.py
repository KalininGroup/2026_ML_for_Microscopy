"""V4_INSTRUMENT_PLAN.md test 2: does a per-image acquisition overhead change decisions?

Cost of an image = dwell x 1,048,576 px (seconds) + o seconds, o in OVERHEADS, the first
BSE-low image included. Decision layer exactly as decision_v4.py (lambda = 0.01 per unit
of the region's BSE-low cost). Run on the original v4 C ensemble.

  python cost_sensitivity_v4.py results_v4/runs/v4C_s* --out results_v4/cost_sensitivity
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import decision_v4 as D

OVERHEADS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
LAM = 0.01


def with_overhead(tab, o):
    out = {}
    for vs, d in tab.items():
        out[vs] = dict(d, cost=d["cost"] / 1e6 + o * len(vs.split("+")))  # µs·px -> s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    test, train = D.load(a.runs)
    rows = []
    for spec in sorted(test):
        cs = train[spec]["cross_specimen"]
        model, ratios = D.ErrorModel(cs), D.u_ratios(cs)
        for roi, tab in sorted(test[spec].items()):
            for o in OVERHEADS:
                t = with_overhead(tab, o)
                for tol in D.TOLS:
                    vs, acc, cost, _ = D.dp_policy(t, model, ratios, tol, LAM)
                    rows.append(dict(specimen=spec, roi=roi, overhead_s=o, tol=tol, views=vs,
                                     accepted=acc, time_s=cost,
                                     error_pp=abs(tab[vs]["f"] - tab[vs]["ref"])))
    base = {(r["roi"], r["tol"]): (r["views"], r["accepted"]) for r in rows
            if r["overhead_s"] == 0.0}
    summary = []
    for o in OVERHEADS:
        for tol in D.TOLS:
            rs = [r for r in rows if r["overhead_s"] == o and r["tol"] == tol]
            acc = [r for r in rs if r["accepted"]]
            by = {}
            for r in acc:
                by.setdefault(r["specimen"], []).append(r["error_pp"])
            summary.append(dict(
                overhead_s=o, tol=tol, accepted=len(acc),
                wrong_stops=int(sum(r["error_pp"] > tol for r in acc)),
                mae_accepted_macro=round(D.macro(by), 2) if acc else None,
                mean_time_s=round(float(np.mean([r["time_s"] for r in rs])), 2),
                decisions_changed=int(sum((r["views"], r["accepted"]) != base[(r["roi"], tol)]
                                      for r in rs))))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "cost_sensitivity_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.out / "cost_sensitivity.json").write_text(json.dumps(summary, indent=1) + "\n")
    with open(a.out / "cost_sensitivity.md", "w") as f:
        f.write("| overhead per image (s) | tolerance (pp) | accepted | wrong stops | MAE accepted (pp) "
                "| mean time per region (s) | decisions changed vs 0 s |\n|---:|---:|---:|---:|---:|---:|---:|\n")
        for s in summary:
            f.write(f"| {s['overhead_s']:g} | {s['tol']:g} | {s['accepted']} | {s['wrong_stops']} | "
                    f"{s['mae_accepted_macro'] if s['mae_accepted_macro'] is not None else '–'} | "
                    f"{s['mean_time_s']} | {s['decisions_changed']} |\n")
    print(open(a.out / "cost_sensitivity.md").read())


if __name__ == "__main__":
    main()
