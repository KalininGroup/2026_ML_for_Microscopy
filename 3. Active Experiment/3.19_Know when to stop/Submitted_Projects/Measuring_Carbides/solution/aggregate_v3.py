"""Pool the seed runs of evaluate_v3.py: seed mean +- SD per variant, and a 5-seed ensemble.

Ensemble (fixed in V3_PLAN.md before the runs): fraction = mean over seeds; bound
u = q * max(0.01, b0 + b1 nov + b2 unc + b3 sd), sd = SD of the seeds' fractions,
b >= 0 by NNLS on the pooled TRAINING calibration rows of the fold (seed means), q = the
split-conformal 80 % quantile; view order from the ensemble's cross-specimen errors.
Held-out labels enter only the final scoring.

Usage: python aggregate_v3.py RUNS_DIR OUT_DIR
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr

from evaluate import SWEEP, TOLERANCE, label_set, simulate
from know_when_to_stop import START, STARTER, VIEWS, canon, cost_of, view_sets
from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset

LEVEL = 0.8
KEY_POLICIES = ["training_mean", "fixed:bse_low", "fixed:bse_low+se_low",
                "fixed:bse_low+bse_high+se_low+se_high", "stop_abstain@5",
                "stop_abstain@10", "stop_forced@5"]


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def runs_of(root: Path, variant):
    return sorted(p for p in root.glob(f"{variant}_s*") if (p / "summary.json").exists())


def seed_stats(runs):
    per = defaultdict(list)
    for p in runs:
        s = json.loads((p / "summary.json").read_text())
        for name in KEY_POLICIES:
            for k in ("mae_pp", "coverage", "wrong_stop_fraction_of_all", "cost_proxy"):
                per[f"{name}|{k}"].append(s["policies"][name][k])
        d = s["diagnostics"]
        per["bound_coverage"].append(d["bound_coverage"])
        per["spearman_bound_vs_error"].append(d["spearman_bound_vs_error"])
    out = {}
    for k, v in per.items():
        x = np.array([np.nan if a is None else a for a in v], float)
        out[k] = dict(mean=float(np.nanmean(x)) if np.isfinite(x).any() else None,
                      sd=float(np.nanstd(x, ddof=1)) if np.isfinite(x).sum() > 1 else None,
                      n=int(np.isfinite(x).sum()), values=[None if np.isnan(a) else a for a in x])
    return out


def raw4(b, nov, unc, sd):
    return max(0.01, b[0] + b[1] * nov + b[2] * unc + b[3] * sd)


def ensemble(runs, regions):
    """Returns (rows for summarize, per-view-set held-out table, diagnostics)."""
    by_roi = {r["roi"]: r for r in regions}
    held_tab = defaultdict(list)   # (roi, views) -> per-seed rows
    cal_tab = defaultdict(list)    # (fold, kind, roi, views) -> per-seed rows
    for p in runs:
        for r in read_csv(p / "heldout_viewset_table.csv"):
            held_tab[(r["roi"], r["views"])].append(r)
        for r in read_csv(p / "crossfit_training.csv"):
            cal_tab[(r["outer_fold"], r["kind"], r["roi"], r["views"])].append(r)

    def pool(rs):
        f = np.array([float(r["fraction"]) for r in rs])
        unc = np.mean([float(r["tta"]) + float(r["band"]) + float(r["spread"]) for r in rs])
        return dict(fraction=float(f.mean()), sd=float(f.std(ddof=1)) if len(f) > 1 else 0.0,
                    nov=float(np.mean([float(r["nov"]) for r in rs])), unc=float(unc))

    tables, fold_info = {}, {}
    for fold in sorted({k[0] for k in cal_tab}):
        crow = []
        for (fo, kind, roi, vs), rs in cal_tab.items():
            if fo != fold:
                continue
            x = pool(rs)
            truth = float(rs[0]["truth"])
            crow.append(dict(kind=kind, roi=roi, views=vs, err=abs(x["fraction"] - truth), **x))
        A = np.array([[1.0, c["nov"], c["unc"], c["sd"]] for c in crow])
        e = np.array([c["err"] for c in crow])
        b, _ = nnls(A, e)
        ratios = np.sort([c["err"] / raw4(b, c["nov"], c["unc"], c["sd"]) for c in crow])
        k = min(len(ratios), int(np.ceil(LEVEL * (len(ratios) + 1))))
        q = float(ratios[k - 1])
        cs = [c for c in crow if c["kind"] == "cross_specimen"]
        err = {(c["roi"], c["views"]): c["err"] for c in cs}
        cr = sorted({c["roi"] for c in cs})
        current, order, remaining = (START,), [], [v for v in VIEWS if v != START]
        while remaining:
            def gain(v):
                nxt = canon((*current, v))
                return (np.mean([err[(r, label_set(current))] - err[(r, label_set(nxt))]
                                 for r in cr]) / np.mean([cost_of(by_roi[r], v) for r in cr]))
            best = max(remaining, key=gain)
            order.append(best)
            remaining.remove(best)
            current = canon((*current, best))
        fold_info[fold] = dict(b=b.tolist(), q=q, order=order, n_cal_rows=len(crow))
        for r in [r for r in regions if r["specimen"] == fold]:
            t = {}
            for vs in view_sets():
                rs = held_tab[(r["roi"], label_set(vs))]
                x = pool(rs)
                ref = float(rs[0]["ref"])
                t[vs] = dict(views=vs, fraction=x["fraction"], sd=x["sd"], nov=x["nov"],
                             unc=x["unc"], cost=float(rs[0]["cost"]), ref=ref,
                             error_pp=100 * abs(x["fraction"] - ref),
                             bound_pp=100 * q * raw4(b, x["nov"], x["unc"], x["sd"]))
            tables[r["roi"]] = dict(held=fold, table=t, order=order)

    rows = []

    def add(policy, roi, row, accepted):
        rows.append(dict(policy=policy, specimen=tables[roi]["held"], roi=roi,
                         prediction_fraction=row["fraction"], reference_fraction=row["ref"],
                         error_pp=row["error_pp"], iou=None, accepted=bool(accepted),
                         cost_proxy=row["cost"], requested=label_set(row["views"]),
                         bound_pp=row["bound_pp"]))

    for roi, info in tables.items():
        t, order = info["table"], info["order"]
        for vs in view_sets():
            add(f"fixed:{label_set(vs)}", roi, t[vs], True)
        for tol in SWEEP:
            row, acc = simulate(t, order, tol)
            add(f"stop_abstain@{tol:g}", roi, row, acc)
            row, _ = simulate(t, order, tol, force=True)
            add(f"stop_forced@{tol:g}", roi, row, True)
    allt = [row for info in tables.values() for row in info["table"].values()]
    rho = spearmanr([r["bound_pp"] for r in allt], [r["error_pp"] for r in allt])
    rho_sd = spearmanr([r["sd"] for r in allt], [r["error_pp"] for r in allt])
    diag = dict(n_seeds=len(runs), folds=fold_info,
                bound_coverage=float(np.mean([r["error_pp"] <= r["bound_pp"] for r in allt])),
                spearman_bound_vs_error=float(rho.statistic),
                spearman_seed_sd_vs_error=float(rho_sd.statistic))
    return rows, tables, diag


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    regions = Dataset(STARTER / "data" / "processed").regions
    result, per_region = {}, []
    for variant in ("v2", "v3"):
        runs = runs_of(root, variant)
        if not runs:
            continue
        rows, tables, diag = ensemble(runs, regions)
        summ = summarize(rows, TOLERANCE)
        result[variant] = dict(
            seeds=[p.name for p in runs], seed_stats=seed_stats(runs),
            ensemble=dict(policies={k: {m: summ[k][m] for m in
                                        ("mae_pp", "coverage", "wrong_stop_fraction_of_all",
                                         "cost_proxy")}
                                    for k in summ}, diagnostics=diag))
        for roi, info in tables.items():
            t = info["table"]
            for vs in ((START,), canon(("bse_low", "se_low")), tuple(VIEWS)):
                seeds = [float(r["error_pp"]) for p in runs
                         for r in read_csv(p / "heldout_viewset_table.csv")
                         if r["roi"] == roi and r["views"] == label_set(vs)]
                per_region.append(dict(variant=variant, roi=roi, specimen=info["held"],
                                       views=label_set(vs), ref=t[vs]["ref"],
                                       ensemble_fraction=t[vs]["fraction"],
                                       ensemble_error_pp=t[vs]["error_pp"],
                                       ensemble_bound_pp=t[vs]["bound_pp"],
                                       seed_sd_pp=100 * t[vs]["sd"],
                                       seed_error_mean_pp=float(np.mean(seeds)),
                                       seed_error_sd_pp=float(np.std(seeds, ddof=1))
                                       if len(seeds) > 1 else 0.0))
    (out / "summary_v3.json").write_text(json.dumps(result, indent=1) + "\n")
    with (out / "per_region_v2_v3.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_region[0]))
        w.writeheader()
        w.writerows(per_region)

    def fmt(st):
        if st is None or st["mean"] is None:
            return "–"
        return f"{st['mean']:.1f} ± {st['sd']:.1f}" if st["sd"] is not None else f"{st['mean']:.1f}"

    lines = ["| metric | " + " | ".join(f"{v} seeds (mean ± SD) | {v} ensemble" for v in result) + " |",
             "|---|" + "---|---|" * len(result)]
    for name in KEY_POLICIES:
        for m in ("mae_pp", "coverage"):
            if name.startswith("fixed") or name == "training_mean":
                if m == "coverage":
                    continue
            cells = []
            for v, r in result.items():
                st = r["seed_stats"].get(f"{name}|{m}")
                scale = 100 if m == "coverage" else 1
                st = st and dict(st, mean=None if st["mean"] is None else st["mean"] * scale,
                                 sd=None if st["sd"] is None else st["sd"] * scale)
                e = r["ensemble"]["policies"].get(name, {}).get(m)
                cells += [fmt(st), "–" if e is None else f"{e * scale:.1f}"]
            unit = "coverage %" if m == "coverage" else "MAE pp"
            lines.append(f"| {name} {unit} | " + " | ".join(cells) + " |")
    for k, label in (("bound_coverage", "bound coverage %"),
                     ("spearman_bound_vs_error", "Spearman bound vs error")):
        cells = []
        for v, r in result.items():
            st = r["seed_stats"][k]
            sc = 100 if k == "bound_coverage" else 1
            cells += [f"{st['mean']*sc:.2f} ± {(st['sd'] or 0)*sc:.2f}",
                      f"{r['ensemble']['diagnostics'][k]*sc:.2f}"]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    (out / "table_v3.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for v, r in result.items():
        print(v, "ensemble seed-SD vs error Spearman:",
              round(r["ensemble"]["diagnostics"]["spearman_seed_sd_vs_error"], 3),
              "| folds:", {f: (np.round(x["b"], 3).tolist(), round(x["q"], 2), x["order"])
                           for f, x in r["ensemble"]["diagnostics"]["folds"].items()})


if __name__ == "__main__":
    main()
