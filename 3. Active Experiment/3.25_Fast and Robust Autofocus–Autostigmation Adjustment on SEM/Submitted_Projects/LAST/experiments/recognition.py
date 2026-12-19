"""Inner date-group test of verify-before-stopping on the frozen classical search path."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from last.observations import load_table

from .groups import GROUPS as G
from .reserve import LMIN, TEN, apply, batch_scores, load_ledgers, training_rows

ARMS = {
    "plain": ("tables", [0, 1]),
    "rich": ("tables", list(range(17))),
    "placebo": ("tables-placebo", list(range(17))),
}


def fit_recog(X, y, seed=0):
    m = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.1,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed,
        early_stopping=False,
    )
    return m.fit(X, y)


def macro(res, vols):
    return float(np.mean([np.mean([r[0] for v, r in res if v == vol]) for vol in vols]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ledgers", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument("scrambled", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = load_ledgers(args.ledgers)
    paths = {"tables": args.tables, "tables-placebo": args.scrambled}
    tabs = {
        name: {v: load_table(paths[name] / f"{v}.npz")[0] for v in sum(G.values(), [])}
        for name in ("tables", "tables-placebo")
    }
    out = []
    for g, test in G.items():
        train = [v for k, vs in G.items() if k != g for v in vs]
        tr = [r for r in rows if r["volume"] in train]
        te = [r for r in rows if r["volume"] in test]
        scorers = {
            "tenengrad": (tabs["tables"], lambda A: {q: A[q][TEN] for q in A}),
            "lmin": (tabs["tables"], lambda A: {q: A[q][LMIN] for q in A}),
        }
        for arm, (tn, ch) in ARMS.items():
            t = time.time()
            X, y, _ = training_rows(tr, tabs[tn], ch, None, None)
            m = fit_recog(X, y)
            scorers[arm] = (tabs[tn], batch_scores(te, tabs[tn], m, ch))
            print(
                g,
                arm,
                "fit",
                X.shape,
                int(y.sum()),
                round(time.time() - t, 1),
                flush=True,
            )
        for cap in (25, 50):
            R = [r for r in te if r["cap"] == cap]
            row = dict(
                group=g,
                cap=cap,
                n=len(R),
                base=macro([(r["volume"], (r["success"],)) for r in R], test),
                base_charges=float(np.mean([r["charges"] for r in R])),
            )
            for name, (tb, sc) in scorers.items():
                for var in ("E1", "E2"):
                    res = [(r["volume"], apply(r, tb[r["volume"]], sc, var)) for r in R]
                    row[f"{name}_{var}"] = macro(res, test)
                    row[f"{name}_{var}_charges"] = float(
                        np.mean([x[1][1] for x in res])
                    )
                    row[f"{name}_{var}_how"] = {
                        k: sum(1 for x in res if x[1][3] == k)
                        for k in ("unchanged", "stay", "return", "no_budget")
                    }
            out.append(row)
            print(
                {
                    k: (
                        round(100 * v, 2)
                        if isinstance(v, float) and not k.endswith("charges")
                        else v
                    )
                    for k, v in row.items()
                    if not k.endswith("_how")
                },
                flush=True,
            )
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(out, output, indent=2)


if __name__ == "__main__":
    main()
