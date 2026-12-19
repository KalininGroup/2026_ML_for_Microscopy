"""Full distribution of the starter's random_upgrade control.

Exactly reproduces the logic of `reliable_sem.benchmark.run` (same per-fold models,
same quality gate, same `budget_matched_random`), but fits each fold only once
and sweeps seeds 0-19 × upgrade fraction {0.25, 0.5, 0.75}.
It also saves always_low, always_high and quality_gate at each fraction as a reference.

Usage (from the repo root):
    python eval/random_sweep.py --data starter/data/processed --method fitted
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reliable_sem.benchmark import budget_matched_random
from reliable_sem.core import Dataset, QualityGate, Replay, ThresholdModel

SEEDS = list(range(20))
FRACTIONS = [0.25, 0.5, 0.75]
TOL_PP = 5.0


def per_fold_predictions(dataset, method):
    """Low/high predictions per ROI. Images are requested via Replay."""
    folds = []
    for held_out, train, test in dataset.folds():
        model = ThresholdModel(method).fit(train, dataset.image, dataset.label)
        gate = QualityGate().fit(train, dataset, method)
        assert held_out not in model.training_specimens | gate.training_specimens
        rois = []
        for region in test:
            replay = Replay(region, dataset.image)
            low = replay.request("bse_low")
            p_low = model.predict(low.image, low.view)
            cost_low = replay.cost
            high = replay.request("bse_high")
            p_high = model.predict(high.image, high.view)
            rois.append(
                {
                    "roi": region["roi"],
                    "frac_low": p_low.fraction,
                    "frac_high": p_high.fraction,
                    "score": gate.error_score(p_low),
                    "cost_low": cost_low,
                    "cost_high_extra": replay.cost - cost_low,
                }
            )
        # Labels only for scoring, after all decisions are made.
        truth = {r["roi"]: float(dataset.label(r["roi"]).mean()) for r in test}
        folds.append((held_out, rois, truth))
    return folds


def score(folds, upgrades_per_fold):
    """Macro MAE (ROI within specimen, then mean over specimens)."""
    spec_mae, spec_ws, spec_cost = [], [], []
    for (held_out, rois, truth), upgrades in zip(folds, upgrades_per_fold):
        errs, costs = [], []
        for i, r in enumerate(rois):
            f = r["frac_high"] if i in upgrades else r["frac_low"]
            errs.append(abs(f - truth[r["roi"]]) * 100)
            costs.append(r["cost_low"] + (r["cost_high_extra"] if i in upgrades else 0))
        spec_mae.append(np.mean(errs))
        spec_ws.append(np.mean(np.array(errs) > TOL_PP))
        spec_cost.append(np.mean(costs))
    return float(np.mean(spec_mae)), float(np.mean(spec_ws)), float(np.mean(spec_cost)), spec_mae


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="starter/data/processed")
    p.add_argument("--method", choices=["fitted", "otsu"], default="fitted")
    p.add_argument("--output", default="results/random_sweep")
    a = p.parse_args()

    dataset = Dataset(a.data)
    folds = per_fold_predictions(dataset, a.method)
    rows = []
    for frac in FRACTIONS:
        quality_sets = []
        for _, rois, _ in folds:
            scores = np.array([r["score"] for r in rois])
            count = int(round(frac * len(rois)))
            quality_sets.append(set(np.argsort(-scores, kind="stable")[:count]))
        fixed = {
            "always_low": [set() for _ in folds],
            "always_high": [set(range(len(r))) for _, r, _ in folds],
            "quality_gate": quality_sets,
        }
        for name, ups in fixed.items():
            mae, ws, cost, per = score(folds, ups)
            rows.append(dict(policy=name, upgrade_fraction=frac, seed=None, mae_pp=mae,
                             wrong_stop_all=ws, cost_proxy=cost,
                             **{f"mae_{f[0]}": m for f, m in zip(folds, per)}))
        for seed in SEEDS:
            ups = []
            for (_, rois, _), q in zip(folds, quality_sets):
                costs = [r["cost_high_extra"] for r in rois]
                ups.append(budget_matched_random(costs, q, seed))
            mae, ws, cost, per = score(folds, ups)
            rows.append(dict(policy="random_upgrade", upgrade_fraction=frac, seed=seed,
                             mae_pp=mae, wrong_stop_all=ws, cost_proxy=cost,
                             **{f"mae_{f[0]}": m for f, m in zip(folds, per)}))

    out = Path(a.output) / a.method
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "random_sweep.csv", index=False)
    rnd = df[df.policy == "random_upgrade"]
    summary = {
        "method": a.method, "seeds": SEEDS, "fractions": FRACTIONS, "tolerance_pp": TOL_PP,
        "random_upgrade": {
            str(f): {
                "mae_mean": float(g.mae_pp.mean()), "mae_std": float(g.mae_pp.std(ddof=1)),
                "mae_min": float(g.mae_pp.min()), "mae_median": float(g.mae_pp.median()),
                "mae_max": float(g.mae_pp.max()),
                "wrong_stop_mean": float(g.wrong_stop_all.mean()),
                "mae_all_seeds": [float(x) for x in g.mae_pp],
            }
            for f, g in rnd.groupby("upgrade_fraction")
        },
        "deterministic": df[df.policy != "random_upgrade"][
            ["policy", "upgrade_fraction", "mae_pp", "wrong_stop_all", "cost_proxy"]
        ].to_dict(orient="records"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps(vars(a) | {"seeds": SEEDS, "fractions": FRACTIONS,
                                                          "tolerance_pp": TOL_PP}, indent=2) + "\n")
    print(df.groupby(["policy", "upgrade_fraction"]).mae_pp.describe()[["count", "mean", "std", "min", "50%", "max"]].round(2))


if __name__ == "__main__":
    main()
