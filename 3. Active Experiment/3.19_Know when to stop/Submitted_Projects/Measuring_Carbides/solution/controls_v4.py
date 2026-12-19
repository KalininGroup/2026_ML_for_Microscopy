"""Equal-budget controls for a seed ensemble (V4_PLAN.md, "Controls and reporting").

The earlier random control shuffled the headline policy's view plans across regions.
That policy buys all four views everywhere, so every shuffle was the same plan and the
20 seeds gave one number. Here the random arms spend a PARTIAL budget:

  random SE low on k of the 4 regions of each fold (k = 1, 2, 3), the rest BSE low only
  random BSE high on 2 of 4 (the starter's random-upgrade arm), the rest BSE low only

each over seeds 0-19, against an informed arm with the same budget: SE low goes to the
k regions whose BSE-low estimate the seeds disagree on most (label-free). MAE is
macro-averaged over specimens like the starter's summarize() (every specimen has 4
regions, so it equals the plain mean). Cost is the starter's dwell x pixels proxy.

  python controls_v4.py RUN_DIR [RUN_DIR ...] --out OUT_DIR
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BL, BL_SL, BL_BH = "bse_low", "bse_low+se_low", "bse_low+bse_high"
TRAINING_MEAN_PP = 14.26  # starter baseline, full-resolution labels (docs/baseline-results.md)


def load(run_dirs):
    """{roi: {views: dict(fracs=[...], ref, cost, specimen)}} pooled over seed runs."""
    t = defaultdict(dict)
    for d in run_dirs:
        for r in csv.DictReader(open(Path(d) / "heldout_viewset_table.csv")):
            e = t[r["roi"]].setdefault(r["views"], dict(fracs=[], ref=float(r["ref"]),
                                                        cost=float(r["cost"]),
                                                        specimen=r["specimen"]))
            e["fracs"].append(float(r["fraction"]))
    return t


def plan_score(t, plan):
    """plan: {roi: views}. Returns (macro MAE pp, mean cost) for the ensemble mean."""
    by_spec = defaultdict(list)
    costs = []
    for roi, vs in plan.items():
        e = t[roi][vs]
        by_spec[e["specimen"]].append(100 * abs(np.mean(e["fracs"]) - e["ref"]))
        costs.append(e["cost"])
    return float(np.mean([np.mean(v) for v in by_spec.values()])), float(np.mean(costs))


def folds(t):
    f = defaultdict(list)
    for roi, d in t.items():
        f[d[BL]["specimen"]].append(roi)
    return {k: sorted(v) for k, v in sorted(f.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t = load(a.runs)
    F = folds(t)
    base_cost = np.mean([t[r][BL]["cost"] for r in t])
    rows = []

    def add(name, mae, cost, **kw):
        rows.append(dict(arm=name, mae_pp=mae, cost=cost, cost_x=cost / base_cost, **kw))

    for vs in (BL, BL_SL, BL_BH, "bse_low+bse_high+se_low+se_high"):
        add(f"fixed: {vs}", *plan_score(t, {r: vs for r in t}))
    sd_bl = {r: float(np.std(t[r][BL]["fracs"])) for r in t}
    for k in (1, 2, 3):
        maes = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            plan = {}
            for spec, rois in F.items():
                pick = set(rng.choice(rois, k, replace=False))
                plan.update({r: BL_SL if r in pick else BL for r in rois})
            maes.append(plan_score(t, plan))
        m = np.array([x[0] for x in maes])
        add(f"random SE low on {k}/4", float(m.mean()), maes[0][1],
            mae_sd=float(m.std()), mae_min=float(m.min()), mae_max=float(m.max()))
        plan = {}
        for spec, rois in F.items():
            pick = set(sorted(rois, key=lambda r: -sd_bl[r])[:k])
            plan.update({r: BL_SL if r in pick else BL for r in rois})
        mae, cost = plan_score(t, plan)
        add(f"informed SE low on {k}/4 (highest seed SD)", mae, cost,
            beats_random_seeds=int(sum(mae < x[0] for x in maes)))
    maes = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        plan = {}
        for spec, rois in F.items():
            pick = set(rng.choice(rois, 2, replace=False))
            plan.update({r: BL_BH if r in pick else BL for r in rois})
        maes.append(plan_score(t, plan))
    m = np.array([x[0] for x in maes])
    add("random BSE high on 2/4 (starter arm)", float(m.mean()), maes[0][1],
        mae_sd=float(m.std()), mae_min=float(m.min()), mae_max=float(m.max()))

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "controls.json").write_text(json.dumps(dict(
        runs=[str(p) for p in a.runs], n_seeds_in_ensemble=len(a.runs),
        training_mean_pp=TRAINING_MEAN_PP, arms=rows), indent=2) + "\n")
    lines = [f"Ensemble of {len(a.runs)} runs. Training mean (starter): {TRAINING_MEAN_PP} pp.",
             "", "| Arm | MAE (pp) | Cost (× BSE low) | Random seeds 0–19 |", "|---|---:|---:|---|"]
    for r in rows:
        extra = ""
        if "mae_sd" in r:
            extra = f"SD {r['mae_sd']:.1f}, range {r['mae_min']:.1f}–{r['mae_max']:.1f}"
        if "beats_random_seeds" in r:
            extra = f"better than {r['beats_random_seeds']}/20 random draws"
        lines.append(f"| {r['arm']} | {r['mae_pp']:.1f} | {r['cost_x']:.1f} | {extra} |")
    (a.out / "controls.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
