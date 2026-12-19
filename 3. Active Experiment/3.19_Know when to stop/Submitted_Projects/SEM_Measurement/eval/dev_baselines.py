"""Controls on the DEV split (training specimens; labels allowed) to compare prompt iterations:
always_low, always_high, best view according to crossfit_view_accuracy, oracle. Reads the label-free cache.
Usage: python eval/dev_baselines.py [--run <tag>]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.env import view_cost  # noqa: E402
from eval.ds_common import TILE_COST_UNIT, load_episodes, tile_label  # noqa: E402
from eval.ds_policies import crossfit_data, fit_calibrated, prior  # noqa: E402
from eval.run_agent import dev_episodes  # noqa: E402
from seg.common import ROOT, train_set_tag  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="subset_v1"); ap.add_argument("--run"); a = ap.parse_args()
eps = load_episodes(); by = {e["roi"]: e for e in eps}
C = ROOT / "results/seg" / a.config / "cache"
cals = {}
agent = {}
if a.run:
    for l in (ROOT / f"results/agent/{a.config}/dev/{a.run}/rep0.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l); agent[r["roi"]] = r
rows = []
for e, train, fold in dev_episodes(eps):
    if fold not in cals:
        cals[fold] = fit_calibrated(crossfit_data(a.config, fold, by))
    ref = float(tile_label(e).mean())
    seg = {v: json.loads((C / f"{train_set_tag(train)}__{e['roi']}__{v}.json").read_text()) for v in e["views"]}

    def u(v, lam=0.1):
        c = view_cost(e, "bse_low") + (view_cost(e, v) if v != "bse_low" else 0)
        return (1 if abs(seg[v]["fraction"] - ref) * 100 <= 5 else -2) - lam * c / TILE_COST_UNIT
    hi = "bse_high" if "bse_high" in e["views"] else "bse_low"
    best_prior = max((v for v in e["views"] if v != "bse_low"), key=lambda v: prior(cals[fold], e, v))
    errs = {v: round(abs(seg[v]["fraction"] - ref) * 100, 1) for v in e["views"]}
    row = {"roi": e["roi"], "always_low": u("bse_low"), "always_high": u(hi), "best_prior_view": u(best_prior),
           "oracle": max(max(u(v) for v in e["views"]), 0.0)}
    if agent:
        row["agent"] = agent[e["roi"]]["utility@0.1"]
    rows.append(row)
    print(f"{e['roi'][:48]:48s} errs={errs} " + (f"agent={row.get('agent', 0):+.2f} {agent[e['roi']]['decision']['action'] if agent else ''}"))
print({k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0] if k != "roi"})
