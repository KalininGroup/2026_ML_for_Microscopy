"""Random search of finder parameters on the ladder VALIDATION split only.

Objective: pooled F1 (primary) minus a small penalty on matched error. Writes all trials to
configs/tuning_finder.csv and the best parameters to configs/finder_tuned.json.
"""

import argparse
import csv
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from trustatoms.data import ROOT, load_split, score, summarise
from trustatoms.finder import FinderParams, find_columns

DATA = None


def _init(dataset, split, stride):
    global DATA
    DATA = load_split(dataset, split)[::stride]


def _evaluate(kw):
    p = FinderParams(**kw)
    rows = []
    for r, im, xy in DATA:
        rows.append(score(find_columns(im, p)["xy"], xy))
    s = summarise(rows)
    return {**kw, **{k: s[k] for k in ["f1", "fp", "fn", "mean_error_px"]}}


def sample_params(rng, base=None):
    kw = dict(
        sigma=float(rng.choice([0.0, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5])),
        rho=float(rng.uniform(0.2, 0.5)),
        z_min=float(rng.uniform(1.5, 8.0)),
        rel_min=float(rng.uniform(0.0, 0.2)),
        bg_scale=float(rng.uniform(0.4, 1.2)),
        refine_sigma=float(rng.choice([0.0, 0.5, 0.75, 1.0, 1.5])),
        min_nms=float(rng.choice([2.0, 2.5, 3.0])),
    )
    if base is not None:  # local perturbation around the incumbent
        kw = dict(base)
        kw["sigma"] = float(np.clip(base["sigma"] + rng.normal(0, 0.25), 0, 3))
        kw["rho"] = float(np.clip(base["rho"] + rng.normal(0, 0.03), 0.15, 0.6))
        kw["z_min"] = float(np.clip(base["z_min"] + rng.normal(0, 0.7), 0.5, 12))
        kw["rel_min"] = float(np.clip(base["rel_min"] + rng.normal(0, 0.02), 0, 0.4))
        kw["bg_scale"] = float(np.clip(base["bg_scale"] + rng.normal(0, 0.08), 0.3, 1.5))
        kw["refine_sigma"] = float(np.clip(base["refine_sigma"] + rng.normal(0, 0.15), 0, 2))
    return kw


def objective(t):
    return t["f1"] - 0.02 * t["mean_error_px"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ladder-all")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--n-random", type=int, default=112)
    ap.add_argument("--n-local", type=int, default=112)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--tag", default="finder")
    args = ap.parse_args()
    if args.split != "validation":
        raise SystemExit("Tuning is only allowed on the validation split")
    rng = np.random.default_rng(118)
    t0 = time.time()
    trials = []
    with mp.Pool(args.workers, _init, (args.dataset, args.split, args.stride)) as pool:
        cands = [sample_params(rng) for _ in range(args.n_random)]
        cands.append(FinderParams(rho=0.3).to_dict() | {})
        cands = [{k: c[k] for k in sample_params(rng)} for c in cands]
        trials += pool.map(_evaluate, cands)
        for rnd in range(4):
            best = sorted(trials, key=objective)[-4:]
            cands = []
            for b in best:
                base = {k: b[k] for k in sample_params(rng)}
                cands += [sample_params(rng, base) for _ in range(args.n_local // 16)]
            trials += pool.map(_evaluate, cands)
            bb = max(trials, key=objective)
            print(f"round {rnd}: best f1={bb['f1']:.4f} err={bb['mean_error_px']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    out = ROOT / "configs"
    out.mkdir(exist_ok=True)
    with (out / f"tuning_{args.tag}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(trials[0]))
        w.writeheader()
        w.writerows(sorted(trials, key=objective, reverse=True))
    best = max(trials, key=objective)
    params = {k: best[k] for k in sample_params(rng)}
    full = FinderParams(**params).to_dict()
    (out / f"{args.tag}_tuned.json").write_text(json.dumps(
        {"params": full, "val_subset_metrics": {k: best[k] for k in ["f1", "fp", "fn", "mean_error_px"]},
         "tuned_on": f"{args.dataset}/{args.split} stride {args.stride}", "n_trials": len(trials)}, indent=2))
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
