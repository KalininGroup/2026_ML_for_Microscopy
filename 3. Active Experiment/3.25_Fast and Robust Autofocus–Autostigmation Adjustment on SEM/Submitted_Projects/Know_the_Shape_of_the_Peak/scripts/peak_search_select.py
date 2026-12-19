"""Choose the search settings on held-back training volumes, then score the fold's test volumes once.

For each fold and budget: every setting in GRID is scored on 8 training volumes held back from the
template (inner split); the best one is then scored on the fold's test volumes with the template
learned from all training volumes. The test volumes never influence the choice.

Run from the repo root:
  python scripts/peak_search_select.py --split kit --fold 0 --out outputs/peak_select_kit0.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from semafas import provenance
from semafas.offline import KIT, evaluate, template_of
from semafas.volumes import inner_split, kit_folds, session_folds

GRID = {"sigma": [0.2, 0.3, 0.4, 0.6], "spread_below": [0.0, 0.3, 0.6], "safe": [0.9, 0.97], "tau": [0.95]}
GRID_DIRECTION = {"sigma": [0.3, 0.4, 0.6], "spread_below": [0.0, 0.3], "safe": [0.9, 0.97], "tau": [0.95],
                  "sigma_extra": [0.1, 0.2, 0.4]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["kit", "session"], default="kit")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[50, 25, 10, 5])
    parser.add_argument("--direction", action="store_true", help="also use the blur-direction channels")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folds = kit_folds(KIT / "configs/folds_cv5.json") if args.split == "kit" else session_folds(
        KIT / "data/sem_fastgym_v1/volumes.csv")
    fold = folds[args.fold]
    inner_train, inner_val = inner_split(fold["train"], n_val=8, seed=0)
    grid = GRID_DIRECTION if args.direction else GRID
    inner_template = template_of(inner_train, tensors=args.direction)
    full_template = template_of(fold["train"], tensors=args.direction)
    settings = [dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())]
    out = {"fold": fold["name"], "train": fold["train"], "test": fold["test"], "inner_val": inner_val, "grid": grid, "direction": args.direction,
           "budgets": {}}
    started = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for budget in args.budgets:
            tried = []
            for kw in settings:
                r = evaluate(inner_template, inner_val, budget, kw, pool)
                tried.append({**kw, "success": r["success"], "left_area": r["left_area"], "mean_steps": r["mean_steps"]})
            best = max(tried, key=lambda t: t["success"])
            kw = {k: best[k] for k in grid}
            test = evaluate(full_template, fold["test"], budget, kw, pool)
            out["budgets"][str(budget)] = {"chosen": kw, "inner_success": best["success"], "test": test, "tried": tried}
            print(json.dumps({"fold": fold["name"], "budget": budget, "chosen": kw, "inner": best["success"],
                              **{k: test[k] for k in ("success", "wrong_stop", "left_area", "mean_steps")}}), flush=True)
    out["seconds"] = round(time.time() - started, 1)
    out["provenance"] = provenance.collect({"grid": grid, "direction": args.direction, "split": args.split, "fold": args.fold}, upstream={"kit": KIT})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
