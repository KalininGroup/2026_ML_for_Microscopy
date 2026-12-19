"""One offline run of the peak-template search with given settings (see semafas.offline).

Run from the repo root:
  python scripts/peak_search_offline.py --fold 0 --split inner --budgets 25 10 --sigma 0.3
``--split inner`` holds out 8 of the fold's training volumes (for choosing settings);
``--split test`` scores the fold's held-out volumes (final numbers only).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from semafas.offline import KIT, evaluate, template_of
from semafas.volumes import inner_split, kit_folds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, nargs="+", default=[0])
    parser.add_argument("--split", choices=["inner", "test"], default="inner")
    parser.add_argument("--budgets", type=int, nargs="+", default=[25])
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--sigma", type=float, default=0.3)
    parser.add_argument("--spread-below", type=float, default=0.0)
    parser.add_argument("--safe", type=float, default=0.9)
    parser.add_argument("--sigma-extra", type=float, default=0.0, help="> 0: also use the blur-direction channels")
    parser.add_argument("--no-certificate", action="store_true")
    parser.add_argument("--mean-only", action="store_true", help="one mean profile in place of one per volume")
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    folds = kit_folds(KIT / "configs/folds_cv5.json")
    kw = {"tau": args.tau, "sigma": args.sigma, "safe": args.safe, "certificate": not args.no_certificate,
          "spread_below": args.spread_below, "sigma_extra": args.sigma_extra}
    with ProcessPoolExecutor(args.workers) as pool:
        for f in args.fold:
            train, test = folds[f]["train"], folds[f]["test"]
            if args.split == "inner":
                train, test = inner_split(train, n_val=8, seed=0)
            template = template_of(train, args.mean_only, tensors=args.sigma_extra > 0)
            for budget in args.budgets:
                print(json.dumps({"fold": f, "split": args.split, **kw, "mean_only": args.mean_only,
                                  **evaluate(template, test, budget, kw, pool)}), flush=True)


if __name__ == "__main__":
    main()
