"""Summarize paired trials. A pre-onset signal is not a detection."""
from collections import defaultdict
from pathlib import Path
import csv
import sys

import numpy as np


def summarize(path):
    groups = defaultdict(lambda: defaultdict(dict))
    with path.open() as f:
        for row in csv.DictReader(f):
            group = groups[row["condition"]][row["method"]]
            seed = int(row["seed"])
            if seed in group:
                raise ValueError("Duplicate seed within condition and method")
            group[seed] = row

    print("Hits start at onset. Early = strictly before the final ramp level. Lag = median calls from onset on hits.")
    print("Condition   Method        n   hit early  FP  stop  lag  refs  extra sites   RMSE    paired Δ ± SE   triggers")
    for condition, methods in groups.items():
        fixed = methods["fixed"]
        for method, group in methods.items():
            if group.keys() != fixed.keys():
                raise ValueError("Unpaired seeds")
            def vec(field):
                return np.array([float(r[field] or 0) for r in group.values()])
            lag = vec("warning") - vec("onset")
            hit = (vec("onset") > 0) & (lag >= 0)
            early = hit & (lag < vec("ramp") - 1)
            fp = (vec("warning") > 0) & ~hit
            delay = f"{np.median(lag[hit]):.1f}" if hit.any() else "-"
            diff = vec("relative_rmse") - [float(fixed[i]["relative_rmse"]) for i in group]
            se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
            print(f"{condition:11} {method:10} {len(group):4} {hit.sum():5} {early.sum():5} {fp.sum():3} "
                  f"{(vec('stop')>0).sum():5} {delay:>4} {vec('refs').mean():5.2f} "
                  f"{vec('extra').mean():6.2f} {vec('unique').mean():5.2f} "
                  f"{vec('relative_rmse').mean():6.3f} {diff.mean():+7.3f} ± {se:.3f} "
                  f"{int(vec('residual_checks').sum()):6}")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results/drift.csv")
