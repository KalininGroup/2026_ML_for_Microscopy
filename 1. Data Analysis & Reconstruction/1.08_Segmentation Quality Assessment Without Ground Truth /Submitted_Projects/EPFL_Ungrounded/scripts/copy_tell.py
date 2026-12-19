"""Is an image change a tell? Held-out combiner scores per image change, on v1 and v2 copies (T031).

In the v1 copies (T015) every varied image had target 1, and blurred FIB-SEM copies scored 0.23 above their
originals (T013): the combiner had learned "blurred means good", a trace of how the copies were made. v2 scores the
bad copies on the same mix of image versions as the good ones, so the gap should be about 0.

Folds are held out by `group` (as `combine_checks.group_cv`); the combiner is `combine.fit` with its default settings.
Per table and image change, on the held-out rows:
- `good_gap`: mean over image-nuisance copies of (copy score - score of the same prediction's original). Near 0 is
  right; positive means the change itself raises the score;
- `good_mean`, `bad_mean`: mean score of the target-1 and target-0 rows scored on images with that change (v1: bad
  rows are all on the original image);
- `n_good`, `n_bad`.
Uses only the copies: no GT, no key.

Writes `$RESULTS_DIR/<user>/training/<dataset>_tell.csv`.

Usage:
    uv run python scripts/copy_tell.py --dataset fibsem                     # v1 and v2
    uv run python scripts/copy_tell.py --dataset fibsem --table copies_v2
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from hack.common import combine, paths
from hack.common.combine_checks import pair_accuracy

KEYS = ["volume", "pred_id"]


def held_out_scores(copies: pd.DataFrame, n_folds: int = 5) -> np.ndarray:
    score = np.full(len(copies), np.nan)
    for tr, te in GroupKFold(n_splits=min(n_folds, copies["group"].nunique())).split(copies, groups=copies["group"]):
        score[te] = combine.fit(copies.iloc[tr]).score(copies.iloc[te])
    return score


def tell(copies: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    d = copies.assign(_s=score)
    if "image_change" not in d:  # v1: the varied image's kind is in `damage` of the nuisance rows
        d["image_change"] = np.where(d.copy_kind == "image_nuisance", d.damage, "none")
    orig = d[d.copy_kind == "original"].groupby(KEYS)["_s"].first().rename("_o")
    nui = d[d.copy_kind == "image_nuisance"].join(orig, on=KEYS, how="inner")
    out = pd.DataFrame({
        "good_gap": (nui["_s"] - nui["_o"]).groupby(nui.image_change).mean(),
        "good_mean": d[d.target == 1].groupby("image_change")["_s"].mean(),
        "bad_mean": d[d.target == 0].groupby("image_change")["_s"].mean(),
        "n_good": d[d.target == 1].groupby("image_change").size(),
        "n_bad": d[d.target == 0].groupby("image_change").size(),
    })
    return out.rename_axis("image_change").reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["cryoet", "fibsem", "placenta"])
    ap.add_argument("--table", action="append", help="copies (v1) and/or copies_v2; default both")
    args = ap.parse_args()

    parts = []
    for table in args.table or ["copies", "copies_v2"]:
        path = paths.results("training", f"{args.dataset}_{table}.parquet")
        if not path.exists():
            print(f"{path} missing, skipped")
            continue
        copies = pd.read_parquet(path)
        score = held_out_scores(copies)
        t = tell(copies, score).assign(table=table)
        print(f"\n{args.dataset} {table}: {len(copies)} rows, held-out pair accuracy {pair_accuracy(copies, score):.3f}")
        print(t.drop(columns="table").round(3).to_string(index=False))
        parts.append(t)
    if parts:
        out = paths.results("training", f"{args.dataset}_tell.csv")
        pd.concat(parts, ignore_index=True).to_csv(out, index=False)
        print(f"\n-> {out}")


if __name__ == "__main__":
    main()
