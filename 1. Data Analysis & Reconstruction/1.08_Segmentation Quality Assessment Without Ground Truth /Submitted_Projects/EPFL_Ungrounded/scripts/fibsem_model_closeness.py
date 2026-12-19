"""FIB-SEM, read after T033's single key check (post hoc, for the write-up; nothing is chosen from it).

Two questions about the misses of the key check:
1. How close is each model label to the proofread label? Share of pixels that differ, and the mean Dice over the
   classes present in the proofread label.
2. How often does a method pick the proofread label or `model_1` (the model label closest to it on average)? Chance is
   50%. Spread: 95% bootstrap over the look-alike groups, as in `fibsem_key_check.py`.

Reads `key.csv` (evaluation only) and `combiner/key_check/fibsem_key_check_picks.csv`; writes
`combiner/key_check/fibsem_model_closeness.csv` (one row per image).

Usage:
    uv run python scripts/fibsem_model_closeness.py --jobs 8
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from hack.common import paths
from hack.features import fibsem as F

MODELS = ["model_1", "model_2", "model_3"]


def closeness(image_id: str, key_row: pd.Series) -> dict:
    slot_of = {v: k for k, v in key_row.items()}
    proof = F.read_label(image_id, slot_of["proofread"])
    classes = [c for c in np.unique(proof) if c != 0]
    out = {"image_id": image_id}
    for m in MODELS:
        lab = F.read_label(image_id, slot_of[m])
        out[f"{m}_pct_diff"] = float((lab != proof).mean() * 100)
        dice = [2 * ((proof == c) & (lab == c)).sum() / max((proof == c).sum() + (lab == c).sum(), 1) for c in classes]
        out[f"{m}_dice"] = float(np.mean(dice))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    key = F.load_key()
    t = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(closeness)(i, key.loc[i]) for i in key.index))
    t = t.set_index("image_id")
    diff = t[[f"{m}_pct_diff" for m in MODELS]]
    t["closest_model"] = diff.idxmin(axis=1).str.replace("_pct_diff", "")
    print("mean % of pixels differing from proofread:", diff.mean().round(3).to_dict())
    print("mean class Dice with proofread:", t[[f"{m}_dice" for m in MODELS]].mean().round(4).to_dict())
    print("closest model per image:", t["closest_model"].value_counts().to_dict())

    kc = paths.results("combiner", "key_check")
    picks = pd.read_csv(kc / "fibsem_key_check_picks.csv").set_index("volume")
    groups = picks["group"]
    rng = np.random.default_rng(0)
    for method in ("d2_v1", "equal_rank_v1"):
        who = pd.Series([key.loc[i, picks.loc[i, method]] for i in picks.index], index=picks.index)
        t[f"{method}_picked"] = who
        top2 = who.isin(["proofread", "model_1"])
        ug = groups.unique()
        boots = [np.concatenate([top2[groups == g].to_numpy() for g in rng.choice(ug, len(ug))]).mean()
                 for _ in range(args.boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"{method}: picks {who.value_counts().to_dict()}; proofread or model_1 {top2.mean():.3f} "
              f"(95% over groups {lo:.3f}-{hi:.3f}, chance 0.5)")
    t.to_csv(kc / "fibsem_model_closeness.csv", float_format="%.5f")
    print("->", kc / "fibsem_model_closeness.csv")


if __name__ == "__main__":
    main()
