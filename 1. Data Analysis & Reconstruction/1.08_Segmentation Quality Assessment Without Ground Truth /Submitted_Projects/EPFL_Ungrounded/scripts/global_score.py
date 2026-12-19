"""One global score per prediction: the geometric mean of its features, all with the same weight.

Cryo-ET has four features. Placenta has one, the edge score, so its global score is the edge score itself.

There is nothing to fit, so no ground truth is involved. The score depends on one image and one prediction only.
A low value in any single feature pulls the score down.

Reads `results/<user>/global_score/<dataset>_features.parquet` and writes `scores.parquet` next to it (CONTRACTS.md,
method `geomean`), and `placenta_texture_warnings.csv`: predictions whose tissue is no more textured than their
background. The warning does not change the score. Judge the scores, and write the ranking, with:
    uv run python scripts/evaluate.py --scores results/<user>/global_score/scores.parquet
    uv run python scripts/write_ranking_csv.py results/<user>/global_score/scores.parquet --method geomean

Usage:
    uv run python scripts/global_score.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hack.common import paths
from hack.features import cryoet_wall, placenta_image

FEATURES = {"cryoet": cryoet_wall.FEATURES, "placenta": placenta_image.FEATURES}  # every feature is positive and higher is better
FLOOR = 0.01  # lowest value a feature can take, also used when it could not be measured


def geometric_mean(features: pd.DataFrame) -> pd.Series:
    return np.exp(np.log(features.fillna(FLOOR).clip(lower=FLOOR)).mean(axis=1))


def main() -> None:
    parts = []
    for dataset, names in FEATURES.items():
        df = pd.read_parquet(paths.results("global_score", f"{dataset}_features.parquet"))
        d = df[["dataset", "volume", "pred_id"]].assign(method="geomean", score=geometric_mean(df[names]))
        d = d.sort_values(["volume", "score", "pred_id"], ascending=[True, False, True])
        parts.append(d.assign(rank=d.groupby("volume").cumcount() + 1))
        print(f"{dataset}: {len(d)} predictions in {d['volume'].nunique()} volumes, "
              f"{int(df[names].isna().any(axis=1).sum())} with a missing feature")
        if dataset == "placenta":
            warn = df[~(df["texture_ratio"] > placenta_image.TEXTURE_WARNING)]
            warn[["volume", "pred_id", "texture_ratio"]].to_csv(
                paths.results("global_score", "placenta_texture_warnings.csv"), index=False)
            print(f"  texture warning: {len(warn)} predictions in {warn['volume'].nunique()} volumes")
    out = paths.results("global_score", "scores.parquet")
    pd.concat(parts).to_parquet(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
