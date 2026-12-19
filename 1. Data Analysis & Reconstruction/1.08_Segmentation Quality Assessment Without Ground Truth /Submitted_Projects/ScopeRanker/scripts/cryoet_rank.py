"""Rank the cryoET predictions of every tomogram, best -> worst (challenge CSV: single 'file' column).
Scores use ground-truth-free features only. The eight feature weights are calibrated (ridge regression)
on the 5 tomograms whose sample ground truth the organisers provide; see scripts/cryoet_evaluate.py for
the leave-one-tomogram-out check of that calibration.
  python scripts/cryoet_rank.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

FEATS = ["consensus_dice", "mean_pairwise_dice", "noise_voxel_share", "abs_log_size_ratio", "log_size_ratio",
         "solo_fp_share", "solo_fn_share", "inside_vs_shell"]
rep = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/cryoet_real")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "outputs/cryoet")
F = pd.read_csv(rep / "features.csv")
T = pd.read_csv(rep / "true_dice_sample_gt.csv")          # written by cryoet_evaluate.py (5 tomograms)
Z = F.groupby("tomogram")[FEATS].transform(lambda c: (c - c.mean()) / (c.std() + 1e-12)).fillna(0)
cal = F[["tomogram", "file"]].merge(T, on=["tomogram", "file"], how="left")
m = cal.true_dice.notna().to_numpy()
y = cal.true_dice[m] - cal[m].groupby("tomogram").true_dice.transform("mean")
model = Ridge(alpha=3.0).fit(Z[m], y)
F["score"] = model.predict(Z)
F["calibration_tomogram"] = m
g = F.groupby("tomogram", sort=False)
F["rank"] = g.score.rank(ascending=False, method="first").astype(int)
top2 = g.score.apply(lambda s: np.sort(s.to_numpy())[::-1][:2])
F["margin"] = F.tomogram.map(top2.apply(lambda a: float(a[0] - a[1])))
per = F.groupby("tomogram").agg(margin=("margin", "first"), mean_pairwise_dice=("mean_pairwise_dice", "mean"))
per["review_priority"] = (100 * (0.6 * (-per.margin).rank(pct=True) + 0.4 * (-per.mean_pairwise_dice).rank(pct=True))).round(1)
out.mkdir(parents=True, exist_ok=True)
F = F.sort_values(["tomogram", "rank"])
F[["file"]].to_csv(out / "ranking.csv", index=False)
F.to_csv(out / "scores_detailed.csv", index=False)
per.sort_values("review_priority", ascending=False).to_csv(out / "review_priority.csv")
pd.Series(dict(zip(FEATS, model.coef_.round(5)))).to_csv(out / "ridge_weights.csv", header=["weight"])
print(f"{F.tomogram.nunique()} tomograms, {len(F)} predictions ranked -> {out}/ranking.csv")
print(pd.Series(dict(zip(FEATS, model.coef_.round(4)))).to_string())
