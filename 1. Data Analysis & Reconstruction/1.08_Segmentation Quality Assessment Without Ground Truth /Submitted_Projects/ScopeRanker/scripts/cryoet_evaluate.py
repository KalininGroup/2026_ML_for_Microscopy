"""EVALUATION ONLY: compare GT-free cryoET scores with the 5 sample ground-truth volumes.
  python scripts/cryoet_evaluate.py data/cryoet/CryoET_Synaptic_Vesicle reports/cryoet_real/features.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/cryoet/CryoET_Synaptic_Vesicle")
fp = Path(sys.argv[2] if len(sys.argv) > 2 else "reports/cryoet_real/features.csv")
F = pd.read_csv(fp)
rows = []
for g in sorted((root / "sample_groundtruth").glob("*_gt.tif*")):
    tomo = g.name.split("_gt")[0]
    gt = tifffile.imread(g) > 0
    for f in F[F.tomogram == tomo].file:
        m = tifffile.imread(root / "segmentations" / f) > 0
        rows.append({"tomogram": tomo, "file": f, "true_dice": 2 * (m & gt).sum() / (m.sum() + gt.sum())})
T = pd.DataFrame(rows)
T.to_csv(fp.parent / "true_dice_sample_gt.csv", index=False)
df = F.merge(T, on=["tomogram", "file"])
feats = [c for c in F.columns if c not in ("tomogram", "variant", "file")]
Z = df.groupby("tomogram")[feats].transform(lambda c: (c - c.mean()) / (c.std() + 1e-12)).fillna(0)


def evaluate(score):
    d = df.assign(_s=np.asarray(score))
    rho = [spearmanr(g._s, g.true_dice)[0] for _, g in d.groupby("tomogram")]
    top = d.loc[d.groupby("tomogram")._s.idxmax()]
    best = d.groupby("tomogram").true_dice.max()
    return {"mean_spearman": float(np.nanmean(rho)), "min_spearman": float(np.nanmin(rho)),
            "top1_is_best": float((top.true_dice.values >= best.loc[top.tomogram].values - 1e-9).mean()),
            "mean_regret_dice": float((best.loc[top.tomogram].values - top.true_dice.values).mean())}


out = []
for c in feats:
    a, b = evaluate(Z[c]), evaluate(-Z[c])
    e, s = (a, "+") if a["mean_spearman"] >= b["mean_spearman"] else (b, "-")
    out.append({"method": f"single feature {s}{c} (descriptive)", **e})
COMBOS = {
    "consensus": {"consensus_dice": 1},
    "consensus + noise penalty": {"consensus_dice": 1, "noise_voxel_share": -1},
    "consensus + noise + size penalty": {"consensus_dice": 1, "noise_voxel_share": -1, "abs_log_size_ratio": -1},
    "consensus + pairwise + noise": {"consensus_dice": 1, "mean_pairwise_dice": 1, "noise_voxel_share": -1},
}
for name, w in COMBOS.items():
    out.append({"method": f"fixed combination: {name}", **evaluate(sum(v * Z[k] for k, v in w.items()))})
# leave-one-tomogram-out ridge on a small feature set (only 5 tomograms: treat as indicative)
small = ["consensus_dice", "mean_pairwise_dice", "noise_voxel_share", "abs_log_size_ratio", "log_size_ratio",
         "solo_fp_share", "solo_fn_share", "inside_vs_shell"]
pred = pd.Series(np.nan, index=df.index)
yc = df.true_dice - df.groupby("tomogram").true_dice.transform("mean")
for t in df.tomogram.unique():
    tr = df.tomogram != t
    pred[~tr] = Ridge(alpha=3.0).fit(Z.loc[tr, small], yc[tr]).predict(Z.loc[~tr, small])
out.append({"method": "ridge on 8 features (leave-one-tomogram-out)", **evaluate(pred)})
rng = np.random.default_rng(0)
r = [evaluate(rng.random(len(df))) for _ in range(200)]
out.append({"method": "random (200 seeds, mean)", **{k: float(np.mean([x[k] for x in r])) for k in r[0]}})
res = pd.DataFrame(out).sort_values("mean_spearman", ascending=False)
res.to_csv(fp.parent / "evaluation.csv", index=False)
pd.set_option("display.width", 220, "display.max_colwidth", 70, "display.max_rows", 100)
print(f"{df.tomogram.nunique()} tomograms with GT, {len(df)} predictions; true Dice range "
      f"{df.true_dice.min():.3f}-{df.true_dice.max():.3f}")
print(res.round(3).to_string(index=False))
