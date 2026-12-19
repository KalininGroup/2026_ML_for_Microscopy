"""EVALUATION ONLY (uses key.csv): how well do ground-truth-free features identify the proofread
FIB-SEM label and order the candidates by true quality?  Leave-one-batch-out cross-validation.
  python scripts/fibsem_evaluate.py reports/fibsem_real/features.csv data/fibsem
"""
import sys, json
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.ranking.learned import within_image_features, fit_ranker, score_ranker, FEATURE_SETS

feat_path = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/fibsem_real/features.csv")
root = Path(sys.argv[2] if len(sys.argv) > 2 else "data/fibsem")
out = feat_path.parent
F = pd.read_csv(feat_path)
key = pd.read_csv(root / "key.csv").melt("image_id", var_name="variant", value_name="source")
truth = pd.read_csv(out / "exploration_vs_proofread.csv").rename(columns={"letter": "variant"})
df = F.merge(key, on=["image_id", "variant"]).merge(truth[["image_id", "variant", "mdice", "pixel_acc"]],
                                                    on=["image_id", "variant"])
df["y"] = (df.source == "proofread").astype(int)
raw_cols = [c for c in F.columns if c not in ("image_id", "variant", "file", "batch")]


def metrics(d, score):
    d = d.assign(_s=np.asarray(score))
    top = d.loc[d.groupby("image_id")._s.idxmax()]
    rho = [spearmanr(g._s, g.mdice)[0] for _, g in d.groupby("image_id") if g._s.nunique() > 1]
    prf_rank = d.groupby("image_id").apply(
        lambda g: int((g._s > g._s[g.y == 1].iloc[0]).sum()) + 1, include_groups=False)
    return {"top1_proofread": float(top.y.mean()), "mean_rank_of_proofread": float(prf_rank.mean()),
            "mean_true_dice_of_top1": float(top.mdice.mean()), "spearman_vs_true_dice": float(np.nanmean(rho))}


rows = []
# 1) single features, descriptive (direction chosen on all data -> optimistic, shown for insight only)
Z = within_image_features(df, raw_cols)
for c in raw_cols:
    a, b = metrics(df, Z[c + "_z"]), metrics(df, -Z[c + "_z"])
    best, sign = (a, "+") if a["top1_proofread"] >= b["top1_proofread"] else (b, "-")
    rows.append({"method": f"single feature {sign}{c} (descriptive)", **best})

# 2) learned rankers, leave-one-batch-out
batches = sorted(df.batch.unique())
for name, cols in FEATURE_SETS.items():
    cols = [c for c in cols if c in raw_cols]
    for kind in ("logistic", "boosting"):
        s = pd.Series(np.nan, index=df.index)
        for b in batches:
            tr, te = df[df.batch != b], df[df.batch == b]
            model = fit_ranker(tr, tr.y, cols, kind)
            s.loc[te.index] = score_ranker(model, te)
        r = {"method": f"{kind} on '{name}' features (leave-one-batch-out)", **metrics(df, s)}
        per_batch = [metrics(df[df.batch == b], s[df.batch == b])["top1_proofread"] for b in batches]
        r["top1_min_batch"], r["top1_max_batch"] = min(per_batch), max(per_batch)
        rows.append(r)
        df[f"score_{name}_{kind}"] = s

rng = np.random.default_rng(0)
rnd = [metrics(df, rng.random(len(df))) for _ in range(50)]
rows.append({"method": "random (50 seeds, mean)", **{k: float(np.mean([x[k] for x in rnd])) for k in rnd[0]}})
res = pd.DataFrame(rows)
res.to_csv(out / "evaluation.csv", index=False)
df.to_csv(out / "features_with_cv_scores.csv", index=False)
pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 70)
print(res.sort_values("top1_proofread", ascending=False).round(3).to_string(index=False))
