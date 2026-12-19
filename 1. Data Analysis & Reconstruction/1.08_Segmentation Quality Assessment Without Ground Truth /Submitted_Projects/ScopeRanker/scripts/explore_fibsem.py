"""Inspect the real FIB-SEM challenge files (no scoring). Prints shapes, dtypes, label values and,
using key.csv (EVALUATION ONLY), how each model's labels compare with the proofread label.
  python scripts/explore_fibsem.py data/fibsem
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/fibsem")
data = pd.read_csv(root / "data.csv")
key = pd.read_csv(root / "key.csv").set_index("image_id")
base = root if (root / "data" / "hackathon").exists() else root / "data"
print("base", base, "rows", len(data))

shapes, dtypes, vals = {}, {}, {}
rows = []
for r in data.itertuples():
    img = tifffile.imread(base / r.image)
    shapes[img.shape] = shapes.get(img.shape, 0) + 1
    dtypes[str(img.dtype)] = dtypes.get(str(img.dtype), 0) + 1
    labs = {L: tifffile.imread(base / getattr(r, f"label_{L}")) for L in "ABCD"}
    for L, a in labs.items():
        k = (a.shape, str(a.dtype), tuple(np.unique(a).tolist()))
        vals[k] = vals.get(k, 0) + 1
    who = key.loc[r.image_id]
    pl = next(L for L in "ABCD" if who[L] == "proofread")
    gt = labs[pl]
    for L, a in labs.items():
        d = {"image_id": r.image_id, "batch": r.image.split("/")[2], "letter": L, "source": who[L],
             "identical_to_proofread": bool((a == gt).all()), "pixel_acc": float((a == gt).mean())}
        for c in range(1, 5):
            den = (a == c).sum() + (gt == c).sum()
            d[f"dice{c}"] = 2 * ((a == c) & (gt == c)).sum() / den if den else np.nan
            d[f"frac{c}"] = float((a == c).mean())
        rows.append(d)

print("image shapes", shapes, "dtypes", dtypes)
print("label (shape, dtype, values) combos:")
for k, n in sorted(vals.items(), key=lambda t: -t[1])[:15]:
    print("  ", n, k)
df = pd.DataFrame(rows)
df["mdice"] = df[[f"dice{c}" for c in range(1, 5)]].mean(axis=1)
pd.set_option("display.width", 200)
print(df.groupby("source")[["pixel_acc", "mdice", "dice1", "dice2", "dice3", "dice4",
                            "frac1", "frac2", "frac3", "frac4", "identical_to_proofread"]].mean().round(3))
print("letter of proofread:", df[df.source == "proofread"].letter.value_counts().to_dict())
print("per batch n:", df[df.source == "proofread"].batch.value_counts().sort_index().to_dict())
m = df[df.source != "proofread"]
print("model mdice quantiles:\n", m.groupby("source").mdice.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack().round(3))
best = m.loc[m.groupby("image_id").mdice.idxmax()].source.value_counts().to_dict()
print("which model is closest to proofread per image:", best)
out = Path("reports/fibsem_real"); out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "exploration_vs_proofread.csv", index=False)
