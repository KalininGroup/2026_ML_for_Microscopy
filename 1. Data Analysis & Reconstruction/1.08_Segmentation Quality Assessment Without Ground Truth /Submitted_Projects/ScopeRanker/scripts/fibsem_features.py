"""Compute ground-truth-free features for every FIB-SEM label (reads data.csv only, never key.csv).
  python scripts/fibsem_features.py data/fibsem reports/fibsem_real/features.csv
"""
import sys, time
from pathlib import Path
sys.path.insert(0, ".")
import pandas as pd
import tifffile
from joblib import Parallel, delayed
from src.quality_metrics.multiclass import candidate_features


def one(base, r):
    img = tifffile.imread(base / r["image"])
    labs = {L: tifffile.imread(base / r[f"label_{L}"]) for L in "ABCD" if isinstance(r.get(f"label_{L}"), str)}
    rows = candidate_features(img, labs)
    for x in rows:
        x.update(image_id=r["image_id"], file=r[f"label_{x['variant']}"], batch=r["image"].split("/")[2])
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/fibsem")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "reports/fibsem_real/features.csv")
    data = pd.read_csv(root / "data.csv")
    base = root if (root / "data" / "hackathon").exists() else root / "data"
    t = time.time()
    res = Parallel(n_jobs=3, verbose=5)(delayed(one)(base, r) for r in data.to_dict("records"))
    df = pd.DataFrame([x for rows in res for x in rows])
    first = ["image_id", "variant", "file", "batch"]
    df = df[first + [c for c in df.columns if c not in first]]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} rows, {df.shape[1] - 4} features -> {out}  ({time.time() - t:.0f} s)")
