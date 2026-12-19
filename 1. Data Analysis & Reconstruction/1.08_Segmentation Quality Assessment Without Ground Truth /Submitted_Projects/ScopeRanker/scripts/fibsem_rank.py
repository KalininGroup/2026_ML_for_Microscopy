"""Rank the candidate labels of every FIB-SEM image (best -> worst) without ground truth.

Calibration (uses key.csv of the labelled set, which the organisers provide for this purpose):
  python scripts/fibsem_rank.py --calibrate
      fits the ranker on reports/fibsem_real/features.csv + data/fibsem/key.csv, saves
      models/fibsem_ranker.joblib, and writes outputs/fibsem/ with out-of-batch (cross-validated)
      scores for the labelled images, so the numbers shown are not from a model that saw the answer.

Inference on new images (no key needed or read):
  python scripts/fibsem_rank.py --data-root path/to/new_set --out outputs/fibsem_test
      expects the same layout: <root>/data.csv with image_id,image,label_A..label_D
"""
import argparse, sys, json
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import joblib
from src.ranking.learned import fit_ranker, score_ranker, FEATURE_SETS

FEATURE_SET, KIND = "all", "boosting"
META = ("image_id", "variant", "file", "batch")


def finalise(df, score):
    """Per-image confidence share, rank, margin and review priority from raw ranker scores."""
    d = df.copy()
    d["raw_score"] = np.asarray(score)
    g = d.groupby("image_id", sort=False)
    d["confidence"] = d.raw_score / g.raw_score.transform("sum").clip(lower=1e-12)
    d["rank"] = g.raw_score.rank(ascending=False, method="first").astype(int)
    top2 = g.confidence.apply(lambda s: np.sort(s.to_numpy())[::-1][:2])
    margin = top2.apply(lambda a: float(a[0] - a[1]) if len(a) > 1 else 1.0)
    d["margin"] = d.image_id.map(margin)
    dis = g.mean_disagree.transform("mean") if "mean_disagree" in d else 0.0
    d["image_disagreement"] = dis
    pct = lambda s: s.rank(pct=True)
    per = d.drop_duplicates("image_id").set_index("image_id")
    pri = 100 * (0.7 * pct(-per.margin) + 0.3 * pct(per.image_disagreement))
    d["review_priority"] = d.image_id.map(pri).round(1)
    return d


def write(d, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    d = d.sort_values(["image_id", "rank"], kind="stable")
    d[["file"]].to_csv(out / "ranking.csv", index=False)           # challenge format: 'file' column only
    d.to_csv(out / "scores_detailed.csv", index=False)
    pri = d.drop_duplicates("image_id")[["image_id", "margin", "image_disagreement", "review_priority"]]
    pri.sort_values("review_priority", ascending=False).to_csv(out / "review_priority.csv", index=False)
    print(f"wrote {out}/ranking.csv ({len(d)} rows), scores_detailed.csv, review_priority.csv")


ap = argparse.ArgumentParser()
ap.add_argument("--calibrate", action="store_true")
ap.add_argument("--features", default="reports/fibsem_real/features.csv")
ap.add_argument("--key", default="data/fibsem/key.csv")
ap.add_argument("--model", default="models/fibsem_ranker.joblib")
ap.add_argument("--data-root")
ap.add_argument("--out", default="outputs/fibsem")
a = ap.parse_args()

if a.calibrate:
    F = pd.read_csv(a.features)
    key = pd.read_csv(a.key).melt("image_id", var_name="variant", value_name="source")
    df = F.merge(key, on=["image_id", "variant"])
    y = (df.source == "proofread").astype(int)
    cols = [c for c in FEATURE_SETS[FEATURE_SET] if c in F.columns]
    cv = pd.Series(np.nan, index=df.index)
    for b in sorted(df.batch.unique()):
        tr = df.batch != b
        cv[~tr] = score_ranker(fit_ranker(df[tr], y[tr], cols, KIND), df[~tr])
    model = fit_ranker(df, y, cols, KIND)
    model["trained_on"] = {"n_images": int(df.image_id.nunique()), "feature_set": FEATURE_SET, "kind": KIND}
    Path(a.model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, a.model)
    res = finalise(df.drop(columns=["source"]), cv)
    res["score_type"] = "cross-validated (model never saw this image's batch)"
    write(res, a.out)
    top = res[res["rank"] == 1].merge(key, on=["image_id", "variant"])
    acc = float((top.source == "proofread").mean())
    json.dump({"top1_proofread_cv": acc, "n_images": int(len(top)), "chance": 0.25},
              open(Path(a.out) / "calibration_summary.json", "w"), indent=2)
    print(f"model saved to {a.model}; cross-validated top-1 = {acc:.3f} on {len(top)} images")
else:
    if not a.data_root:
        sys.exit("give --calibrate or --data-root")
    import tifffile
    from joblib import Parallel, delayed
    from scripts.fibsem_features import one
    root = Path(a.data_root)
    data = pd.read_csv(root / "data.csv")
    base = root if (root / "data" / "hackathon").exists() or not (root / "data").exists() else root / "data"
    rows = Parallel(n_jobs=3, verbose=5)(delayed(one)(base, r) for r in data.to_dict("records"))
    F = pd.DataFrame([x for rr in rows for x in rr])
    model = joblib.load(a.model)
    res = finalise(F, score_ranker(model, F))
    res["score_type"] = "final model"
    write(res, a.out)
