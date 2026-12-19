"""Judge rankings against the ground truth: per GT volume, Spearman rho and top-1, by Dice and by object F1.

The ground-truth volumes are cryo-ET 008, 020, 024, 030, 042 and placenta WL011, WL019, so every number
here rests on 8-10 predictions of one volume. Look at the per-volume table, not only the means.

Use it as a last check, not to choose or tune features. Every look at these numbers followed by a change
fits the method to 7 volumes whose predictions are damaged copies of their ground truth, and the cryo-ET
ground truth itself leaves out real vesicles. Choose features from the image and from checks without the
ground truth (how a score reacts to known damage, how it behaves on the volumes without ground truth).

What is ranked (higher score = better):
- `--features FILE` (default): every feature column of compute_features.py is one method. Its direction comes
  from the parquet metadata (`hack_direction`); a feature with direction -1 is negated before ranking.
- `--scores FILE`: a scores table following CONTRACTS.md (`dataset, volume, pred_id, method, score`).

Yardsticks, computed once and cached in `results/<user>/eval/gt_metrics.parquet` (`--refresh` to redo):
- `dice`: voxel Dice with the GT, on the foreground (both datasets).
- `dice_bg`: Dice on the background (placenta only). Tissue fills about 85% of a placenta volume, so tissue
  Dice is high for almost any mask; background Dice spreads the predictions out more. sam's notebooks use it.
- `obj_f1`: object F1 (cryo-ET only). Objects are 26-connected components of at least 500 voxels; a GT object
  and a predicted object match when their IoU is above 0.5. As in notebooks/max/04d_object_level.py.
  Not computed for placenta, where the tissue is one large connected object.

Per method, volume and yardstick:
- `rho`: Spearman rho between score and yardstick.
- `top1`: True if the prediction ranked first (ties broken by pred_id, as in write_ranking_csv.py) is the
  best by the yardstick (ties in the yardstick count as correct).
- `regret`: best yardstick value minus that of the pick (0 when top1 is True).

Writes `results/<user>/eval/eval_<input stem>.csv` and prints a summary.

Usage:
    uv run python scripts/evaluate.py
    uv run python scripts/evaluate.py --features results/max/features/features_subset.parquet
    uv run python scripts/evaluate.py --scores results/max/scores.parquet
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import ndimage as ndi
from scipy.stats import spearmanr

from hack.common import paths
from hack.common.io import dice
from hack.common.roi import DATASETS, gt_rois, load_roi

KEYS = ["dataset", "volume", "pred_id"]
NOT_FEATURES = {"file", "dup_of"}
MIN_OBJ = 500
CONN = np.ones((3, 3, 3), bool)
warnings.filterwarnings("ignore", message="An input array is constant")


# ---------- yardsticks ----------

def objects(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """26-connected components of at least MIN_OBJ voxels: (labels, sizes with sizes[0] = 0)."""
    lab, n = ndi.label(mask, CONN)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= MIN_OBJ
    keep[0] = False
    new = np.zeros(n + 1, np.int32)
    new[keep] = np.arange(1, keep.sum() + 1)
    return new[lab], np.concatenate([[0], sizes[keep]])


def object_f1(a: tuple, b: tuple) -> float:
    """Object F1 at IoU > 0.5 between two labelled masks (symmetric; IoU > 0.5 makes matches unique)."""
    (la, sa), (lb, sb) = a, b
    na, nb = len(sa) - 1, len(sb) - 1
    if na + nb == 0:
        return 1.0
    both = (la > 0) & (lb > 0)
    key = la[both].astype(np.int64) * (nb + 1) + lb[both]
    u, c = np.unique(key, return_counts=True)
    ia, ib = u // (nb + 1), u % (nb + 1)
    tp = int((c / (sa[ia] + sb[ib] - c) > 0.5).sum())
    return 2 * tp / (na + nb)


def gt_metrics(refresh: bool = False) -> pd.DataFrame:
    cache = paths.results("eval", "gt_metrics.parquet")
    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        if {"dice", "dice_bg", "obj_f1"} <= set(df.columns):
            return df
        print("ground-truth cache is from an older version: recomputing")
    rows = []
    for dataset in sorted(DATASETS):
        for v in gt_rois(dataset):
            roi = load_roi(dataset, v)
            gt = roi.gt()
            g_obj = objects(gt) if dataset == "cryoet" else None
            for pid, mask in roi.predictions():
                rows.append({
                    "dataset": dataset, "volume": v, "pred_id": pid,
                    "dice": dice(gt, mask),
                    "dice_bg": dice(~gt, ~mask) if dataset == "placenta" else np.nan,
                    "obj_f1": object_f1(g_obj, objects(mask)) if g_obj is not None else np.nan,
                })
            print(f"ground truth {dataset} {v}: done", flush=True)
            del gt
    df = pd.DataFrame(rows)
    df.to_parquet(cache, index=False)
    return df


# ---------- what is ranked ----------

def scores_from_features(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    meta = pq.read_schema(path).metadata or {}
    direction = json.loads(meta.get(b"hack_direction", b"{}"))
    feats = [c for c in df.columns if c not in set(KEYS) | NOT_FEATURES and pd.api.types.is_numeric_dtype(df[c])]
    missing = [f for f in feats if f not in direction]
    if missing:
        print(f"warning: no direction for {missing}, taken as higher is better")
    long = df.melt(id_vars=KEYS, value_vars=feats, var_name="method", value_name="score")
    long["score"] *= long["method"].map(lambda m: direction.get(m, 1))
    return long


def scores_from_contract(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = (set(KEYS) | {"method", "score"}) - set(df.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)} (see CONTRACTS.md)")
    return df[KEYS + ["method", "score"]]


# ---------- evaluation ----------

def evaluate(scores: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    df = scores.merge(truth, on=KEYS, how="inner")
    rows = []
    for (method, dataset, volume), g in df.groupby(["method", "dataset", "volume"], sort=True):
        g = g.sort_values(["score", "pred_id"], ascending=[False, True], kind="stable")
        n_truth = len(truth[(truth["dataset"] == dataset) & (truth["volume"] == volume)])
        if len(g) < n_truth:
            print(f"warning: {method} {volume}: {len(g)} of {n_truth} predictions scored")
        for metric in ("dice", "dice_bg", "obj_f1"):
            y = g[metric]
            if y.isna().all():
                continue
            if g["score"].isna().any():
                rho, top1, regret = np.nan, np.nan, np.nan
            else:
                rho = spearmanr(g["score"], y).statistic
                best, pick = y.max(), y.iloc[0]
                top1, regret = bool(pick >= best - 1e-12), float(best - pick)
            rows.append({"method": method, "dataset": dataset, "volume": volume, "metric": metric,
                         "n": len(g), "rho": rho, "top1": top1, "regret": regret})
    return pd.DataFrame(rows)


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    return (
        res.groupby(["dataset", "metric", "method"])
        .agg(mean_rho=("rho", "mean"), min_rho=("rho", "min"),
             top1=("top1", lambda s: f"{int(s.sum())}/{s.notna().sum()}"),
             mean_regret=("regret", "mean"))
        .reset_index()
        .sort_values(["dataset", "metric", "mean_rho"], ascending=[True, True, False])
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--features", type=Path, help="default: results/<user>/features/features.parquet")
    src.add_argument("--scores", type=Path, help="scores table following CONTRACTS.md")
    ap.add_argument("--refresh", action="store_true", help="recompute the ground-truth metrics")
    args = ap.parse_args()

    if args.scores:
        path, scores = args.scores, scores_from_contract(args.scores)
    else:
        path = args.features or paths.results("features", "features.parquet")
        if not path.exists():
            raise SystemExit(f"{path} not found: run scripts/compute_features.py first, or pass --features")
        scores = scores_from_features(path)

    res = evaluate(scores, gt_metrics(args.refresh))
    if res.empty:
        raise SystemExit("no scored prediction belongs to a ground-truth volume")
    out = paths.results("eval", f"eval_{path.stem}.csv")
    res.to_csv(out, index=False)

    with pd.option_context("display.width", 160, "display.max_rows", 500, "display.float_format", "{:.2f}".format):
        for (dataset, metric), g in res.groupby(["dataset", "metric"]):
            print(f"\n== {dataset}, judged by {metric}: rho per volume (* = top-1 correct)")
            cell = g.apply(lambda r: f"{r['rho']:+.2f}{'*' if r['top1'] == True else ' '}", axis=1)
            print(g.assign(cell=cell).pivot(index="method", columns="volume", values="cell").to_string())
        print("\n== summary")
        print(summarise(res).to_string(index=False))
    print(f"\nper-volume table -> {out}")


if __name__ == "__main__":
    main()
