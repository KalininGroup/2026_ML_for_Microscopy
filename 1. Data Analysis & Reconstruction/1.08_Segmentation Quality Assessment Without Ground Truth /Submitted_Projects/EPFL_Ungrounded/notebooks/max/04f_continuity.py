# Exploratory prototype (not a results script): a z-continuity score for cryo-ET predictions, computed
# without ground truth, then judged against voxel Dice and object F1 (from 04d) on the 5 GT tomograms.
# Needs 04d to have run once with min_size 500. Run: uv run python notebooks/max/04f_continuity.py

"""Z-continuity: does each predicted structure continue into the neighbouring slices, as a vesicle must?

A vesicle label is an open ring about 16 slices tall, so a real piece of membrane in slice z has
foreground close by (within R voxels in x-y) in slice z-1 or z+1. Speckle and broken fragments do not.

Scores per prediction (no GT used):
- support_either: share of foreground voxels with foreground within R in slice z-1 OR z+1.
- support_both:   same, in slice z-1 AND z+1 (stricter: the voxel is inside a run, not at its end).
- obj_tall:       share of objects (>= MIN_SIZE voxels) spanning at least MIN_SLICES slices.
- profile_rough:  per object, mean |second difference| of the per-slice area, divided by the mean area;
                  averaged over objects. A vesicle's cross-section grows and shrinks smoothly. Lower is
                  better, so the score is its negative.
The GT gets the same scores, as a reference for what a careful annotation looks like.
"""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from hack.common import io, paths

R = 2  # x-y tolerance in voxels between neighbouring slices
MIN_SIZE = 500
MIN_SLICES = 8
OBJ = paths.results("design_space", f"object_level_min{MIN_SIZE}.parquet")
OUT = paths.results("design_space", "continuity.parquet")
warnings.filterwarnings("ignore", message="An input array is constant")
DISK = np.zeros((1, 2 * R + 1, 2 * R + 1), bool)
DISK[0] = np.hypot(*np.mgrid[-R:R + 1, -R:R + 1]) <= R


def continuity(mask):
    near = ndi.binary_dilation(mask, DISK)  # x-y tolerance, slice by slice
    below = np.zeros_like(mask)
    above = np.zeros_like(mask)
    below[1:] = near[:-1]
    above[:-1] = near[1:]
    fg = mask.sum()
    out = {"support_either": (mask & (below | above)).sum() / fg,
           "support_both": (mask & below & above).sum() / fg}
    lab, n = ndi.label(mask, np.ones((3, 3, 3), bool))
    sizes = np.bincount(lab.ravel())
    tall, rough = [], []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None or sizes[i] < MIN_SIZE:
            continue
        area = (lab[sl] == i).sum(axis=(1, 2)).astype(float)
        tall.append(len(area) >= MIN_SLICES)
        if len(area) >= 3:
            rough.append(np.abs(np.diff(area, 2)).mean() / area.mean())
    out["obj_tall"] = float(np.mean(tall)) if tall else np.nan
    out["neg_profile_rough"] = -float(np.mean(rough)) if rough else np.nan
    return out


def rho(a, b):
    return spearmanr(a, b).statistic if len(a) > 2 else np.nan


obj = pd.read_parquet(OBJ)[["volume", "pred_id", "kind", "dice", "obj_f1", "agreement"]]
root = paths.cryoet_root()
preds = io.group_predictions(root / "segmentations")
rows = []
jobs = [(v, i) for v in sorted(obj.volume.unique()) for i in [None] + sorted(obj[obj.volume == v].pred_id)]
for k, (v, pid) in enumerate(jobs, 1):
    print(f"[{k}/{len(jobs)}] {v} {'GT' if pid is None else f'pred {pid}'}", file=sys.stderr, flush=True)
    if pid is None:
        path = next((root / "sample_groundtruth").glob(f"{v}_gt.tif*"))
    else:
        path = next(p for p in preds[v] if io.pred_id(p) == pid)
    rows.append({"volume": v, "pred_id": -1 if pid is None else pid, **continuity(np.asarray(io.read_tiff(path)) > 0)})
cont = pd.DataFrame(rows)
cont.to_parquet(OUT)
tab = obj.merge(cont, on=["volume", "pred_id"])
gt = cont[cont.pred_id == -1].set_index("volume")

pd.set_option("display.width", 220)
scores = ["support_either", "support_both", "obj_tall", "neg_profile_rough"]
print("\n== Per prediction (sorted by Dice within each tomogram); GT row first ==")
show = pd.concat([gt.reset_index().assign(kind="GT"), tab]).sort_values(["volume", "pred_id"])
print(show[["volume", "pred_id", "kind", "dice", "obj_f1", *scores]].round(3).to_string(index=False))
print("\n== Mean by kind of prediction ==")
print(pd.concat([tab, gt.reset_index().assign(kind="GT")]).groupby("kind")[scores].mean().round(3).to_string())
for target in ("dice", "obj_f1"):
    out = []
    for v, s in tab.groupby("volume"):
        g = s[s.dice > 0.85]
        for m in scores + ["agreement"]:
            out.append({"volume": v, "score": m, "rho_all": rho(s[m], s[target]), "rho_good": rho(g[m], g[target]),
                        "top_is_best": s.loc[s[m].idxmax(), target] == s[target].max()})
    r = pd.DataFrame(out)
    t = r.pivot_table(index="score", columns="volume", values="rho_good").round(2)
    t["mean rho, all preds"] = r.groupby("score").rho_all.mean().round(2)
    t["top is best (of 5)"] = r.groupby("score").top_is_best.sum()
    print(f"\n== Against {target}: rho among the good (Dice>0.85) per tomogram | mean rho over all | top pick ==")
    print(t.to_string())
