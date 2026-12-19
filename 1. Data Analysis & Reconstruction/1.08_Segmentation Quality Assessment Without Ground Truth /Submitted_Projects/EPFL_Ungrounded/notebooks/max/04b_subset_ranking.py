# Exploratory prototype (not a results script): ranking within the good predictions by subset
# consensus, iterative trimming and STAPLE, evaluated on the 7 GT volumes. Uses Dice to GT as the
# yardstick, which is itself questionable (see notes/max.md). Run: uv run python notebooks/max/04b_subset_ranking.py

"""Prototype: can subset consensus, iterative trimming or STAPLE rank predictions better than agreement?

Each voxel is summarised by its vote pattern (bit i = prediction i, last bit = GT), so every consensus
and every Dice is an exact weighted sum over at most 2^(n+1) patterns.
"""
import itertools
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from hack.common import io, paths

CACHE = paths.results("design_space", "vote_patterns.npz")


def dedup(pred_paths):
    drop = {p for g in io.find_duplicates(pred_paths) for p in g[1:]}
    return [p for p in pred_paths if p not in drop]


def patterns(gt_path, pred_paths):
    gt = np.asarray(io.read_tiff(gt_path)) > 0
    code = np.zeros(gt.shape, np.uint16)
    for i, p in enumerate(pred_paths):
        code |= (np.asarray(io.read_tiff(p)) > 0).astype(np.uint16) << i
    n = len(pred_paths)
    code |= gt.astype(np.uint16) << n
    return np.bincount(code.ravel(), minlength=2 ** (n + 1)), n


def load_all():
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return z["vols"].item()
    vols = {}
    for ds, root in [("cryo-ET", paths.cryoet_root()), ("placenta", paths.placenta_root())]:
        preds = io.group_predictions(root / "segmentations")
        for gt_path in sorted((root / "sample_groundtruth").glob("*_gt.tif*")):
            v = gt_path.name.split("_gt")[0]
            pp = dedup(preds[v])
            counts, n = patterns(gt_path, pp)
            vols[(ds, v)] = {"counts": counts, "n": n, "ids": [io.pred_id(p) for p in pp]}
            print("loaded", ds, v, n, file=sys.stderr)
    np.savez(CACHE, vols=np.array(vols, dtype=object))
    return vols


def dice(w, a, b):
    s = (w * a).sum() + (w * b).sum()
    return 2 * (w * (a & b)).sum() / s if s else 1.0


def vote(B, members, k_rule="majority"):
    """Consensus of the predictions in `members` (strict majority; for 2 members = intersection)."""
    m = list(members)
    return B[:, m].sum(1) > len(m) / 2


def staple(B, w, iters=50):
    """Binary STAPLE on weighted patterns. Returns soft truth W per pattern and (sens, spec) per prediction."""
    n = B.shape[1]
    p, q = np.full(n, 0.9), np.full(n, 0.99)
    prior = (w * B.mean(1)).sum() / w.sum()
    Bf = B.astype(float)
    for _ in range(iters):
        a = prior * np.prod(np.where(B, p, 1 - p), axis=1)
        b = (1 - prior) * np.prod(np.where(B, 1 - q, q), axis=1)
        W = a / (a + b)
        p = (w[:, None] * W[:, None] * Bf).sum(0) / (w * W).sum()
        q = (w[:, None] * (1 - W)[:, None] * (1 - Bf)).sum(0) / (w * (1 - W)).sum()
    return W, p, q


def methods(counts, n):
    codes = np.arange(len(counts))
    keep = counts > 0
    w, codes = counts[keep].astype(float), codes[keep]
    B = ((codes[:, None] >> np.arange(n)) & 1).astype(bool)
    g = ((codes >> n) & 1).astype(bool)
    allm = range(n)
    out = {"dice_gt": [dice(w, B[:, i], g) for i in allm]}
    # 1. mean pairwise agreement (current baseline)
    out["agreement"] = [np.mean([dice(w, B[:, i], B[:, j]) for j in allm if j != i]) for i in allm]
    # 2. Dice to the majority vote of all
    V = vote(B, allm)
    out["dice_to_vote"] = [dice(w, B[:, i], V) for i in allm]
    # 3. negative feedback: drop the worst against the vote of the remaining, until half remain
    S = list(allm)
    while len(S) > max(2, (n + 1) // 2):
        Vs = vote(B, S)
        S.remove(min(S, key=lambda i: dice(w, B[:, i], Vs)))
    Vs = vote(B, S)
    out["trimmed_vote"] = [dice(w, B[:, i], Vs) for i in allm]
    # 4. subset contribution, all subsets of size k: does including i improve the subset consensus?
    for k in (2, 4):
        withs, withouts = [[] for _ in allm], [[] for _ in allm]
        orac_w, orac_wo = [[] for _ in allm], [[] for _ in allm]
        for S in itertools.combinations(allm, k):
            Vs = vote(B, S)
            rest = [j for j in allm if j not in S]
            j_free = dice(w, Vs, vote(B, rest)) if rest else np.nan  # GT-free: does the rest agree with it?
            j_orac = dice(w, Vs, g)  # oracle, diagnosis only
            for i in allm:
                (withs if i in S else withouts)[i].append(j_free)
                (orac_w if i in S else orac_wo)[i].append(j_orac)
        out[f"subset{k}_free"] = [np.mean(withs[i]) - np.mean(withouts[i]) for i in allm]
        out[f"subset{k}_oracle"] = [np.mean(orac_w[i]) - np.mean(orac_wo[i]) for i in allm]
    # 5. STAPLE: Dice of each prediction against the soft truth
    W, p, q = staple(B, w)
    out["staple"] = [2 * (w * W * B[:, i]).sum() / ((w * B[:, i]).sum() + (w * W).sum()) for i in allm]
    out["staple_vs_gt"] = [dice(w, W > 0.5, g)] * n
    out["vote_vs_gt"] = [dice(w, V, g)] * n
    return pd.DataFrame(out)


vols = load_all()
rows, per = [], []
for (ds, v), d in vols.items():
    t = methods(d["counts"], d["n"])
    t.insert(0, "volume", v)
    t.insert(0, "dataset", ds)
    per.append(t)
    good = t[t.dice_gt > 0.85]
    for m in [c for c in t.columns if c not in ("dataset", "volume", "dice_gt", "staple_vs_gt", "vote_vs_gt")]:
        rows.append({"dataset": ds, "volume": v, "method": m,
                     "rho_all": spearmanr(t[m], t.dice_gt).statistic,
                     "rho_good": spearmanr(good[m], good.dice_gt).statistic if len(good) > 2 else np.nan,
                     "top_is_best": t.loc[t[m].idxmax(), "dice_gt"] == t.dice_gt.max(),
                     "dice_lost": t.dice_gt.max() - t.loc[t[m].idxmax(), "dice_gt"]})
res = pd.DataFrame(rows)
allt = pd.concat(per)
pd.set_option("display.width", 200)
print(allt.groupby(["dataset", "volume"])[["vote_vs_gt", "staple_vs_gt"]].first().round(3))
print(res.pivot_table(index="method", columns="volume", values="rho_good").round(2))
print(res.pivot_table(index="method", columns="volume", values="rho_all").round(2))
print(res.groupby("method")[["top_is_best"]].sum().join(res.groupby("method")[["dice_lost"]].mean().round(4)))
allt.to_parquet(paths.results("design_space", "ranking_methods.parquet"))
