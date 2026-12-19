# Exploratory prototype (not a results script): caveat B and the subset test of 04b, re-judged on cryo-ET
# with an object-level yardstick instead of voxel Dice. Needs 04b to have run once (it reads its cache).
# Run: uv run python notebooks/max/04d_object_level.py [min_size]   (about 2 min)

"""Object-level yardstick for cryo-ET: vesicles found, missed, merged, split.

Objects are 26-connected components of the binary masks. Components below `min_size` voxels are not
counted as objects in either the ground truth or the prediction (the GT itself has dozens of 1-50 voxel
fragments); they are reported separately as `small_frags`.

Per prediction, against the GT:
- tp: GT objects matched one-to-one with IoU >= 0.5 (IoU > 0.5 makes the match unique).
- obj_precision = tp / predicted objects, obj_recall = tp / GT objects, obj_f1.
- missed: GT objects with less than 10 % of their voxels covered by any predicted foreground.
- merged: GT objects that share one predicted object with another GT object, each more than half inside it.
- split: GT objects covered at 20 % or more by two or more predicted objects.
- false_obj: predicted objects with less than 10 % of their voxels on GT foreground.
- iou_matched: mean IoU of the matched pairs (boundary quality of the vesicles that were found).

The same object F1, computed between two predictions, gives an object-level agreement (no GT needed).
"""
import itertools
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import spearmanr

from hack.common import io, paths

MIN_SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 500
VOXEL_CACHE = paths.results("design_space", "vote_patterns.npz")
VOXEL_METHODS = paths.results("design_space", "ranking_methods.parquet")
OUT = paths.results("design_space", f"object_level_min{MIN_SIZE}.parquet")
CONN = np.ones((3, 3, 3), bool)
warnings.filterwarnings("ignore", message="An input array is constant")


def objects(mask):
    """Label 26-connected components; drop those below MIN_SIZE. Returns (labels, sizes, n_small)."""
    lab, n = ndi.label(mask, CONN)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= MIN_SIZE
    keep[0] = False
    new = np.zeros(n + 1, np.int32)
    new[keep] = np.arange(1, keep.sum() + 1)
    return new[lab], np.concatenate([[0], sizes[keep]]), int((~keep[1:]).sum())


def overlaps(la, lb):
    """Sparse intersection counts between the objects of two label volumes: (a ids, b ids, counts)."""
    both = (la > 0) & (lb > 0)
    nb = int(lb.max()) + 1
    key = la[both].astype(np.int64) * nb + lb[both]
    u, c = np.unique(key, return_counts=True)
    return u // nb, u % nb, c


def f1_only(A, B):
    """Object F1 at IoU >= 0.5 between two labelled masks (symmetric)."""
    (la, sa), (lb, sb) = A, B
    na, nb = len(sa) - 1, len(sb) - 1
    if na + nb == 0:
        return 1.0
    ia, ib, c = overlaps(la, lb)
    tp = int(((c / (sa[ia] + sb[ib] - c)) > 0.5).sum())
    return 2 * tp / (na + nb)


def compare(G, gt_mask, P, pred_mask):
    (lg, sg), (lp, sp) = G, P
    ng, npred = len(sg) - 1, len(sp) - 1
    ig, ip, c = overlaps(lg, lp)
    iou = c / (sg[ig] + sp[ip] - c)
    m = iou > 0.5
    tp = int(m.sum())
    # coverage of each GT object by any predicted foreground (small fragments included)
    cov = np.bincount(lg[pred_mask], minlength=ng + 1)[1:] / sg[1:]
    # share of each predicted object lying on GT foreground (small GT fragments included)
    on_gt = np.bincount(lp[gt_mask], minlength=npred + 1)[1:] / sp[1:]
    # merges: predicted objects holding more than half of two or more GT objects
    big = c > 0.5 * sg[ig]
    merged_gt = 0
    for p in np.unique(ip[big]):
        k = int((ip[big] == p).sum())
        merged_gt += k if k > 1 else 0
    # splits: GT objects covered at >= 20 % by two or more predicted objects
    part = c >= 0.2 * sg[ig]
    split_gt = int((np.bincount(ig[part], minlength=ng + 1) > 1).sum())
    return {"n_gt": ng, "n_pred": npred, "tp": tp,
            "obj_precision": tp / max(npred, 1), "obj_recall": tp / max(ng, 1),
            "obj_f1": 2 * tp / max(ng + npred, 1),
            "missed": int((cov < 0.1).sum()), "merged": merged_gt, "split": split_gt,
            "false_obj": int((on_gt < 0.1).sum()),
            "iou_matched": float(iou[m].mean()) if tp else np.nan}


def rho(a, b):
    return spearmanr(a, b).statistic if len(a) > 2 else np.nan


vox_vols = np.load(VOXEL_CACHE, allow_pickle=True)["vols"].item()
vox = pd.read_parquet(VOXEL_METHODS)
root = paths.cryoet_root()
preds = io.group_predictions(root / "segmentations")
per, cons, subs = [], [], []
for gt_path in sorted((root / "sample_groundtruth").glob("*_gt.tif*")):
    v = gt_path.name.split("_gt")[0]
    ids = vox_vols[("cryo-ET", v)]["ids"]
    by_id = {io.pred_id(p): p for p in preds[v]}
    gt = np.asarray(io.read_tiff(gt_path)) > 0
    G = objects(gt)[:2]
    masks = [np.asarray(io.read_tiff(by_id[i])) > 0 for i in ids]
    n = len(masks)
    code = np.zeros(gt.shape, np.uint16)
    for i, mk in enumerate(masks):
        code |= mk.astype(np.uint16) << i
    lab = []
    for i, mk in enumerate(masks):
        lp, sp, small = objects(mk)
        lab.append((lp, sp))
        prec = (mk & gt).sum() / mk.sum()
        rec = (mk & gt).sum() / gt.sum()
        kind = "subset" if prec > 1 - 1e-3 else "superset" if rec > 1 - 1e-3 else "mixed"
        per.append({"volume": v, "pred_id": ids[i], "kind": kind, "dice": io.dice(mk, gt),
                    **compare(G, gt, (lp, sp), mk), "small_frags": small})
    # object-level agreement: mean object F1 with the other predictions
    pair = np.eye(n)
    for i, j in itertools.combinations(range(n), 2):
        pair[i, j] = pair[j, i] = f1_only(lab[i], lab[j])
    for k, row in enumerate(per[-n:]):
        row["obj_agreement"] = (pair[k].sum() - 1) / (n - 1)

    def vote(S):
        """Strict majority of the predictions in S, from the vote-code volume."""
        cnt = np.zeros(1 << n, np.uint8)
        for b in S:
            cnt += ((np.arange(1 << n) >> b) & 1).astype(np.uint8)
        return (cnt > len(S) / 2)[code]

    # object F1 against the vote of all, and against the vote of the others (leave-one-out)
    Lall = objects(vote(range(n)))[:2]
    for k, row in enumerate(per[-n:]):
        row["obj_to_vote"] = f1_only(lab[k], Lall)
        row["obj_to_loo_vote"] = f1_only(lab[k], objects(vote([j for j in range(n) if j != k]))[:2])
    # consensus quality at object level
    dv = pd.DataFrame(per[-n:])
    good = [i for i in range(n) if dv.dice[i] > 0.85]
    S = list(range(n))  # voxel trimming, as in 04b: drop the worst against the vote of the remaining
    while len(S) > max(2, (n + 1) // 2):
        Vs = vote(S)
        S.remove(min(S, key=lambda i: io.dice(masks[i], Vs)))
    for name, members in [("vote of all", range(n)), ("vote after trimming", S), ("vote of the good", good)]:
        V = vote(members)
        cons.append({"volume": v, "consensus": name, **compare(G, gt, objects(V)[:2], V)})
    # subset contribution, object yardstick: oracle (vs GT) and GT-free (vs the vote of the rest)
    for k in (2, 4):
        w_or, wo_or, w_fr, wo_fr = ([[] for _ in range(n)] for _ in range(4))
        for Sk in itertools.combinations(range(n), k):
            Ls = objects(vote(Sk))[:2]
            j_or = f1_only(Ls, G)
            rest = [j for j in range(n) if j not in Sk]
            j_fr = f1_only(Ls, objects(vote(rest))[:2])
            for i in range(n):
                (w_or if i in Sk else wo_or)[i].append(j_or)
                (w_fr if i in Sk else wo_fr)[i].append(j_fr)
        for i in range(n):
            subs.append({"volume": v, "pred_id": ids[i], "k": k,
                         f"subset{k}_obj_oracle": np.mean(w_or[i]) - np.mean(wo_or[i]),
                         f"subset{k}_obj_free": np.mean(w_fr[i]) - np.mean(wo_fr[i])})
    print("done", v, file=sys.stderr)

tab = pd.DataFrame(per)
sub = pd.DataFrame(subs).drop(columns="k").groupby(["volume", "pred_id"]).first().reset_index()
tab = tab.merge(sub, on=["volume", "pred_id"])
# voxel-level method scores from 04b, in the same prediction order as the vote-pattern cache
vx = vox[vox.dataset == "cryo-ET"].copy()
vx["pred_id"] = [i for (ds, v), d in vox_vols.items() if ds == "cryo-ET" for i in d["ids"]]
tab = tab.merge(vx.drop(columns=["dataset", "dice_gt", "staple_vs_gt", "vote_vs_gt"]), on=["volume", "pred_id"])
tab.to_parquet(OUT)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
print(f"\n== Objects of >= {MIN_SIZE} voxels. Per prediction (sorted by voxel Dice within each tomogram) ==")
cols = ["volume", "pred_id", "kind", "dice", "obj_f1", "obj_precision", "obj_recall", "n_gt", "n_pred",
        "missed", "merged", "split", "false_obj", "small_frags", "iou_matched", "agreement", "obj_agreement"]
print(tab.sort_values(["volume", "dice"], ascending=[True, False])[cols].round(3).to_string(index=False))

print("\n== Error profile by kind of prediction (mean over predictions) ==")
print(tab.groupby("kind")[["dice", "obj_f1", "obj_recall", "obj_precision", "missed", "merged", "split",
                           "false_obj", "small_frags", "iou_matched"]].mean().round(3).to_string())

print("\n== Does object F1 agree with voxel Dice? Spearman per tomogram ==")
print(tab.groupby("volume").apply(lambda s: pd.Series({
    "all": rho(s.dice, s.obj_f1), "good (Dice>0.85)": rho(s[s.dice > 0.85].dice, s[s.dice > 0.85].obj_f1),
    "best by Dice = best by obj F1": s.loc[s.dice.idxmax(), "obj_f1"] == s.obj_f1.max()}),
    include_groups=False).round(2).to_string())

methods = ["agreement", "obj_agreement", "obj_to_vote", "obj_to_loo_vote", "dice_to_vote", "trimmed_vote", "staple", "subset2_free", "subset4_free",
           "subset2_obj_free", "subset4_obj_free", "subset2_oracle", "subset4_oracle", "subset2_obj_oracle",
           "subset4_obj_oracle"]
for target, label in [("dice", "voxel Dice (as in 04b)"), ("obj_f1", "object F1")]:
    rows = []
    for v, s in tab.groupby("volume"):
        gs = s[s.dice > 0.85]
        for mth in methods:
            top = s.loc[s[mth].idxmax()]
            rows.append({"volume": v, "method": mth, "rho_all": rho(s[mth], s[target]),
                         "rho_good": rho(gs[mth], gs[target]), "top_is_best": top[target] == s[target].max()})
    r = pd.DataFrame(rows)
    print(f"\n== Ranking against {label}: rho among the good (Dice>0.85) | rho over all | top pick is best ==")
    out = r.pivot_table(index="method", columns="volume", values="rho_good").round(2)
    out["all: mean rho"] = r.groupby("method").rho_all.mean().round(2)
    out["top is best (of 5)"] = r.groupby("method").top_is_best.sum()
    print(out.loc[methods].to_string())

print("\n== Consensus against GT at object level, and spread among the good ==")
c = pd.DataFrame(cons).pivot_table(index="volume", columns="consensus", values="obj_f1")
gstat = tab[tab.dice > 0.85].groupby("volume").obj_f1
c["best single"] = tab.groupby("volume").obj_f1.max()
c["spread among good"] = gstat.max() - gstat.min()
print(c.round(3).to_string())
print(pd.DataFrame(cons)[["volume", "consensus", "missed", "merged", "split", "false_obj"]].to_string(index=False))
