# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Can we improve the consensus score by dropping weak predictions or by error checks?
#
# **Starting point.** For a 3D volume we have 8 or 9 predictions. We merge them by voting into a *consensus*,
# and score each prediction by its Dice with that consensus. No ground truth (GT) is needed.
#
# **Two ideas to test.**
#
# 1. **Prune**: rank the predictions, remove the lowest ones, rebuild the consensus, score again.
# 2. **Error checks**: look for known errors in the shape of the objects (specks, small holes), and use them
#    either to repair the votes or to lower the score.
#
# **How we judge.** GT exists for 5 CryoET and 2 placenta volumes. It is used only to check the result:
#
# | measure | what it asks | better |
# |---|---|---|
# | `rank` | Spearman between our score and the true Dice: same order? | 1 |
# | `consensus` | Dice of the consensus with the GT | 1 |
#
# Dice is on the vesicle membrane for CryoET and on the background for placenta, where tissue fills 85% of
# the volume. All predictions are always scored, including those removed from the vote.
#
# **Vote cut.** CryoET: at least half of the votes. Placenta: we show both "at least half" and "at least 2".
# We know that 2 is the right cut for placenta only because earlier notebooks looked at the GT.

# %%
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import ndimage as ndi

from hack.common import io, paths

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#333333", "#777777", "#e6e6e6"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 10})
pd.set_option("display.precision", 3)

ROOTS = {"cryoet": paths.cryoet_root(), "placenta": paths.placenta_root()}
MIN_SIZE = {"cryoet": 50, "placenta": 1000}     # voxels: smaller pieces or holes count as errors
SETTINGS = [("cryoet", "half"), ("placenta", "half"), ("placenta", "2 votes")]


def cut(rule, n):
    return int(np.ceil(n / 2)) if rule == "half" else 2


# %% [markdown]
# ## 1. Load and count vote patterns
#
# With `n` predictions a voxel has one of 2^n vote patterns. Counting them once lets us rebuild any consensus
# without reading the volumes again. We do the same for the *cleaned* predictions (idea 2): connected pieces
# below a minimum size are removed, and enclosed holes below the same size are filled. The minimum sizes (50 and
# 1000 voxels) were set by hand, not tuned.
#
# For section 3 we also need *broken* predictions: each prediction moved by 8 voxels in x and y. All of them are
# moved the same way, so broken predictions agree with each other. This is the dangerous case for a vote.

# %%
def clean(mask, size):
    def small(m):
        lab = ndi.label(m)[0]
        bad = np.bincount(lab.ravel()) < size
        bad[0] = False
        return bad[lab]
    mask = mask & ~small(mask)
    return mask | small(~mask)


def patterns(masks, gt):
    """Voxel counts per vote pattern: row 0 = all voxels, row 1 = GT foreground."""
    code = np.zeros(gt.shape, np.uint16)
    for i, m in enumerate(masks):
        code |= m.astype(np.uint16) << i
    size = 1 << len(masks)
    return np.stack([np.bincount(code.ravel(), minlength=size), np.bincount(code[gt], minlength=size)]).astype(float)


rng = np.random.default_rng(0)
data = {}
for ds, root in ROOTS.items():
    groups = io.group_predictions(root / "segmentations")
    for g in sorted((root / "sample_groundtruth").glob("*_gt.tif*")):
        vol = g.name.split("_gt")[0]
        copies = {p for d in io.find_duplicates(groups[vol]) for p in d[1:]}
        files = [p for p in groups[vol] if p not in copies]
        gt = np.asarray(io.read_tiff(g)) > 0
        P = [np.asarray(io.read_tiff(p)) > 0 for p in files]
        with ThreadPoolExecutor(4) as ex:
            C = list(ex.map(lambda m: clean(m, MIN_SIZE[ds]), P))
        n = len(P)
        broken = {}
        for k in (1, 2, 3):
            for draw in range(3):
                bad = sorted(int(i) for i in rng.choice(n, k, replace=False))
                broken[k, draw] = bad, patterns([np.roll(m, (8, 8), (1, 2)) if i in bad else m
                                                 for i, m in enumerate(P)], gt)
        data[vol] = {"ds": ds, "n": n, "ids": [io.pred_id(p) for p in files], "raw": patterns(P, gt),
                     "clean": patterns(C, gt), "broken": broken,
                     "specks": [int(np.count_nonzero(p & ~c)) for p, c in zip(P, C)],
                     "holes": [int(np.count_nonzero(c & ~p)) for p, c in zip(P, C)],
                     "fg": [int(np.count_nonzero(p)) for p in P], "size": gt.size}
        print(f"{vol}: {n} unique predictions")

# %%
def votes_of(n):
    return np.array([(np.arange(1 << n) >> i) & 1 for i in range(n)]) > 0


def dice_masks(h, a, b, ds):
    """Dice of two masks given as sets of patterns; on the background for placenta."""
    if ds == "placenta":
        a, b = ~a, ~b
    return 2 * h[a & b].sum() / (h[a].sum() + h[b].sum())


def dice_gt(hist, a, ds):
    allv, fg = hist
    ref, a = (allv - fg, ~a) if ds == "placenta" else (fg, a)
    return 2 * ref[a].sum() / (allv[a].sum() + ref.sum())


def consensus_score(hist, n, ds, rule, keep=None):
    """Score of every prediction against the consensus of `keep`, and the consensus Dice with GT."""
    B = votes_of(n)
    keep = list(range(n)) if keep is None else keep
    c = B[keep].sum(0) >= cut(rule, len(keep))
    return np.array([dice_masks(hist[0], b, c, ds) for b in B]), dice_gt(hist, c, ds)


def true_dice(hist, n, ds):
    return np.array([dice_gt(hist, b, ds) for b in votes_of(n)])


def spearman(a, b):
    return pd.Series(a).corr(pd.Series(b), method="spearman")


def prune(hist, n, ds, rule, drop, by=None):
    """Remove the lowest prediction `drop` times, rebuilding the consensus each time. by = fixed scores to use."""
    keep = list(range(n))
    for _ in range(drop):
        s = consensus_score(hist, n, ds, rule, keep)[0] if by is None else by
        keep.remove(min(keep, key=lambda i: s[i]))
    return keep

# %% [markdown]
# ## 2. Idea 1: remove the lowest predictions
#
# Two versions. **Our score**: the prediction removed is the one our own score ranks last, as it would be in real use.
# **True worst**: we cheat and remove the one with the lowest true Dice. This shows whether pruning could help even with
# a perfect ranking.

# %%
rows = []
for vol, d in data.items():
    ds, n, hist = d["ds"], d["n"], d["raw"]
    t = true_dice(hist, n, ds)
    for rule in [r for s, r in SETTINGS if s == ds]:
        for drop in range(5):
            for how, by in (("our score", None), ("true worst", t)):
                s, con = consensus_score(hist, n, ds, rule, prune(hist, n, ds, rule, drop, by))
                rows.append({"dataset": ds, "cut": rule, "volume": vol, "removed": drop, "how": how,
                             "rank": spearman(s, t), "consensus": con})
pruned = pd.DataFrame(rows)
display(pruned.groupby(["dataset", "cut", "how", "removed"])[["rank", "consensus"]].mean().unstack("removed"))

fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey="row")
for c, (ds, rule) in enumerate(SETTINGS):
    for r, m in enumerate(["rank", "consensus"]):
        ax = axes[r, c]
        for how, color in (("our score", BLUE), ("true worst", ORANGE)):
            q = pruned[(pruned.dataset == ds) & (pruned.cut == rule) & (pruned.how == how)]
            for _, v in q.groupby("volume"):
                ax.plot(v.removed, v[m], color=color, linewidth=0.8, alpha=0.3)
            ax.plot(q.groupby("removed")[m].mean(), color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", label=f"remove by {how}")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_xticks(range(5))
    axes[0, c].set_title(f"{ds}, cut: {rule}")
    axes[1, c].set_xlabel("predictions removed from the vote")
axes[0, 0].set_ylabel("rank (Spearman with true Dice)")
axes[1, 0].set_ylabel("Dice of the consensus with GT")
axes[1, 0].legend(frameon=False, loc="lower left")
fig.tight_layout()
plt.show()

# %% [markdown]
# Thick lines are means over the volumes, thin lines single volumes.
#
# **Why can removing the worst prediction hurt?** A vote works when errors cancel. The next table shows, for
# each prediction, how much it adds and misses compared with the GT (in % of the GT class size). In CryoET some
# predictions only add and others only miss: removing one kind tips the balance.

# %%
rows = []
for vol, d in data.items():
    allv, fg = d["raw"]
    for i, b in enumerate(votes_of(d["n"])):
        rows.append({"volume": vol, "pred": d["ids"][i], "true Dice": dice_gt(d["raw"], b, d["ds"]),
                     "extra %": 100 * (allv - fg)[b].sum() / fg.sum(), "missed %": 100 * fg[~b].sum() / fg.sum()})
errors = pd.DataFrame(rows)
display(errors[errors.volume.isin(["CryoET024", "WL011"])].set_index(["volume", "pred"]).round(2))

# %% [markdown]
# ## 3. When would pruning help? A stress test
#
# No prediction in this dataset is a complete failure. To see what pruning does when there are some, we replace 1, 2 or 3
# predictions with their shifted version (3 random draws each). Three ways to vote:
#
# - **keep all**;
# - **remove 2**: always remove the two lowest;
# - **remove outliers**: remove the lowest only while its score is below 75% of the median score. The 75% was
#   set by hand, before seeing the result.
#
# The rank is computed on the intact predictions only, since ranking a broken one last is easy.

# %%
def prune_outliers(hist, n, ds, rule, ratio=0.75):
    keep = list(range(n))
    while len(keep) > 3:
        s = consensus_score(hist, n, ds, rule, keep)[0]
        low = min(keep, key=lambda i: s[i])
        if s[low] >= ratio * np.median(s[keep]):
            break
        keep.remove(low)
    return keep


rows = []
for vol, d in data.items():
    ds, n = d["ds"], d["n"]
    cases = [(0, [], d["raw"])] + [(k, bad, h) for (k, _), (bad, h) in d["broken"].items()]
    for rule in [r for s, r in SETTINGS if s == ds]:
        for k, bad, hist in cases:
            t, good = true_dice(hist, n, ds), [i for i in range(n) if i not in bad]
            for name, keep in (("keep all", list(range(n))), ("remove 2", prune(hist, n, ds, rule, 2)),
                               ("remove outliers", prune_outliers(hist, n, ds, rule))):
                s, con = consensus_score(hist, n, ds, rule, keep)
                rows.append({"dataset": ds, "cut": rule, "broken": k, "vote": name, "rank": spearman(s[good], t[good]),
                             "consensus": con, "removed": n - len(keep),
                             "broken removed %": 100 * np.mean([i not in keep for i in bad]) if bad else np.nan})
stress = pd.DataFrame(rows)
display(stress.groupby(["dataset", "cut", "broken", "vote"])[["rank", "consensus", "removed", "broken removed %"]].mean())

# %% [markdown]
# ## 4. Idea 2: error checks
#
# We use the same simple check in two ways.
#
# - **Repair the votes**: remove specks and fill small holes in each prediction, then vote. The repaired
#   predictions are scored against this repaired consensus, and ranked against their own true Dice.
# - **Lower the score**: `flagged` is the number of voxels in specks and small holes, relative to the class we score.
#   We rank by the mean of two ranks: the consensus score and the (low) flagged share.
#
# `flag alone` ranks by the flagged share only.

# %%
rows, flags = [], []
for vol, d in data.items():
    ds, n, hist = d["ds"], d["n"], d["raw"]
    t, B = true_dice(hist, n, ds), votes_of(n)
    fg = np.array(d["fg"])
    flag = (np.array(d["specks"]) + d["holes"]) / (fg if ds == "cryoet" else d["size"] - fg)
    t_clean = true_dice(d["clean"], n, ds)
    for i in range(n):
        flags.append({"volume": vol, "pred": d["ids"][i], "true Dice": t[i], "flagged %": 100 * flag[i],
                      "Dice after repair": t_clean[i]})
    for rule in [r for s, r in SETTINGS if s == ds]:
        s, con = consensus_score(hist, n, ds, rule)
        s_fix, con_fix = consensus_score(d["clean"], n, ds, rule)     # repaired predictions, repaired consensus
        mixed = pd.Series(s).rank() + pd.Series(-flag).rank()
        base = {"dataset": ds, "cut": rule, "volume": vol}
        rows += [{**base, "method": "consensus score", "rank": spearman(s, t), "consensus": con},
                 {**base, "method": "repaired votes", "rank": spearman(s_fix, t_clean), "consensus": con_fix},
                 {**base, "method": "consensus + flag", "rank": spearman(mixed, t), "consensus": con},
                 {**base, "method": "flag alone", "rank": spearman(-flag, t), "consensus": np.nan}]
checks = pd.DataFrame(rows)
display(checks.groupby(["dataset", "cut", "method"], sort=False)[["rank", "consensus"]].mean())
flags = pd.DataFrame(flags)
display(flags.set_index(["volume", "pred"]).round(3))

# %% [markdown]
# ## 5. Conclusions
#
# 1. **Do not always remove the lowest predictions.** On the data as given, this mostly makes the result worse.
#    In CryoET, removing one drops the rank from 0.91 to 0.66 and the consensus from 0.987 to 0.965. Removing the
#    *true* worst does not reliably help there either. For placenta with the half cut, removing one helps a little
#    (rank 0.58 to 0.63) and removing more hurts. Removing the true worst would help more (up to 0.93), but our score
#    does not find them, and the 2-vote cut does better without removing anything.
# 2. **The reason is balance.** In CryoET some predictions only add voxels and others only miss them. Their errors
#    cancel in the vote. Removing a weak prediction also removes what cancels the errors of another.
# 3. **Remove clear outliers only.** In CryoET with 2 or 3 broken predictions, this restores most of the loss (with 3:
#    consensus from 0.86 to 0.96, rank from 0.51 to 0.71), and it removes nothing when nothing is broken. With a single broken
#    prediction the vote copes alone.
# 4. **The size of specks and holes should not enter the score.** Repairing them changes the Dice by less than 0.01, and
#    mixing the flagged share into the score lowers the rank everywhere. It measures one kind of error, not the
#    overall quality. It is still useful as a label for the reviewer ("this prediction has specks").
#
# **Limits.** Seven volumes. The broken predictions are artificial, all made the same way. In placenta the
# 8-voxel shift was too mild to count as an outlier (it was rarely removed), so section 3 says little about that
# dataset. Only specks and small holes were checked: cut arcs, large punched holes and wrong object sizes were not.
# The predictions look like altered copies of the GT, with errors that cancel unusually well; with real models that
# share their mistakes, pruning and error checks may matter more.
#
# **Next.** The larger problem is the vote cut in placenta: going from "half" to "2 votes" moves the rank from 0.58
# to 1.00, far more than any pruning. An error check that says whether the *disputed* voxels look like tissue
# could choose that cut without GT.
