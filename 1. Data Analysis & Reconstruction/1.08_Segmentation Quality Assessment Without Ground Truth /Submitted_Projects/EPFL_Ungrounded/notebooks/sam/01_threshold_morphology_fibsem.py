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
# # Threshold and morphology on the FIB-SEM label votes (subject 1.8)
#
# **The question.** If we merge the labels of an image with a threshold chosen without ground truth (GT), and
# then erode or dilate the result, how close do we get to the GT?
#
# **The steps.**
#
# 1. Count, for each pixel and each class, how many labels say that class (the votes).
# 2. Turn the votes into a mask with a threshold. It is chosen by **Otsu's rule**: the cut that best splits
#    the vote histogram into a low and a high group. It uses the votes only; **the GT is not looked at**.
# 3. Clean the mask with morphology, at several steps (1 step = 1 pixel, across pixel edges): erosion (shrink),
#    dilation (grow), opening (erosion then dilation: removes specks), closing (dilation then erosion: fills gaps).
# 4. Only then compare every version with the GT.
#
# The same code is used for the three datasets (`vote_morphology.py`, in this folder).
#
# **What is GT-free and what is not.** The threshold is. The best step and the best cut shown in sections 4
# and 5 are picked by looking at the GT: they tell us what would have worked, not what we could have known.
#
# **Two things are different from the 3D datasets.**
#
# - *Several classes.* We treat GIS, lamella, crack/hole and vacuum one at a time: for each class, a label
#   votes yes or no. The four masks are cleaned independently, so after a dilation they may overlap; we do not
#   rebuild one label map.
# - *The GT is one of the voters.* The GT is the proofread label, which is one of the four slots A-D. If all
#   four slots vote, the GT votes for itself and the comparison is too kind. So we run two versions:
#   - **3 models**: the proofread label is left out of the vote. This is the fair comparison and the main one.
#     We need `key.csv` to know which slot to leave out, but not to choose the threshold.
#   - **4 slots**: the maximum, and what we would have on the test set, where there is no key. Its scores are
#     optimistic.

# %%
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from hack.common import io, paths
from vote_morphology import (OPS, add_scores, apply_op, clean, confusion, error_rgb, grey01, otsu_cut,
                             plot_curves, plot_heat, sweep)

T0 = time.time()
pd.set_option("display.precision", 4)
pd.set_option("display.width", 200)
ROOT = paths.fibsem_root()
OUT = paths.results("threshold_morphology", "fibsem", user="sam")
CLASSES = {1: "GIS", 2: "lamella", 3: "crack/hole", 4: "vacuum"}
MODELS = ["model_1", "model_2", "model_3"]
VOTERS = {"3 models": MODELS, "4 slots": ["proofread", *MODELS]}
STEPS = [1, 2, 3, 5]
COUNTS = ["tp", "fp", "fn", "tn"]
data = pd.read_csv(ROOT / "data.csv").set_index("image_id")
key = pd.read_csv(ROOT / "key.csv").set_index("image_id")


def fpath(rel):
    """CSV path to file; our copy has one extra data/ level."""
    return ROOT / rel if (ROOT / rel).exists() else ROOT / "data" / rel


def load_labels(iid):
    """The four label maps of an image, by source (proofread, model_1, model_2, model_3)."""
    return {key.at[iid, s]: io.read_tiff(fpath(data.at[iid, f"label_{s}"]), mmap=False) for s in "ABCD"}


def count_votes(labels, voters, c):
    return sum((labels[s] == c).astype(np.uint8) for s in voters)


print(len(data), "images | outputs:", OUT)

# %% [markdown]
# ## 1. Threshold, operations and comparison with the GT
#
# The cut is chosen for each image and each class from its own vote histogram. The same loop then runs the
# operations and counts the pixels against the proofread label, for all 169 images. It takes a few minutes.

# %%
def run(iid):
    L = load_labels(iid)
    out = []
    for c in CLASSES:
        gt = L["proofread"] == c
        for name, voters in VOTERS.items():
            v = count_votes(L, voters, c)
            if v.any():
                cut = otsu_cut(np.bincount(v.ravel(), minlength=len(voters) + 1))
                t = sweep(v, gt, cut, STEPS)
            else:       # nobody votes for this class: the mask is empty whatever we do
                cut, t = 0, pd.DataFrame([{"cut": 0, "op": "none", "step": 0, **confusion(v > 0, gt)}])
            out.append(t.assign(voters=name, cls=c, otsu=cut))
        out.append(pd.DataFrame([{"voters": m, "cls": c, **confusion(L[m] == c, gt)} for m in MODELS]))
    return pd.concat(out).assign(image_id=iid)

with ThreadPoolExecutor(12) as ex:
    raw = pd.concat(list(ex.map(run, data.index)), ignore_index=True)

single = raw[raw.voters.isin(MODELS)]
raw = raw[raw.voters.isin(VOTERS)].astype({"cut": int, "step": int, "otsu": int})

# Every combination must be summed over the same 169 images. A cut above the highest vote count of an image,
# or an image without votes, gives an empty mask: add those rows (all GT pixels missed).
combos = [(n, c, k, op, s) for n, voters in VOTERS.items() for c in CLASSES for k in range(1, len(voters) + 1)
          for op, s in [("none", 0)] + [(o, s) for o in OPS[:2] for s in STEPS]]
idx = ["voters", "cls", "cut", "op", "step"]
full = pd.DataFrame(combos, columns=idx).merge(pd.DataFrame({"image_id": data.index}), how="cross")
all_cuts = full.merge(raw[idx + ["image_id"] + COUNTS], how="left", on=idx + ["image_id"])
size = raw[raw.op == "none"].drop_duplicates(["image_id", "cls"]).set_index(["image_id", "cls"])
n_gt, n_px = size.tp + size.fn, size[COUNTS].sum(axis=1)
hole = all_cuts.tp.isna()
where = pd.MultiIndex.from_frame(all_cuts.loc[hole, ["image_id", "cls"]])
all_cuts.loc[hole, ["tp", "fp"]] = 0
all_cuts.loc[hole, "fn"] = n_gt.loc[where].to_numpy()
all_cuts.loc[hole, "tn"] = (n_px - n_gt).loc[where].to_numpy()

empty = raw[raw.otsu == 0]
grid = pd.DataFrame([("none", 0)] + [(o, s) for o in OPS for s in STEPS], columns=["op", "step"])
at_cut = pd.concat([raw[(raw.cut == raw.otsu) & (raw.otsu > 0)], empty.drop(columns=["op", "step"]).merge(grid, how="cross")],
                   ignore_index=True)
assert at_cut.groupby(["voters", "cls", "op", "step"]).size().eq(len(data)).all()
at_cut.to_csv(OUT / "scores_per_image.csv", index=False)

chosen = at_cut[(at_cut.op == "none") & (at_cut.otsu > 0)]
print("Number of images per chosen cut (at least this many votes); images without any vote for the class are left out")
display(pd.crosstab([chosen.voters, chosen.cls.map(CLASSES)], chosen.otsu))

# %% [markdown]
# The rule picks "at least 2 votes" for nearly every image and class. Cracks are the exception: in about half
# of the images that have some, it accepts a pixel with a single vote.
#
# ## 2. Scores
#
# Scores are **pooled**: pixels are summed over all images, then Dice is computed for each class. Most images
# have no crack, and pooling avoids Dice values based on a handful of pixels.

# %%
def pooled(t, by):
    return add_scores(t.groupby(by, as_index=False)[COUNTS].sum())

P = pooled(at_cut, ["voters", "cls", "op", "step"])
print("Reference: each model alone against the proofread label (Dice)")
display(pooled(single, ["voters", "cls"]).pivot(index="voters", columns="cls", values="Dice").rename(columns=CLASSES))
for name in VOTERS:
    print(f"{name}: Otsu cut, then morphology (Dice)")
    t = P[P.voters == name].pivot(index=["op", "step"], columns="cls", values="Dice").rename(columns=CLASSES)
    display(t.reindex(["none", *OPS], level=0))

# %% [markdown]
# **What to take from this.**
#
# - Erosion and dilation make every class worse, from the first step. The thin classes (crack/hole, GIS) lose
#   the most.
# - Opening and closing change almost nothing at small steps. The largest gain is 0.002, for cracks with an
#   opening of 2. Section 4 checks whether it is systematic.
# - With 4 slots all scores are higher, as expected since the GT is one of the voters. The pattern is the same.
#
# ## 3. What it looks like
#
# The image with the largest crack area in the proofread label, zoomed on the crack. White tint = correct,
# orange = missed, blue = extra.

# %%
iid = n_gt.xs(3, level="cls").idxmax()
L = load_labels(iid)
gt, v = L["proofread"] == 3, count_votes(L, MODELS, 3)
cut = otsu_cut(np.bincount(v.ravel(), minlength=4))
ys, xs = np.nonzero(gt | (v > 0))
box = np.s_[max(ys.min() - 20, 0):ys.max() + 20, max(xs.min() - 20, 0):xs.max() + 20]
img = grey01(io.read_tiff(fpath(data.at[iid, "image"]), mmap=False))[box]

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
axes = axes.ravel()
axes[0].imshow(img, cmap="gray")
axes[0].set_title(f"{iid}: image")
for ax, (op, s) in zip(axes[1:], [("none", 0), ("erosion", 3), ("dilation", 3), ("opening", 3), ("closing", 3)]):
    m = apply_op(v >= cut, op, s)
    d = add_scores(pd.DataFrame([confusion(m, gt)])).Dice.item()
    ax.imshow(error_rgb(img, m[box], gt[box]), interpolation="nearest")
    ax.set_title(f"crack/hole, {f'cut {cut} of 3' if op == 'none' else f'{op} {s}'}, Dice {d:.3f}")
for ax in axes:
    clean(ax)
fig.tight_layout()
fig.savefig(OUT / "examples.png", dpi=100)
plt.show()

# %% [markdown]
# ## 4. Score against step
#
# One panel per class, 3 models. Left of 0: erosion or opening. Right of 0: dilation or closing. The y-axes
# differ between panels.

# %%
fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
for ax, (c, cname) in zip(axes, CLASSES.items()):
    plot_curves(ax, P[(P.voters == "3 models") & (P.cls == c)], "Dice", cname)
axes[0].set_ylabel("pooled Dice with the proofread label")
axes[0].legend(frameon=False, loc="lower center", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "dice_vs_step.png", dpi=110)
plt.show()

# Opening looks slightly useful for cracks. Is it systematic? Compare image by image.
t = add_scores(at_cut[(at_cut.voters == "3 models") & (at_cut.cls == 3)]).set_index("image_id")
base = t[t.op == "none"].Dice.dropna()
opened = t[(t.op == "opening") & (t.step == 2)].Dice.loc[base.index].fillna(1)   # both empty = a false crack removed
diff = opened - base
print(f"Opening 2 on cracks, {len(diff)} images with a crack in the vote or in the GT: better in {(diff > 0).sum()}, "
      f"worse in {(diff < 0).sum()}, same in {(diff == 0).sum()}; median change {diff.median():+.4f}")

# %% [markdown]
# ## 5. Was the threshold right?
#
# Here the same cut is used for all images, 3 models. There is no black frame because Otsu's cut can change
# from image to image; the table compares it with the fixed cuts.

# %%
H = pooled(all_cuts, idx)
fig, axes = plt.subplots(1, 4, figsize=(22, 3.4))
for ax, (c, cname) in zip(axes, CLASSES.items()):
    plot_heat(ax, H[(H.voters == "3 models") & (H.cls == c)], "Dice", None, cname)
fig.tight_layout()
fig.savefig(OUT / "cut_and_step.png", dpi=100)
plt.show()

comp = H[H.op == "none"].pivot(index=["voters", "cls"], columns="cut", values="Dice").add_prefix("cut ")
comp["Otsu, per image"] = P[P.op == "none"].set_index(["voters", "cls"]).Dice
display(comp.rename(index=CLASSES, level=1))

# %% [markdown]
# With 3 models, "at least 2 of 3" without morphology is the best cell for every class. On large objects Otsu's rule gives
# the same result. On cracks it does worse, because it often accepts pixels that a single model proposes.
#
# ## 6. Conclusions
#
# 1. **Use the vote without morphology.** Any growth or shrinkage moves the borders away from the GT, already
#    at one pixel. The small gain from opening the cracks is not systematic: it makes more images worse
#    than better.
# 2. **A plain majority (2 of 3) is better than Otsu's rule for cracks**: 0.90 against 0.86. It needs no GT to
#    apply, but we only learned from the GT that it is the better choice.
# 3. **The vote barely beats the best single model.** With 2 of 3 it is ahead or equal in all but GIS, by less
#    than 0.01. With the Otsu cut, model_1 alone is clearly better on cracks (0.89 against 0.86).
#
# **For the scored task** (find the proofread slot), this mask could be a reference to compare the four slots
# with. The differences are very small, though, and max's notebook shows that being close to the majority
# hardly singles out the proofread slot.
#
# **Limits.** Many images show the same lamella again, so 169 images are not 169 independent cases. Pooled
# scores are dominated by images with large objects, and only about 50 images contain any crack.

# %%
print(f"run time {time.time() - T0:.0f} s; files:", sorted(p.name for p in OUT.iterdir()))
