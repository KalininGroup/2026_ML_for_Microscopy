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
# # Threshold and morphology on the CryoET votes (subject 1.8)
#
# **The question.** If we merge the 8 predictions of a tomogram with a threshold chosen without ground truth
# (GT), and then erode or dilate the result, how close do we get to the GT?
#
# **The steps.**
#
# 1. Use all 8 predictions and count, for each voxel, how many call it foreground (the votes).
# 2. Turn the votes into a mask with a threshold. It is chosen by **Otsu's rule**: the cut that best splits
#    the vote histogram into a low and a high group. It uses the votes only; **the GT is not looked at**.
# 3. Clean the mask with morphology, at several steps (1 step = 1 voxel, across voxel faces): erosion (shrink),
#    dilation (grow), opening (erosion then dilation: removes specks), closing (dilation then erosion: fills gaps).
# 4. Only then compare every version with the GT.
#
# The same code is used for the three datasets (`vote_morphology.py`, in this folder).
#
# **What is GT-free and what is not.** The threshold is. The *best* step and the best cut shown in sections
# 4 and 5 are picked by looking at the GT: they tell us what would have worked, not what we could have known.
#
# GT exists for 5 of the 47 tomograms. The foreground is the vesicle membrane: thin rings, 4 to 5 voxels
# thick, covering only a small part of the volume. So we use the **Dice on the foreground**; a background
# Dice would be close to 1 for almost anything.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from hack.common import io, paths
from vote_morphology import (OPS, add_scores, apply_op, clean, confusion, error_rgb, grey01, otsu_cut,
                             plot_curves, plot_heat, plot_votes, sweep)

T0 = time.time()
pd.set_option("display.precision", 3)
ROOT = paths.cryoet_root()
OUT = paths.results("threshold_morphology", "cryoet", user="sam")
PREDS = io.group_predictions(ROOT / "segmentations")
GT_FILES = {p.name.split("_")[0]: p for p in sorted((ROOT / "sample_groundtruth").glob("*_gt.tif*"))}
STEPS = [1, 2, 3]
SHOW = "CryoET024"      # tomogram used for the pictures (the one followed in max's notebook)
print("GT tomograms:", list(GT_FILES), "| outputs:", OUT)

# %% [markdown]
# ## 1. Votes and threshold
#
# One panel per tomogram: share of voxels (log scale) with 0 to 8 votes. The black line is the Otsu cut;
# everything to its right becomes foreground. No GT is used in this cell.

# %%
votes, cuts = {}, {}
for vol in GT_FILES:
    assert not io.find_duplicates(PREDS[vol])       # a copy would vote twice
    votes[vol] = sum((np.asarray(io.read_tiff(p)) > 0).astype(np.uint8) for p in PREDS[vol])
    cuts[vol] = otsu_cut(np.bincount(votes[vol].ravel(), minlength=len(PREDS[vol]) + 1))

fig, axes = plt.subplots(1, len(votes), figsize=(18, 3.4), sharey=True)
for ax, (vol, v) in zip(axes, votes.items()):
    plot_votes(ax, np.bincount(v.ravel(), minlength=9), cuts[vol], vol)
axes[0].set_ylabel("% of voxels (log)")
fig.tight_layout()
fig.savefig(OUT / "votes_and_cut.png", dpi=100)
plt.show()

# %% [markdown]
# The rule picks the same cut, **4 votes out of 8 or more**, in all five tomograms.
#
# ## 2. Apply the operations and compare with the GT
#
# From here on we use the GT. We also score the 8 single predictions, to know what we have to beat.

# %%
parts, single = [], []
for vol, p in GT_FILES.items():
    gt = np.asarray(io.read_tiff(p)) > 0
    parts.append(sweep(votes[vol], gt, cuts[vol], STEPS, workers=12).assign(volume=vol, otsu=cuts[vol]))
    single += [{"volume": vol, "pred": io.pred_id(q), **confusion(np.asarray(io.read_tiff(q)) > 0, gt)}
               for q in PREDS[vol]]
res = add_scores(pd.concat(parts, ignore_index=True))
single = add_scores(pd.DataFrame(single))
res.to_csv(OUT / "scores.csv", index=False)
at_cut = res[res.cut == res.otsu]

ref = single.groupby("volume").Dice.agg(["mean", "max"]).T
ref.index = ["mean single prediction", "best single prediction (needs GT to know)"]
ref["mean"] = ref.mean(axis=1)
print("Dice with the GT. Reference: the single predictions")
display(ref)
table = at_cut.pivot(index=["op", "step"], columns="volume", values="Dice").reindex(["none", *OPS], level=0)
table["mean"] = table.mean(axis=1)
print("Otsu cut, then morphology")
display(table)
print("Extra and missed voxels, summed over the five tomograms")
display(at_cut.groupby(["op", "step"])[["extra voxels", "missed voxels"]].sum().reindex(["none", *OPS], level=0))

# %% [markdown]
# **What to take from this.** The threshold alone is already almost perfect and far above the best single
# prediction. **Every** morphology step lowers the Dice. Erosion is the worst: the rings are only 4 to 5
# voxels thick and one step takes a voxel from each side, so three steps remove nearly everything.
#
# ## 3. What it looks like
#
# A zoom on CryoET024. White tint = correct, orange = missed, blue = extra.

# %%
v = votes[SHOW]
gt = np.asarray(io.read_tiff(GT_FILES[SHOW])) > 0
z = int(gt.sum((1, 2)).argmax())        # slice with the most foreground
win = 160                               # and the densest 160 x 160 window in it
_, r, c = max((gt[z, r:r + win, c:c + win].sum(), r, c)
              for r in range(0, gt.shape[1] - win + 1, 16) for c in range(0, gt.shape[2] - win + 1, 16))
crop = np.s_[z, r:r + win, c:c + win]
img = grey01(np.asarray(io.read_tiff(ROOT / "image" / f"{SHOW}.tiff")[crop]))

fig, axes = plt.subplots(2, 3, figsize=(14, 9.6))
axes = axes.ravel()
axes[0].imshow(img, cmap="gray")
axes[0].set_title(f"{SHOW}, z = {z}: image")
for ax, (op, s) in zip(axes[1:], [("none", 0), ("erosion", 1), ("dilation", 1), ("opening", 2), ("closing", 2)]):
    ax.imshow(error_rgb(img, apply_op(v >= cuts[SHOW], op, s)[crop], gt[crop], correct=0.75), interpolation="nearest")
    d = at_cut[(at_cut.volume == SHOW) & (at_cut.op == op) & (at_cut.step == s)].Dice.item()
    ax.set_title(f"{'threshold only' if op == 'none' else f'{op} {s}'}, Dice {d:.3f} (whole volume)")
for ax in axes:
    clean(ax)
fig.tight_layout()
fig.savefig(OUT / "examples.png", dpi=100)
plt.show()

# %% [markdown]
# Erosion thins the rings, dilation adds a halo on both sides of each ring, opening loses the thinnest parts.
# Closing is nearly harmless but has nothing useful to fill.
#
# ## 4. Score against step
#
# Thick line: mean of the five tomograms. Thin lines: each tomogram. Left of 0: erosion or opening. Right of
# 0: dilation or closing.

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.6))
plot_curves(ax, at_cut, "Dice", "Dice with the GT after the Otsu cut (5 tomograms)", thin="volume")
ax.set_xticks(range(-3, 4))
ax.set_ylabel("Dice")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "dice_vs_step.png", dpi=110)
plt.show()

# %% [markdown]
# ## 5. Was the threshold right?
#
# Same score for every possible cut, averaged over the five tomograms. The black frame is the cut chosen
# without GT.

# %%
mean = res[res.op.isin(["none", "erosion", "dilation"])].groupby(["cut", "op", "step"], as_index=False).Dice.mean()
assert len(set(cuts.values())) == 1     # one frame is enough: same cut everywhere
fig, ax = plt.subplots(figsize=(8, 5))
plot_heat(ax, mean, "Dice", cuts[SHOW], "mean Dice over 5 tomograms")
fig.tight_layout()
fig.savefig(OUT / "cut_and_step.png", dpi=110)
plt.show()

untouched = res[res.op == "none"]
best = untouched.loc[untouched.groupby("volume").Dice.idxmax(), ["volume", "cut", "otsu", "Dice"]]
print("Best cut by GT against the Otsu cut:")
display(best.set_index("volume"))

# %% [markdown]
# ## 6. Conclusions
#
# 1. **Threshold only, no morphology.** The Otsu cut (4 of 8) is the best cut in all five tomograms and gives
#    Dice 0.98 to 0.99.
# 2. **Morphology only hurts after a good cut.** The structures are too thin. It helps only when the cut is
#    badly chosen: from 7 or 8 votes, one dilation brings some of the lost ring back, but never to the level
#    of a good cut.
#
# **Limits.** The predictions look like altered copies of the GT (see max's notebook), some missing voxels
# and others adding some. Such errors cancel out in a vote. Real models that share the same mistakes would
# not reach 0.98, so this number says more about how this dataset was made than about voting in general.

# %%
print(f"run time {time.time() - T0:.0f} s; files:", sorted(p.name for p in OUT.iterdir()))
