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
# # Threshold and morphology on the placenta votes (subject 1.8)
#
# **The question.** If we merge all predictions of a volume with a threshold chosen without ground truth
# (GT), and then erode or dilate the result, how close do we get to the GT?
#
# **The steps.**
#
# 1. Use all unique predictions and count, for each voxel, how many call it tissue (the votes).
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
# GT exists for WL011 and WL019 only. Each has 10 prediction files, two of which are identical; we keep one
# copy, so there are 9 voters. Tissue fills about 85% of these volumes, so the Dice on tissue is high for
# almost any mask. We show it, but the **Dice on the background** (`Dice bg`) separates good from bad better.
#
# **A bias to be open about.** An earlier notebook (`01_placenta_tissue_fraction_vs_n_predictions`) already
# showed that a low cut works best here. We still apply Otsu's rule as it is, the same as for the other two
# datasets, instead of picking a rule that we know would win.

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
pd.set_option("display.width", 200)
ROOT = paths.placenta_root()
OUT = paths.results("threshold_morphology", "placenta", user="sam")
PREDS = io.group_predictions(ROOT / "segmentations")
VOLUMES = ["WL011", "WL019"]
STEPS = [1, 2, 3, 4, 6, 8]
Z = 256                 # slice used for the pictures
print("outputs:", OUT)

# %% [markdown]
# ## 1. Votes and threshold
#
# Share of voxels (log scale) with 0 to 9 votes. The black line is the Otsu cut; everything to its right
# becomes tissue. No GT is used in this cell.

# %%
votes, cuts, kept = {}, {}, {}
for vol in VOLUMES:
    copies = {p for g in io.find_duplicates(PREDS[vol]) for p in g[1:]}
    kept[vol] = [p for p in PREDS[vol] if p not in copies]
    votes[vol] = sum((np.asarray(io.read_tiff(p)) > 0).astype(np.uint8) for p in kept[vol])  # one file at a time
    cuts[vol] = otsu_cut(np.bincount(votes[vol].ravel(), minlength=len(kept[vol]) + 1))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, vol in zip(axes, VOLUMES):
    plot_votes(ax, np.bincount(votes[vol].ravel(), minlength=len(kept[vol]) + 1), cuts[vol], vol)
axes[0].set_ylabel("% of voxels (log)")
fig.tight_layout()
fig.savefig(OUT / "votes_and_cut.png", dpi=100)
plt.show()

# %% [markdown]
# The rule picks **5 votes out of 9 or more** in both volumes, which is the plain majority.
#
# ## 2. Apply the operations and compare with the GT
#
# From here on we use the GT. Everything is computed on the full volumes.

# %%
gts = {vol: np.asarray(io.read_tiff(ROOT / "sample_groundtruth" / f"{vol}_gt.tif")) > 0 for vol in VOLUMES}
parts, single = [], []
for vol in VOLUMES:
    parts.append(sweep(votes[vol], gts[vol], cuts[vol], STEPS, workers=12).assign(volume=vol, otsu=cuts[vol]))
    single += [{"volume": vol, "pred": io.pred_id(p), **confusion(np.asarray(io.read_tiff(p)) > 0, gts[vol])}
               for p in kept[vol]]
res = add_scores(pd.concat(parts, ignore_index=True))
single = add_scores(pd.DataFrame(single))
res.to_csv(OUT / "scores.csv", index=False)
at_cut = res[res.cut == res.otsu]

print("Reference: the single predictions (the best one needs the GT to be known)")
display(single.groupby("volume")[["Dice bg", "Dice"]].agg(["mean", "max"]))
table = at_cut.pivot(index=["op", "step"], columns="volume", values=["Dice bg", "Dice", "extra voxels", "missed voxels"])
table = table.astype(float).reindex(["none", *OPS], level=0)
for c in ["extra voxels", "missed voxels"]:         # in millions, easier to read
    table[c] = table[c] / 1e6
print("Otsu cut, then morphology (voxels in millions)")
display(table)

# %% [markdown]
# **What to take from this.** After the threshold, the errors are almost all *missed* tissue and hardly any
# extra tissue. So growing the mask helps and shrinking it hurts: dilation improves the background Dice by
# more than 0.1 in both volumes. Closing helps too, but less, since it only fills gaps and narrow holes.
#
# ## 3. What it looks like
#
# Slice z = 256 of each volume. White tint = correct tissue, orange = missed tissue, blue = extra tissue.

# %%
fig, axes = plt.subplots(2, 5, figsize=(20, 8.6))
for row, vol in zip(axes, VOLUMES):
    img = grey01(io.read_tiff(ROOT / "image" / f"{vol}.tif")[Z])
    row[0].imshow(img, cmap="gray")
    row[0].set_title(f"{vol}: image")
    for ax, (op, s) in zip(row[1:], [("none", 0), ("erosion", 4), ("dilation", 4), ("closing", 4)]):
        ax.imshow(error_rgb(img, apply_op(votes[vol] >= cuts[vol], op, s)[Z], gts[vol][Z]), interpolation="nearest")
        d = at_cut[(at_cut.volume == vol) & (at_cut.op == op) & (at_cut.step == s)]["Dice bg"].item()
        ax.set_title(f"{'threshold only' if op == 'none' else f'{op} {s}'}, Dice bg {d:.3f} (whole volume)", fontsize=10)
for ax in axes.ravel():
    clean(ax)
fig.tight_layout()
fig.savefig(OUT / "examples.png", dpi=90)
plt.show()

# %% [markdown]
# With the threshold only, tissue is missing mostly along the borders. Dilation fills this band, at the price
# of some blue: it also grows where the border was already right.
#
# ## 4. Score against step
#
# Left of 0: erosion or opening. Right of 0: dilation or closing.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, vol in zip(axes, VOLUMES):
    plot_curves(ax, at_cut[at_cut.volume == vol], "Dice bg", f"{vol}, after the Otsu cut")
axes[0].set_ylabel("Dice on the background")
axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "dice_vs_step.png", dpi=110)
plt.show()

cleaned = at_cut[at_cut.op != "none"]
best_step = cleaned.loc[cleaned.groupby(["volume", "op"])["Dice bg"].idxmax(), ["volume", "op", "step", "Dice bg"]]
print("Best tested step per operation, picked with the GT:")
display(best_step.set_index(["volume", "op"]))

# %% [markdown]
# Dilation has an optimum: too few steps leave tissue out, too many fill the blood space. The best tested
# step is not the same in the two volumes (6 and 4), so a fixed step has to be a compromise.
#
# ## 5. Was the threshold right?
#
# Background Dice for every possible cut and every erosion/dilation step. The black frame is the cut chosen
# without GT.

# %%
fig, axes = plt.subplots(1, 2, figsize=(18, 5))
for ax, vol in zip(axes, VOLUMES):
    plot_heat(ax, res[res.volume == vol], "Dice bg", cuts[vol], f"{vol}: Dice on the background")
fig.tight_layout()
fig.savefig(OUT / "cut_and_step.png", dpi=100)
plt.show()

# %% [markdown]
# The best cell is in the row of **2 votes with no morphology at all**, in both volumes. Dilation after a cut
# of 5 repairs part of the damage of a cut that is too strict, but does not catch up: a low cut brings back
# tissue that some predictions actually saw, while dilation adds a blind rim everywhere. With the right cut,
# dilation and erosion both make it worse.
#
# ## 6. Conclusions
#
# 1. **Otsu's rule (5 of 9) is too strict here.** Background Dice is 0.73 (WL011) and 0.75 (WL019), because
#    the predictions mostly miss tissue, and in many places a majority of them miss it together.
# 2. **After that cut, dilate.** 4 steps give 0.84 and 0.87. Erosion and opening always hurt.
# 3. **A lower cut beats any morphology**: 2 votes reach 0.94 and 0.98. We know this only thanks to the GT.
#    To use it on the other 18 volumes we need a GT-free reason to go low, for example the image texture
#    inside what the mask calls background (see max's notebook).
#
# **Limits.** Two volumes only. The predictions look like altered copies of the GT that mostly remove tissue;
# with real models that also add tissue, a cut of 2 and a dilation would both be riskier. The GT itself has
# blocky artefacts.

# %%
print(f"run time {time.time() - T0:.0f} s; files:", sorted(p.name for p in OUT.iterdir()))
