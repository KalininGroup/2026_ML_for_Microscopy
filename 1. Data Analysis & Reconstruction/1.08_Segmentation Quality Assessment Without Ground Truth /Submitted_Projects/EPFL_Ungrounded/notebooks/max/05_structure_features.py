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
# # Structure features (T009): what the shape of a mask says on its own
#
# T009 adds cheap checks of the shape of each predicted mask (`src/hack/features/structure.py`): how many
# pieces it has, how many of them are small fragments, how many enclosed holes, how much of the volume it
# fills. Each check looks at one prediction only. It uses neither the ground truth nor the other predictions.
#
# **The aim** is to see what these checks can tell about a prediction without any reference, on all 67 ROIs
# (47 cryo-ET, 20 placenta), and where they fit next to the image scores (sam's edge score for placenta, the
# wall profile and the ring search for cryo-ET). The short answer: they recognise a kind of prediction
# (speckled or porous) very reliably, but they cannot say whether a piece is right, because they never look
# at the image. So they are flags, not a ranking.
#
# The ground truth (GT) appears only in the last section, as a check, after the conclusions are written.
#
# Before running it:
#
#     uv run python scripts/compute_features.py      # every ROI, about 40 min (placenta takes most of it)
#     uv run python scripts/evaluate.py --features results/<user>/features/features.parquet   # last section only

# %%
import os
import re
from pathlib import Path

# DATA_DIR and HACK_USER from CLAUDE.local.md when the kernel was started without them (e.g. VS Code).
_local = next((p / "CLAUDE.local.md" for p in [Path.cwd(), *Path.cwd().parents] if (p / "CLAUDE.local.md").exists()), None)
if _local:
    for k, v in re.findall(r"^(DATA_DIR|HACK_USER)=(.+)$", _local.read_text(), re.M):
        os.environ.setdefault(k, v.strip())

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi

from hack.common import paths
from hack.common.io import read_tiff
from hack.common.roi import gt_rois, load_roi
from hack.features.structure import DIRECTION, class_structure_features, fragment_map

SMALL = {"cryoet": 500, "placenta": 1000}  # fragment threshold in voxels, as in compute_features.py
STRUCT = list(DIRECTION)
COUNTS = ["n_components", "n_objects", "n_fragments", "n_tiny", "n_holes"]

feats = pd.read_parquet(paths.results("features", "features.parquet"))
feats = feats[feats["dup_of"] == feats["pred_id"]]  # identical files counted once
print(feats.groupby("dataset").agg(rois=("volume", "nunique"), predictions=("pred_id", "size")))

# %% [markdown]
# ## 1. What each feature measures
#
# Fragment threshold: 500 voxels in cryo-ET (a vesicle ring is about 1000-3000), 1000 in placenta.
# - `fg_fraction`: share of the volume labelled as foreground.
# - `n_components`: all connected pieces of the mask. `n_objects`: those of at least the threshold
#   (vesicles, or tissue blocks). `n_fragments`: those below it; `n_tiny`: below a tenth of it.
# - `frag_share`, `frag_voxel_share`: share of the pieces that are fragments, and share of the mask in them.
# - `largest_share`: share of the mask in its biggest piece. `obj_size_cv`: spread of the object sizes.
# - `n_holes`: pockets of background fully enclosed by the mask. `hole_voxel_share`: their volume.
# - `contrast`: the only one that looks at the image, |mean inside - mean outside| over the whole volume.
#
# Two ROIs without GT as examples, one row per prediction, in file order. Each column is coloured within the
# ROI, white = lowest, blue = highest.

# %%
def volume_table(volume: str):
    g = feats[feats["volume"] == volume]
    cols = ["pred_id", *STRUCT, "contrast"]
    fmt = {c: "{:.3f}" for c in cols if c != "pred_id"} | {c: "{:.0f}" for c in COUNTS}
    return (g[cols].sort_values("pred_id").style.hide(axis="index").format(fmt)
            .background_gradient(cmap="Blues", subset=cols[1:]).set_caption(volume))


EXAMPLES = {d: sorted(set(feats.loc[feats["dataset"] == d, "volume"]) - set(gt_rois(d)))[0]
            for d in ("cryoet", "placenta")}
for v in EXAMPLES.values():
    display(volume_table(v))

# %% [markdown]
# ## 2. Two kinds of prediction, in every ROI
#
# Each dot is one prediction: its fragment count against its hole count, both on a log scale (+1 so that zero
# shows). A prediction is called **speckled** when it has more than 10 times the median hole count of its ROI,
# plus 100. That rule uses nothing but the masks of the ROI.

# %%
med = feats.groupby("volume")["n_holes"].transform("median")
feats["speckled"] = feats["n_holes"] > 10 * med + 100

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, (dataset, g) in zip(axes, feats.groupby("dataset")):
    for flag, colour, name in [(False, "#257de0", "clean"), (True, "#f47230", "speckled")]:
        s = g[g["speckled"] == flag]
        ax.scatter(s["n_fragments"] + 1, s["n_holes"] + 1, s=18, alpha=0.6, color=colour, label=f"{name} ({len(s)})")
    ax.set(xscale="log", yscale="log", xlabel="n_fragments + 1", ylabel="n_holes + 1",
           title=f"{dataset}: {g['volume'].nunique()} ROIs, {len(g)} predictions")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
fig.tight_layout()
plt.show()

per_roi = feats.groupby(["dataset", "volume"])["speckled"].sum().groupby("dataset").value_counts().unstack(fill_value=0)
per_roi.columns = [f"ROIs with {c} speckled" for c in per_roi.columns]
display(per_roi)

# %% [markdown]
# **What it shows.** Cryo-ET splits into two groups with an empty gap between them: 94 speckled predictions with
# 200 to 5000 holes, and 282 clean ones with fewer than 30. Every one of the 47 ROIs has exactly 2 speckled
# predictions out of 8. Placenta has 1 to 4 porous predictions per ROI (43 of 196), with about 10 000 to 400 000
# holes. A split this regular is the recipe used to make the predictions, not something a set of real models
# would show. So these counts recognise how a prediction was made; they do not measure how good it is.

# %% [markdown]
# ## 3. Do the features only measure size?
#
# "Bigger is better" wins on this data and fails on real models (`docs/HANDOFF_3D.md`, section 6). So for each
# feature, within each ROI, the Spearman correlation with `fg_fraction`, then the median over the ROIs. Close
# to +1 or -1 means the feature mostly says how big the mask is.

# %%
def size_link(g):
    return g[STRUCT + ["contrast"]].corrwith(g["fg_fraction"], method="spearman")


link = feats.groupby(["dataset", "volume"]).apply(size_link).groupby("dataset").median().T.drop("fg_fraction")
display(link.style.format("{:+.2f}").background_gradient(cmap="RdBu", vmin=-1, vmax=1))

# %% [markdown]
# **What it shows.** In cryo-ET, `contrast` is almost only a size measure (-0.93): the smaller the mask, the
# higher its contrast, because a thin ring on dark membrane is darker on average than a thick one. `obj_size_cv`,
# `n_holes` and `frag_voxel_share` also follow size (about +/-0.7), partly because the speckled predictions are
# always the 2nd to 4th largest of the 8. In placenta every feature follows size a little (0.2 to 0.5), none strongly.

# %% [markdown]
# ## 4. Error maps over the image
#
# `fragment_map` marks voxels in pieces below the threshold and voxels in enclosed holes. Shown over the image,
# for the most speckled and the cleanest prediction of the same ROI, in ROIs without GT. Both panels show the
# **same slice and the same 128 x 128 window**: the slice and window where the speckled prediction has the most
# flagged voxels. Each voxel is drawn as one square, because most flagged pieces are a few voxels across and
# vanish when a whole 512 x 512 slice is shrunk to fit. Top row: the image and the prediction (yellow). Bottom
# row: the flagged voxels, red = in a hole, orange = in a fragment.
#
# Placenta volumes are too large for a full map in memory, so there the map is computed on a slab of 33
# slices around the middle: pieces cut by the slab edge look smaller there than they are.

# %%
WINDOW = 128


def show_maps(dataset, volume, slab=None):
    g = feats[feats["volume"] == volume]
    picks = [g.loc[g["n_holes"].idxmax(), "pred_id"], g.loc[g["n_holes"].idxmin(), "pred_id"]]
    roi = load_roi(dataset, volume)
    lo, hi = (0, None) if slab is None else (roi.image().shape[0] // 2 - slab, roi.image().shape[0] // 2 + slab + 1)
    image = np.asarray(roi.image()[lo:hi], dtype=np.float32)

    def flagged(pid):
        """Mask, and a map with 1 = fragment voxel, 2 = hole voxel."""
        mask = np.array(roi.prediction(pid)[lo:hi])
        hit = fragment_map(mask, SMALL[dataset]) > 0
        kind = np.where(hit & mask, 1, np.where(hit, 2, 0)).astype(np.uint8)  # fragments are foreground, holes not
        return mask, kind

    shown = [flagged(pid) for pid in picks]
    # slice and window: where the speckled prediction has the most flagged voxels
    k0 = shown[0][1] > 0
    z = int(k0.sum(axis=(1, 2)).argmax())
    density = ndi.uniform_filter(k0[z].astype(np.float32), WINDOW)
    half = WINDOW // 2
    y, x = np.unravel_index(density[half:-half, half:-half].argmax(), (density.shape[0] - WINDOW, density.shape[1] - WINDOW))
    win = (slice(y, y + WINDOW), slice(x, x + WINDOW))

    sl = image[z][win]
    colours = ListedColormap(["#f47230", "#c0392b"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    for col, (pid, (mask, kind)) in enumerate(zip(picks, shown)):
        row = g[g["pred_id"] == pid].iloc[0]
        for ax in axes[:, col]:
            ax.imshow(sl, cmap="gray", vmin=np.percentile(sl, 1), vmax=np.percentile(sl, 99), interpolation="nearest")
            ax.axis("off")
        axes[0, col].imshow(np.ma.masked_equal(mask[z][win], 0), cmap=ListedColormap(["#ffd400"]), alpha=0.45,
                            interpolation="nearest")
        axes[1, col].imshow(np.ma.masked_equal(kind[z][win], 0), cmap=colours, vmin=1, vmax=2, interpolation="nearest")
        n_frag, n_hole = int((kind[z][win] == 1).sum()), int((kind[z][win] == 2).sum())
        axes[0, col].set_title(f"{volume} prediction {pid}\n{row.n_fragments:.0f} fragments, {row.n_holes:.0f} holes "
                               "in the volume", fontsize=10)
        axes[1, col].set_title(f"in this window: {n_frag} fragment voxels, {n_hole} hole voxels", fontsize=10)
    fig.suptitle(f"slice {z + lo}, window y {y}-{y + WINDOW}, x {x}-{x + WINDOW}")
    fig.tight_layout()
    plt.show()


show_maps("cryoet", EXAMPLES["cryoet"])
show_maps("placenta", EXAMPLES["placenta"], slab=16)

# %% [markdown]
# **What the maps show** (one window of one slice each, so an illustration, not a proof).
# - Cryo-ET (CryoET001): both predictions label the same rings; the speckled one (352) draws them thicker and
#   ragged. Its flagged voxels are of two kinds: specks inside and between the vesicles, which sit on nothing in
#   the image (noise), and a cut arc of a real vesicle wall at the top right, on the dark membrane, which is
#   flagged in the clean prediction too. So a fragment is sometimes an error and sometimes a real piece of
#   vesicle; only the image tells which.
# - Placenta (WL001): the flagged fragments of the porous prediction 55 are islands of "tissue" in the smooth
#   intervillous space, which the image shows to be wrong. Its holes are pinholes: the median hole is a single
#   voxel, about 1000 per slice, salt-and-pepper noise rather than a model mistake. The count misses something
#   the image shows: 55 covers the bright structure at the bottom, which the clean prediction 12 only partly
#   labels.
#
# ## 5. What this means for the ranking
#
# 1. **Flags, not a ranking.** The counts reliably find speckled and porous predictions, but they cannot say
#    whether a piece is right: a fragment can be a real small vesicle, a hole can be a real gap. Only the image
#    can say that.
# 2. **Where they fit next to the image scores.**
#    - Placenta: sam's edge score already puts the porous masks last (WL011 035 and WL019 017, the masks with
#      about 400 000 holes). The flag adds nothing to the ranking there; it stays useful in the review queue.
#    - Cryo-ET: the gap the image scores leave is merged vesicles, which the wall-profile circle fit rejects.
#      `obj_size_cv` and `largest_share` point at merges, but they also follow size, so they need an image check
#      before they can be trusted.
#    - FIB-SEM (section 6): no image score exists yet, so the structure features are one of the inputs of T013,
#      next to the T011 checks.
# 3. **How to combine.** Use them as a penalty or a tie-break after the image scores ("speckled: push down, and
#    show it to a person"), not as a weighted term: a learned weight would learn the recipe above.
# 4. **The link to the image, next.** In cryo-ET, a fragment on a strong ring from sam's ring search
#    (`notebooks/sam/07_cryoet_lost_vesicles`) is a small vesicle, and one with no ring is noise; a large object
#    with several rings inside it is a merge. This needs the ring search moved from sam's notebook into `src/`,
#    which waits for sam.

# %% [markdown]
# ## 6. FIB-SEM: do the same features find the proofread label?
#
# FIB-SEM is different: `key.csv` comes with the data and says which of the four labels of an image is the
# proofread one, so it is training information we are allowed to use (the hidden test set is another 169
# images). For each of the 676 labels (169 images x 4 slots), the structure features of each class (1 GIS,
# 2 lamella, 3 cracks and holes, 4 vacuum; fragments below 50 pixels), cached after the first run (about
# 40 s). Then a simple test per feature: in each image, pick the slot with the highest (or lowest) value
# and count how often it is the proofread one. Chance is 25%.

# %%
cache = paths.results("features", "fibsem_structure.parquet")
if cache.exists():
    fib = pd.read_parquet(cache)
else:
    key = pd.read_csv(paths.fibsem_root() / "key.csv").set_index("image_id")
    rows = []
    for r in pd.read_csv(paths.fibsem_root() / "labels.csv").itertuples():
        lab = np.asarray(read_tiff(paths.fibsem_path(r.label), mmap=False))
        rows.append({"image_id": r.image_id, "slot": r.slot, "source": key.loc[r.image_id, r.slot]}
                    | class_structure_features(lab, small=50, classes=[1, 2, 3, 4]))
    fib = pd.DataFrame(rows)
    fib.to_parquet(cache, index=False)
fib["proof"] = fib["source"] == "proofread"
fcols = [c for c in fib.columns if c.startswith("c") and c[1].isdigit()]

res = []
for c in fcols:
    for sign, pick in [(1, "highest"), (-1, "lowest")]:
        hit = 0.0
        for _, g in fib.groupby("image_id"):
            v = sign * g[c].to_numpy()
            best = v == v.max()
            hit += g["proof"].to_numpy()[best].sum() / best.sum()  # ties share the credit
        res.append({"feature": c, "pick": pick, "accuracy": hit / fib["image_id"].nunique()})
res = pd.DataFrame(res).sort_values("accuracy", ascending=False)
display(res.head(10).style.hide(axis="index").format({"accuracy": "{:.1%}"})
        .bar(subset=["accuracy"], vmin=0.25, vmax=0.5, color="#9ecae1"))

# %% [markdown]
# Most features sit at 29-31%, near chance: the FIB-SEM labels are clean (typically one component per
# class, no holes), so there is little to count. The one rule that stands out is "least vacuum" (lowest
# `c4_fg_fraction`, 47%), then "least GIS" (lowest `c1_fg_fraction`, 40%). The plots below compare, within
# each image, each label's share with the median of its four labels. Below zero = less of that class than
# the other labels of the same image. They show where the rule comes from: model_1 and model_3 tend to draw
# more vacuum than the proofread label, model_2 about as little; model_2 draws more GIS, model_3 less.
# So each rule catches particular models: "least vacuum" sorts out model_1 and model_3, and against model_2
# it is close to a coin toss. That is a property of these three models, not of a good label: a picker built
# on it would learn the models, and T013 must test it with one model held out.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
fib["vacuum_vs_median"] = fib["c4_fg_fraction"] - fib.groupby("image_id")["c4_fg_fraction"].transform("median")
fib["gis_vs_median"] = fib["c1_fg_fraction"] - fib.groupby("image_id")["c1_fg_fraction"].transform("median")
for a, col, title in [(ax[0], "vacuum_vs_median", "vacuum share minus the image's median"),
                      (ax[1], "gis_vs_median", "GIS share minus the image's median")]:
    data = [fib.loc[fib["source"] == s, col] for s in ["proofread", "model_1", "model_2", "model_3"]]
    a.boxplot(data, tick_labels=["proofread", "model_1", "model_2", "model_3"], showfliers=False)
    a.axhline(0, color="grey", lw=0.5)
    a.set_title(title)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Last check against the ground truth
#
# Kept short on purpose. These 7 volumes (5 cryo-ET, 2 placenta) have 8-10 predictions each, the predictions
# are damaged copies of their GT, and the cryo-ET GT leaves out real vesicles. Nothing above was chosen from
# these numbers, and nothing should be tuned on them: they only say whether a feature runs backwards.
# `rho` is the Spearman correlation with the GT Dice within a volume, averaged over the volumes; `top1` counts
# the volumes where the feature's first pick is the best one.

# %%
ev = pd.read_csv(paths.results("eval", "eval_features.csv"))
ev = ev[ev["metric"] == "dice"]
check = ev.groupby(["dataset", "method"]).agg(rho=("rho", "mean"), top1=("top1", "sum"), volumes=("top1", "size"))
display(check["rho"].unstack("dataset").join(check["top1"].unstack("dataset").add_suffix(" top1"))
        .sort_values("cryoet", ascending=False).style.format("{:+.2f}", subset=["cryoet", "placenta"]))

# %% [markdown]
# It agrees with the sections above and changes nothing in them. No structure feature ranks well in both datasets
# or picks the best prediction in more than 1 volume of 5. The one high value, `fg_fraction` on placenta (+0.74),
# is the bigger-is-better trap of section 3.
