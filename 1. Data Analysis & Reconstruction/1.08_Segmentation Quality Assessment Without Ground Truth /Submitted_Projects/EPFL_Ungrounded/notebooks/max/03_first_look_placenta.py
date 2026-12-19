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
# # First look at the placenta sCT data (subject 1.8)
#
# **What the data is.** Each volume is a 512 x 512 x 512 block from a synchrotron X-ray CT (sCT) scan of
# placenta tissue. Synchrotron CT of soft tissue is usually done in propagation phase contrast, which shows
# up as dark and bright fringes along sharp interfaces; we see such fringes below. In the placenta, the
# fetal villous tree (branching tissue) floats in the intervillous space, which holds maternal blood. In
# the clearer volumes (gallery in section 1) we see exactly that: textured, bright-rimmed villus
# cross-sections surrounded by a darker, smooth space. So "tissue vs background" most likely means villous
# tissue (label 1) vs intervillous blood space (label 0). This is our reading, not something the
# organisers stated; section 3 checks it with a texture number.
#
# **What we do not know.** The TIFF files carry no voxel size, no unit and no acquisition details (checked
# in section 2). The intensities are float32 already rescaled to roughly 0-1. Do not quote physical sizes.
#
# **What the challenge asks.** For each volume there are up to 10 binary predictions from unknown models
# (the prediction id does not identify the model). Without ground truth (GT) we must produce:
# a quality score per prediction, a ranking per volume, error maps (where is a prediction wrong), and a
# strategy for which predictions or regions a human should review first. GT exists for 2 of the 20 volumes
# (WL011, WL019), which is what we can use to check a method.
#
# **How to read this notebook.** We follow one volume, WL011, through every file, look at the image, the GT
# and the predictions, measure them against the GT, and end with movies and a list of observations that
# could feed a scoring method. WL019 is used as a second check for the numbers.

# %%
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import tifffile
from IPython.display import Markdown, Video, display
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.stats import spearmanr

from hack.common import io, paths

T0 = time.time()
ROOT = paths.placenta_root()
OUT = paths.results("first_look", "placenta")
VOL = "WL011"   # the volume we follow
Z = 256         # central slice used for still images

# Colours: one fixed role each, used in every figure and movie.
C_GT = "#00b894"      # GT / prediction outline (aqua)
C_MISS = "#f47230"    # tissue in GT that the prediction misses (orange)
C_EXTRA = "#257de0"   # tissue in the prediction that GT does not have (blue)

pd.set_option("display.precision", 3)
print("data root :", ROOT)
print("outputs   :", OUT)

# %% [markdown]
# ## 1. How the folder is organised
#
# Three sub-folders: `image/` (one CT volume per sample), `segmentations/` (the predictions, named
# `<volume>_pred_<id>.tif`) and `sample_groundtruth/` (the GT, named `<volume>_gt.tif`). The table
# below lists all 20 volumes without loading any pixels: number of predictions, whether GT exists, and file
# sizes. Predictions are deflate-compressed, so their file size reflects how complex the mask is
# (a mask with many small blobs compresses worse).

# %%
for sub in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    files = sorted(sub.iterdir())
    print(f"{sub.name + '/':22s} {len(files):4d} files, e.g. {files[0].name}")

groups = io.group_predictions(ROOT / "segmentations")
gt_files = {p.name.split("_")[0]: p for p in sorted((ROOT / "sample_groundtruth").glob("*.tif"))}

t = time.time()
rows, dup_rows = [], []
for img_path in sorted((ROOT / "image").glob("*.tif")):
    vol = img_path.stem
    preds = groups.get(vol, [])
    dups = io.find_duplicates(preds)  # SHA-1 of every prediction file
    for g in dups:
        dup_rows.append({"volume": vol, "identical predictions": " = ".join(f"{io.pred_id(p):03d}" for p in g)})
    sizes = [p.stat().st_size / 1e6 for p in preds]
    rows.append({
        "volume": vol,
        "image MB": round(img_path.stat().st_size / 1e6),
        "n preds": len(preds),
        "n unique preds": len(preds) - sum(len(g) - 1 for g in dups),
        "pred ids": " ".join(f"{io.pred_id(p):03d}" for p in preds),
        "pred MB (min-max)": f"{min(sizes):.1f}-{max(sizes):.1f}",
        "has GT": vol in gt_files,
    })
inventory = pd.DataFrame(rows).set_index("volume")
print(f"hashed {sum(len(v) for v in groups.values())} prediction files in {time.time() - t:.1f} s")
display(inventory)
display(pd.DataFrame(dup_rows))

# %% [markdown]
# **What to take from this.** Every volume has exactly 10 predictions (200 in total) and the ids are spread
# over 1-200, so the id says nothing about which model made a prediction. Only WL011 and WL019 have GT.
# Hashing all 200 files finds the byte-identical pairs listed in the second table: these must be collapsed
# to one before computing any agreement between predictions, otherwise a pair of twins votes for itself.

# %% [markdown]
# **What the 20 volumes look like.** The central slice (z = 256) of every volume, each with its own
# 0.5-99.5 percentile grey window. Only one slice per file is read from the memory map.

# %%
fig, axes = plt.subplots(4, 5, figsize=(17, 14))
for ax, img_path in zip(axes.ravel(), sorted((ROOT / "image").glob("*.tif"))):
    mm = io.read_tiff(img_path)
    sl = np.asarray(mm[Z]); del mm
    lo, hi = np.percentile(sl, [0.5, 99.5])
    ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi)
    ax.set_title(img_path.stem + ("  (has GT)" if img_path.stem in gt_files else ""), fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(OUT / "all_volumes_central_slice.png", dpi=80)
plt.show()

# %% [markdown]
# **Look at how much the volumes differ.** Most (e.g. WL002, WL005, WL013-WL015, WL017, WL020) show sharp
# villus cross-sections, with bright rims and textured insides, in a darker smooth space. WL008 and WL019
# also contain large bright, almost uniform bodies. WL006 and WL007 look nothing like the others (a dense
# grainy texture with small dark spots), WL016 is mostly empty, and WL010 and WL011 are blurry and low in
# contrast. Unfortunately WL011, one of only two volumes with GT and the one we follow below, is one of the
# atypical blurry ones; WL019, the other GT volume, is typical. A scoring method checked only on WL011
# and WL019 may not transfer to WL006, WL007 or WL016.

# %% [markdown]
# ## 2. Following WL011 through every file
#
# The table gives shape, dtype, size and compression of the image, the GT and the 10 predictions
# (read from the TIFF header only). Below it, the full header of the image file: this is where a voxel
# size would be stored if there was one.

# %%
wl_files = [ROOT / "image" / f"{VOL}.tif", gt_files[VOL], *groups[VOL]]
info = pd.DataFrame([io.tiff_info(p) for p in wl_files])
info.insert(0, "file", [p.name for p in wl_files])
info.insert(1, "role", ["image", "ground truth"] + ["prediction"] * len(groups[VOL]))
display(info.drop(columns="path"))

with tifffile.TiffFile(wl_files[0]) as tf:
    page = tf.pages[0]
    print("pages:", len(tf.pages), "| ImageJ:", tf.is_imagej, "| OME:", tf.is_ome)
    for tag in page.tags.values():
        if tag.name not in ("StripOffsets", "StripByteCounts"):
            print(f"  {tag.name:26s} {tag.value}")

# %% [markdown]
# The header holds only the array shape (`ImageDescription`), a resolution of 1/1 with no unit, and the
# writer (`tifffile.py`). **There is no voxel size and no acquisition metadata**, so all sizes in this
# notebook are in voxels. The array axis order is (z, y, x).
#
# Now the value ranges. The image is memory-mapped: only the slices we touch are read from disk.

# %%
img = io.read_tiff(wl_files[0])
sample = np.asarray(img[::8])  # 64 of the 512 slices, enough for percentiles
pct = np.percentile(sample, [0, 0.5, 1, 50, 99, 99.5, 100])
print("image percentiles (0, 0.5, 1, 50, 99, 99.5, 100):", np.round(pct, 3))
LO, HI = pct[1], pct[5]   # display window for this volume
gt_mm = io.read_tiff(gt_files[VOL])
print("GT values:", np.unique(gt_mm[::16]), "| prediction values:", np.unique(io.read_tiff(groups[VOL][0])[::16]))
del sample

# %% [markdown]
# The image is float32 with values between about 0.03 and 0.98 (median 0.55, 99% of voxels between 0.30 and
# 0.69), so it was already rescaled by the organisers. GT and predictions are uint8 with values 0 and 1. In the figures, 1 is drawn as
# "tissue" (see section 3 for why).

# %% [markdown]
# ## 3. What the image and the GT look like
#
# Three orthogonal cuts through the centre of WL011: XY (one z slice), XZ and YZ. Top row: the raw image.
# Bottom row: the same with the GT outline in aqua, i.e. the border between label 1 and label 0.
#
# Look for: (1) the dark/bright double line crossing the volume, a phase-contrast fringe at a strong
# interface; (2) the smooth, featureless areas (label 0 in GT) versus the textured areas (label 1);
# (3) in the XY view, the top part of the GT outline is made of short straight vertical and horizontal
# segments: that is not anatomy, it is a blocky artefact inside the GT itself (zoomed in section 5).

# %%
def show(ax, a, title, lo=None, hi=None):
    ax.imshow(a, cmap="gray", vmin=LO if lo is None else lo, vmax=HI if hi is None else hi, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

cuts = {
    f"XY (z = {Z})": (np.asarray(img[Z]), np.asarray(gt_mm[Z]) > 0, "x", "y"),
    f"XZ (y = {Z})": (np.asarray(img[:, Z, :]), np.asarray(gt_mm[:, Z, :]) > 0, "x", "z"),
    f"YZ (x = {Z})": (np.asarray(img[:, :, Z]), np.asarray(gt_mm[:, :, Z]) > 0, "y", "z"),
}
fig, axes = plt.subplots(2, 3, figsize=(15, 10.4))
for j, (name, (im2, g2, xl, yl)) in enumerate(cuts.items()):
    show(axes[0, j], im2, f"{VOL} image, {name}")
    show(axes[1, j], im2, f"with GT outline, {name}")
    axes[1, j].contour(g2, [0.5], colors=C_GT, linewidths=0.7)
    for ax in axes[:, j]:
        ax.set_xlabel(xl); ax.set_ylabel(yl)
fig.tight_layout()
fig.savefig(OUT / "wl011_orthoviews_gt.png", dpi=110)
plt.show()

# %% [markdown]
# **Is label 1 the textured tissue?** If label 0 is blood space, the image should be smooth there. We
# measure a local standard deviation (7 x 7 window, in-plane) on 32 slices and compare inside label 1 and
# label 0 of the GT. The mean intensity barely differs between the two labels; the texture does.

# %%
TEX_Z = np.arange(0, 512, 16)  # slices used for the texture measure

def local_std(sl, size=7):
    sl = sl.astype(np.float32)
    m = ndimage.uniform_filter(sl, size)
    return np.sqrt(np.clip(ndimage.uniform_filter(sl * sl, size) - m * m, 0, None))

def texture_stack(image_mm):
    return np.stack([local_std(np.asarray(image_mm[z])) for z in TEX_Z])

tex11 = texture_stack(img)
gt_tex = np.asarray(gt_mm[TEX_Z]) > 0
im_tex = np.asarray(img[TEX_Z])
print(pd.DataFrame({
    "voxels (% of volume)": [100 * gt_tex.mean(), 100 * (~gt_tex).mean()],
    "mean intensity": [im_tex[gt_tex].mean(), im_tex[~gt_tex].mean()],
    "mean local std": [tex11[gt_tex].mean(), tex11[~gt_tex].mean()],
}, index=["GT label 1", "GT label 0"]).round(4))
del im_tex

# %% [markdown]
# Label 0 is about 2.5 times smoother than label 1 at the same mean brightness. That supports the reading
# "label 1 = textured villous tissue, label 0 = smooth (blood) space". It also gives a GT-free check for any
# prediction: the area it calls background should be smooth (used as `bg texture` in section 6). The
# absolute values differ from volume to volume (WL019 is sharper, so all its values are higher), so this
# check only makes sense when comparing predictions of the same volume.
#
# Before freeing the image we keep a 2x-downsampled copy (256^3, 67 MB) for the movies, then close the
# memory map.

# %%
img_small = np.asarray(img[::2])[:, ::2, ::2].copy()
img_xy = cuts[f"XY (z = {Z})"][0]
del img, cuts
print("kept for movies:", img_small.shape, img_small.dtype, f"{img_small.nbytes / 1e6:.0f} MB")

# %% [markdown]
# ## 4. The 10 predictions on the central slice
#
# One panel per prediction, all on slice z = 256, image in grey. Aqua line: the prediction's own outline.
# Orange: tissue that the GT has and the prediction misses. Blue: tissue the prediction adds that the GT
# does not have. The first panel is the GT for reference.
#
# Look for the kind of mistake, not just its size. Several are clearly artificial: square and round
# holes punched into the tissue, a smoothed or blurred copy of the GT, a noisy pattern of blobs, a
# shifted or deformed copy. That suggests the predictions are (at least partly) synthetic corruptions of a
# reference mask, which matters for how we score them.

# %%
def load_volume_preds(vol):
    """Read each prediction once (one at a time) and keep only what we need.

    sub: every 4th slice (128 x 512 x 512 bool) for the numbers; xy: slice Z; small: 2x-downsampled for movies.
    """
    out = {}
    for p in groups[vol]:
        m = io.read_tiff(p)  # compressed: decoded in full (134 MB), then reduced
        out[f"{io.pred_id(p):03d}"] = {
            "sub": np.asarray(m[::4]) > 0,
            "xy": np.asarray(m[Z]) > 0,
            "small": np.asarray(m[::2, ::2, ::2]) > 0,
        }
        del m
    return out

t = time.time()
gt_sub = np.asarray(gt_mm[::4]) > 0
gt_xy = np.asarray(gt_mm[Z]) > 0
gt_small = np.asarray(gt_mm[::2, ::2, ::2]) > 0
del gt_mm
P = load_volume_preds(VOL)
print(f"loaded {len(P)} predictions in {time.time() - t:.1f} s")

# %%
def error_rgb(image2d, pred2d, gt2d, lo=None, hi=None, alpha=0.55):
    """Grey image with missed tissue in orange and extra tissue in blue."""
    lo = LO if lo is None else lo; hi = HI if hi is None else hi
    g = np.clip((image2d - lo) / (hi - lo), 0, 1)
    rgb = np.repeat(g[..., None], 3, axis=2)
    for mask, hexcol in ((gt2d & ~pred2d, C_MISS), (pred2d & ~gt2d, C_EXTRA)):
        col = np.array([int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)])
        rgb[mask] = (1 - alpha) * rgb[mask] + alpha * col
    return rgb

fig, axes = plt.subplots(3, 4, figsize=(16, 12.4))
axes = axes.ravel()
show(axes[0], img_xy, "ground truth (outline)")
axes[0].contour(gt_xy, [0.5], colors=C_GT, linewidths=0.6)
for ax, (pid, d) in zip(axes[1:], P.items()):
    ax.imshow(error_rgb(img_xy, d["xy"], gt_xy), interpolation="nearest")
    ax.contour(d["xy"], [0.5], colors=C_GT, linewidths=0.4)
    ax.set_title(f"pred {pid}: tissue {100 * d['xy'].mean():.0f}% (GT {100 * gt_xy.mean():.0f}%)", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
for ax in axes[1 + len(P):]:
    ax.axis("off")
axes[-1].text(0, 0.6, "orange: missed tissue\nblue: extra tissue\naqua: outline", fontsize=12, va="top")
fig.tight_layout()
fig.savefig(OUT / "wl011_predictions_central_slice.png", dpi=100)
plt.show()

# %% [markdown]
# **What to see.** On this slice almost everything is orange: the predictions *remove* tissue relative to
# the GT and hardly ever add any (blue is rare). The removal comes in recognisable families:
#
# - **punched holes** (squares and discs cut out of the tissue): preds 010 and 171;
# - **smoothed / eroded copies** of the GT, with rounded outlines and lost thin tissue: preds 061 and 147;
# - **copies with patches of tissue dropped**: preds 128 and 149;
# - **noisy blob patterns** that ignore the anatomy: preds 035 and 073 (these two are the identical pair),
#   the only ones with a lot of blue (extra tissue);
# - **deformed copies**: pred 190 (the outline is shifted or warped, so it is wrong along almost every edge);
# - pred 039 is the closest to the GT; its main loss is the smooth, bar-filled area at the top of the slice.
#
# Note the top of the slice: nearly every prediction misses the GT tissue there. Section 5 shows why that
# region is suspicious in the GT itself.
#
# The same families appear in the other volumes (WL019 and WL001 were checked by eye while writing this).

# %% [markdown]
# ## 5. Blocky tile artefacts, in the GT and in a prediction
#
# Zoom on the top of slice z = 256 of WL011 (rows 0-140, columns 90-340). Left: the image. Middle: the GT,
# white = label 1. Right: pred 149. The GT is made of thin vertical and horizontal bars and rectangular
# holes in that area, with no matching structure in the image. That looks like the output of a patch-based
# model whose tiles disagree, which suggests the GT itself started as a model prediction and was only
# partly corrected. Predictions derived from it inherit the bars. Note also that the image in this crop is
# as smooth as the label-0 regions, yet the GT calls most of it tissue: the GT may simply be wrong here.
#
# The bottom row (WL019, rows 60-260, columns 0-300) shows a second kind: pred 175 has a ragged block made
# of horizontal streaks inside the large bright structure, which the GT does not have. Look also at the
# dark, smooth band on the left: it looks like blood space, the GT calls it tissue and pred 175 calls it
# background. There the prediction may be right and the GT wrong.

# %%
r0, r1, c0, c1 = 0, 140, 90, 340
fig, axes = plt.subplots(2, 3, figsize=(16, 7.6))
show(axes[0, 0], img_xy[r0:r1, c0:c1], f"{VOL} image, zoom")
axes[0, 1].imshow(gt_xy[r0:r1, c0:c1], cmap="gray", interpolation="nearest")
axes[0, 1].set_title(f"{VOL} GT (white = tissue)", fontsize=10)
axes[0, 2].imshow(P["149"]["xy"][r0:r1, c0:c1], cmap="gray", interpolation="nearest")
axes[0, 2].set_title(f"{VOL} pred 149", fontsize=10)

# WL019: one image slice from the memory map, the GT slice, one prediction slice.
img19 = io.read_tiff(ROOT / "image" / "WL019.tif")
img19_xy = np.asarray(img19[Z]); del img19
gt19_xy = np.asarray(io.read_tiff(gt_files["WL019"])[Z]) > 0
p175_xy = np.asarray(io.read_tiff(ROOT / "segmentations" / "WL019_pred_175.tif")[Z]) > 0
lo19, hi19 = np.percentile(img19_xy, [0.5, 99.5])
s0, s1, d0, d1 = 60, 260, 0, 300
show(axes[1, 0], img19_xy[s0:s1, d0:d1], "WL019 image, zoom", lo19, hi19)
axes[1, 1].imshow(gt19_xy[s0:s1, d0:d1], cmap="gray", interpolation="nearest")
axes[1, 1].set_title("WL019 GT", fontsize=10)
axes[1, 2].imshow(p175_xy[s0:s1, d0:d1], cmap="gray", interpolation="nearest")
axes[1, 2].set_title("WL019 pred 175", fontsize=10)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(OUT / "tile_artefacts_zoom.png", dpi=110)
plt.show()

# %% [markdown]
# **Why it matters.** Straight, axis-aligned edges are rare in tissue. A count of long straight horizontal
# or vertical label edges (or of label changes that line up across a fixed grid) is a cheap, GT-free error
# signal. It also warns us that the GT is not perfect, so Dice against it has a ceiling below 1 even for a
# good prediction.

# %% [markdown]
# ## 6. Numbers for WL011 and WL019
#
# Computed on every 4th z slice (128 of 512, 33 M voxels), which changes the values only in the third
# decimal. Columns:
#
# - `tissue %`: fraction of voxels the prediction calls tissue (GT: about 85% in both volumes);
# - `Dice GT`: Dice with the GT, on the tissue class (the usual number);
# - `Dice bg`: Dice on the background class (label 0), which is the small class here;
# - `extra %`: voxels called tissue by the prediction but not by GT, as % of the volume (false positives);
# - `missed %`: GT tissue the prediction misses, as % of GT tissue (false negatives);
# - `agreement`: mean Dice with the other predictions of the same volume, after removing duplicates
#   (a prediction is never compared with its twin), i.e. the simple GT-free consensus score;
# - `bg texture`: mean local standard deviation of the image inside what the prediction calls background;
#   lower means the background looks smooth.
#
# The first row, `GT`, puts the GT through the same measures as a reference (its `agreement` is its mean
# Dice with the unique predictions).

# %%
def dedup_map(vol):
    """pred id -> id of the copy we keep (itself if unique)."""
    keep_of = {f"{io.pred_id(p):03d}": f"{io.pred_id(p):03d}" for p in groups[vol]}
    for g in io.find_duplicates(groups[vol]):
        ids = [f"{io.pred_id(p):03d}" for p in g]
        for i in ids[1:]:
            keep_of[i] = ids[0]
    return keep_of

def score_table(vol, preds, gt_sub, tex):
    keep_of = dedup_map(vol)
    kept = [k for k in preds if keep_of[k] == k]
    gt_n = gt_sub.sum()
    sizes = {k: preds[k]["sub"].sum() for k in preds}
    rows = []
    for k, d in preds.items():
        m = d["sub"]
        others = [o for o in kept if o != keep_of[k]]
        dice_others = [2 * np.logical_and(m, preds[o]["sub"]).sum() / (sizes[k] + sizes[o]) for o in others]
        bg = ~m[::4]  # slices 0, 16, 32, ... match TEX_Z
        rows.append({
            "pred": k,
            "duplicate of": "" if keep_of[k] == k else keep_of[k],
            "tissue %": 100 * m.mean(),
            "Dice GT": io.dice(m, gt_sub),
            "Dice bg": io.dice(~m, ~gt_sub),
            "extra %": 100 * np.logical_and(m, ~gt_sub).mean(),
            "missed %": 100 * np.logical_and(~m, gt_sub).sum() / gt_n,
            "agreement": float(np.mean(dice_others)),
            "bg texture": float(tex[bg].mean()),
        })
    gt_row = {
        "pred": "GT", "duplicate of": "", "tissue %": 100 * gt_sub.mean(), "Dice GT": 1.0, "Dice bg": 1.0,
        "extra %": 0.0, "missed %": 0.0,
        "agreement": float(np.mean([2 * np.logical_and(gt_sub, preds[o]["sub"]).sum() / (gt_n + sizes[o]) for o in kept])),
        "bg texture": float(tex[~gt_sub[::4]].mean()),
    }
    return pd.DataFrame([gt_row] + rows).set_index("pred"), kept

def spearman_lines(tab, kept):
    t = tab.loc[kept]
    out = {}
    for col in ["agreement", "tissue %", "bg texture"]:
        out[col] = spearmanr(t[col], t["Dice GT"]).statistic
    return out

t = time.time()
tab11, kept11 = score_table(VOL, P, gt_sub, tex11)
print(f"{VOL}: {time.time() - t:.1f} s")
display(tab11.sort_values("Dice GT", ascending=False))

# %% [markdown]
# WL019 goes through the same steps (its image is only touched for the 32 texture slices, through the
# memory map).

# %%
t = time.time()
img19 = io.read_tiff(ROOT / "image" / "WL019.tif")
tex19 = texture_stack(img19); del img19
gt19_mm = io.read_tiff(gt_files["WL019"])
gt19_sub = np.asarray(gt19_mm[::4]) > 0; del gt19_mm
P19 = load_volume_preds("WL019")
tab19, kept19 = score_table("WL019", P19, gt19_sub, tex19)
print(f"WL019: {time.time() - t:.1f} s")
display(tab19.sort_values("Dice GT", ascending=False))

# %%
rho = pd.DataFrame({VOL: spearman_lines(tab11, kept11), "WL019": spearman_lines(tab19, kept19)}).T
rho.columns = [f"Spearman(Dice GT, {c})" for c in rho.columns]
print("Rank correlation with Dice to GT, over the deduplicated predictions (n = %d and %d):" % (len(kept11), len(kept19)))
display(rho.round(2))

# Dice that a mask of the same size would get by pure chance (placed at random): 2 p g / (p + g).
blob = tab11.loc["035"]
p_, g_ = blob["tissue %"] / 100, gt_sub.mean()
print(f"pred 035 (noise blobs): Dice GT {blob['Dice GT']:.3f}, chance level for its size {2 * p_ * g_ / (p_ + g_):.3f}, "
      f"Dice bg {blob['Dice bg']:.3f}")

# %% [markdown]
# **Reading the tables.**
#
# - `extra %` is exactly 0 for 6 of the 10 predictions in each volume: these predictions are strict subsets
#   of the GT. Errors here are overwhelmingly *missing* tissue. For a strict subset, Dice is a monotonic
#   function of its size, so ranking those by `tissue %` ranks them exactly by Dice.
# - **Tissue Dice is inflated** because tissue fills 85% of the volume. The noise-blob prediction 035 ranks
#   third by tissue Dice (0.89), only a little above the chance level printed above. Its background Dice
#   (0.53) is second lowest in WL011, and its twin pair in WL019 (017 = 030) has the lowest background Dice
#   there. Scoring the small class (background) separates good from bad much better.
# - The consensus score `agreement` singles out the worst prediction of WL011 (190) clearly but mixes up the
#   middle: smooth copies (061, 147) agree with everyone, the noise blobs and the holed copies are
#   penalised, and in both volumes the best prediction by Dice is only third by agreement.
# - `bg texture` should go down as quality goes up (negative Spearman): a prediction that throws away
#   textured tissue puts texture into its background. The GT row shows the level to expect.
# - The GT agrees with the predictions more than any prediction does (`agreement` of the GT row is the
#   highest in both volumes). That is what you would expect if the predictions were derived from it.
#
# The scatter shows the consensus score against the true Dice for both volumes (duplicates removed).

# %%
fig, ax = plt.subplots(figsize=(6.4, 4.8))
for (name, tab, kept, col) in [(VOL, tab11, kept11, "#257de0"), ("WL019", tab19, kept19, "#f47230")]:
    t = tab.loc[kept]
    ax.scatter(t["agreement"], t["Dice GT"], s=60, color=col, edgecolor="white", linewidth=1.5,
               label=f"{name} (Spearman {spearmanr(t['agreement'], t['Dice GT']).statistic:.2f})", zorder=3)
    worst = t["Dice GT"].idxmin()
    ax.annotate(f"{name} pred {worst}", (t.loc[worst, "agreement"], t.loc[worst, "Dice GT"]),
                textcoords="offset points", xytext=(8, 0), fontsize=9, color="#444444", va="center")
ax.set_xlabel("agreement (mean Dice with the other predictions)")
ax.set_ylabel("Dice with GT")
ax.grid(color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Consensus score vs true quality (one dot per unique prediction)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "agreement_vs_dice.png", dpi=110)
plt.show()

# %% [markdown]
# ## 7. Where the predictions disagree, and where they are wrong
#
# Left: slice z = 256 with the GT outline. Middle: for every voxel, the fraction of the 9 unique
# predictions that call it tissue (white = none, dark blue = all). Right: the fraction of those
# predictions that are wrong at that voxel compared with the GT (white = all correct, dark orange = all
# wrong).
#
# Compare the middle and right panels. Wherever the predictions disagree (pale blue), some of them are
# wrong, so a disagreement map is already a usable error map. The exception is where they are wrong
# *together*: dark orange inside pale blue, i.e. voxels that (almost) every prediction calls background but
# the GT calls tissue. On this slice that is mainly the smooth, bar-filled area at the top, where the GT
# itself is doubtful (section 5). No consensus method can flag those, and they may not be errors at all.

# %%
frac_tissue = np.mean([P[k]["xy"] for k in kept11], axis=0)
frac_wrong = np.mean([P[k]["xy"] != gt_xy for k in kept11], axis=0)
fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
show(axes[0], img_xy, f"{VOL} z = {Z}, GT outline")
axes[0].contour(gt_xy, [0.5], colors=C_GT, linewidths=0.6)
im1 = axes[1].imshow(frac_tissue, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
axes[1].set_title(f"fraction of {len(kept11)} unique predictions calling tissue", fontsize=10)
im2 = axes[2].imshow(frac_wrong, cmap="Oranges", vmin=0, vmax=1, interpolation="nearest")
axes[2].set_title("fraction of predictions wrong vs GT", fontsize=10)
for ax, im_ in ((axes[1], im1), (axes[2], im2)):
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im_, ax=ax, fraction=0.046, pad=0.02)
fig.tight_layout()
fig.savefig(OUT / "wl011_agreement_vs_error.png", dpi=110)
plt.show()

# %% [markdown]
# The same idea in numbers, over the 128 sampled slices. We build a consensus mask by voting: a voxel is
# tissue if at least `k` of the unique predictions say so. `k = 1` is the union, `k = 5` (of 9) the
# majority. Because the predictions mostly *remove* tissue, the best consensus should be a low threshold,
# close to the union, not the majority.

# %%
def vote_table(preds, kept, gt_sub):
    votes = np.sum([preds[k]["sub"] for k in kept], axis=0, dtype=np.uint8)
    rows = [{"k (min votes)": k, "consensus tissue %": 100 * (votes >= k).mean(), "Dice GT": io.dice(votes >= k, gt_sub)}
            for k in range(1, len(kept) + 1)]
    unanimous = (votes == 0) | (votes == len(kept))
    return pd.DataFrame(rows).set_index("k (min votes)"), votes, unanimous

vt11, votes11, unan11 = vote_table(P, kept11, gt_sub)
vt19, votes19, unan19 = vote_table(P19, kept19, gt19_sub)
display(pd.concat({VOL: vt11, "WL019": vt19}, axis=1).round(3))

maj11 = votes11 > len(kept11) / 2
print(f"{VOL}: all unique predictions agree on {100 * unan11.mean():.1f}% of voxels; "
      f"there the majority is wrong on {100 * (maj11 != gt_sub)[unan11].mean():.1f}% of voxels, "
      f"elsewhere on {100 * (maj11 != gt_sub)[~unan11].mean():.1f}%.")
print(f"{VOL}: share of all majority-vote errors that sit in disputed voxels: "
      f"{100 * (maj11 != gt_sub)[~unan11].sum() / (maj11 != gt_sub).sum():.0f}%")

# %% [markdown]
# ## 8. Movies
#
# Both movies run through z in steps of 2 voxels (256 frames, 12 frames per second, about 21 s), at half
# resolution (256 x 256 per panel). Grey levels use the 0.5-99.5 percentile window of the volume.
#
# **Movie 1: WL011 through z with the GT outline (aqua).** Watch how the outline follows the smooth
# regions as they open and close from slice to slice, and how in some stretches of z it turns into
# straight bars and rectangles (the GT tile artefacts).

# %%
def to_u8(a, lo=LO, hi=HI):
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)

def outline(mask2d):
    return mask2d & ~ndimage.binary_erosion(mask2d, border_value=1)

try:
    FONT = ImageFont.load_default(size=13)
except TypeError:
    FONT = ImageFont.load_default()

def label(frame, text, xy=(4, 2)):
    im = Image.fromarray(frame)
    ImageDraw.Draw(im).text(xy, text, fill=(255, 255, 255), font=FONT, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)

def write_movie(path, frames, fps=12):
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=5, macro_block_size=16) as w:
        for f in frames:
            w.append_data(f)
    print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB")

def frames_gt():
    for i in range(img_small.shape[0]):
        rgb = np.repeat(to_u8(img_small[i])[..., None], 3, axis=2)
        rgb[outline(gt_small[i])] = hex_rgb(C_GT)
        yield label(rgb, f"{VOL}  z = {2 * i}")

t = time.time()
movie1 = OUT / "wl011_z_scroll_gt_outline.mp4"
write_movie(movie1, frames_gt())
print(f"{time.time() - t:.1f} s")
Video(str(movie1), embed=True, width=512, html_attributes="controls loop")

# %% [markdown]
# **Movie 2: image, GT, best and worst prediction side by side.** Best and worst are chosen by Dice with
# the GT among the unique predictions. In the two prediction panels, aqua is the prediction outline,
# orange the GT tissue it misses and blue the tissue it adds. Watch whether the errors of the worst one are
# spread along all edges (a shifted or deformed mask) or concentrated in patches.

# %%
best = tab11.loc[kept11, "Dice GT"].idxmax()
worst = tab11.loc[kept11, "Dice GT"].idxmin()
W = img_small.shape[1]
HEAD = 32

def panel_err(i, pred_small):
    rgb = (error_rgb(img_small[i], pred_small[i], gt_small[i]) * 255).astype(np.uint8)
    rgb[outline(pred_small[i])] = hex_rgb(C_GT)
    return rgb

titles = ["image", "ground truth",
          f"best: pred {best} (Dice {tab11.loc[best, 'Dice GT']:.2f})",
          f"worst: pred {worst} (Dice {tab11.loc[worst, 'Dice GT']:.2f})"]

def frames_side():
    for i in range(img_small.shape[0]):
        g = np.repeat(to_u8(img_small[i])[..., None], 3, axis=2)
        gtp = g.copy(); gtp[outline(gt_small[i])] = hex_rgb(C_GT)
        row = np.concatenate([g, gtp, panel_err(i, P[best]["small"]), panel_err(i, P[worst]["small"])], axis=1)
        for j in (1, 2, 3):
            row[:, j * W - 1] = 255  # thin white separators between panels
        head = Image.new("RGB", (row.shape[1], HEAD), (20, 20, 20))
        d = ImageDraw.Draw(head)
        for j, txt in enumerate(titles):
            d.text((j * W + 4, 2), txt, fill=(255, 255, 255), font=FONT)
        d.text((4, 17), f"{VOL}  z = {2 * i}", fill=(180, 180, 180), font=FONT)
        yield np.concatenate([np.asarray(head), row], axis=0)

t = time.time()
movie2 = OUT / "wl011_side_by_side_best_worst.mp4"
write_movie(movie2, frames_side())
print(f"{time.time() - t:.1f} s")
Video(str(movie2), embed=True, width=1024, html_attributes="controls loop")

# %% [markdown]
# ## 9. What the challenge asks vs what we have
#
# | challenge asks for | what the data gives us | first consequence |
# |---|---|---|
# | a quality score per prediction | 20 volumes x 10 binary predictions, models unknown; GT for 2 volumes | any score must be GT-free; WL011 and WL019 (n = 9 unique predictions each) are the only check, so a learned scorer would be trained on very little |
# | a ranking per volume | predictions within a volume share the same image, so comparing them with each other is natural | consensus and size-based scores are cheap and already rank well; deduplicate first |
# | error maps | voxel-wise disagreement between predictions, image texture | disagreement marks most errors; texture inside "background" marks removed tissue; straight edges mark tile artefacts |
# | review prioritisation | file-level facts (size, duplicates) and the maps above | flag predictions with low agreement, odd shapes (punched holes, blobs, bars) or textured background first |
# | (implicit) a trustworthy reference | GT that itself has blocky tiles and rectangular holes, and calls some smooth, blood-space-like areas tissue | Dice to GT has a ceiling below 1; treat the GT as "good", not perfect |
#
# The observations below are computed from the tables above, so they stay correct if the data changes.

# %%
preds11, preds19 = tab11.drop(index="GT"), tab19.drop(index="GT")
n_subset11 = int((preds11["extra %"] == 0).sum())
n_subset19 = int((preds19["extra %"] == 0).sum())
chance035 = 2 * p_ * g_ / (p_ + g_)
best_k11 = vt11["Dice GT"].idxmax()
best_k19 = vt19["Dice GT"].idxmax()
obs = f"""
**Observations that could feed a scoring method**

1. **Errors are almost all missing tissue.** {n_subset11}/10 predictions in {VOL} and {n_subset19}/10 in WL019
   add no tissue at all outside the GT (`extra %` = 0). Predicted tissue ranges from {preds11['tissue %'].min():.0f}% to
   {preds11['tissue %'].max():.0f}% against {100 * gt_sub.mean():.0f}% in the GT. As a result, plain size (`tissue %`) ranks the unique
   predictions with Spearman {rho.iloc[0, 1]:.2f} ({VOL}) and {rho.iloc[1, 1]:.2f} (WL019) against Dice.
2. **The right consensus is close to the union, not the majority.** The voting mask that best matches the GT needs only
   k = {best_k11} ({VOL}, Dice {vt11['Dice GT'].max():.3f}) and k = {best_k19} (WL019, Dice {vt19['Dice GT'].max():.3f}) votes out of 9, while the
   majority vote reaches only {vt11.loc[5, 'Dice GT']:.3f} and {vt19.loc[5, 'Dice GT']:.3f}. A low-threshold vote is a good stand-in reference
   for the 18 volumes without GT.
3. **Mean pairwise agreement ranks fairly well but not perfectly**: Spearman with Dice {rho.iloc[0, 0]:.2f} ({VOL}) and
   {rho.iloc[1, 0]:.2f} (WL019). Duplicates exist in {len(set(r['volume'] for r in dup_rows))} volumes and must be collapsed first. Tissue Dice
   itself is a weak target: the noise-blob pred 035 gets {blob['Dice GT']:.2f} against a chance level of {chance035:.2f} for its size,
   while its background Dice is {blob['Dice bg']:.2f}. Scoring the small class (background) is more telling.
4. **Texture is an image-based check**: GT tissue is about {tex11[gt_tex].mean() / tex11[~gt_tex].mean():.1f}x as textured as GT background
   in {VOL}. The texture inside a prediction's background ranks quality with Spearman {rho.iloc[0, 2]:.2f} ({VOL}) and
   {rho.iloc[1, 2]:.2f} (WL019) (negative is the expected sign).
5. **Disagreement is a usable error map.** In {VOL} all unique predictions agree on {100 * unan11.mean():.0f}% of voxels; the
   remaining {100 * (1 - unan11.mean()):.0f}% hold {100 * (maj11 != gt_sub)[~unan11].sum() / (maj11 != gt_sub).sum():.0f}% of the majority-vote errors. The rest sit where all
   predictions agree against the GT, e.g. the smooth, bar-filled area of slice 256 where the GT itself is doubtful.
   Since "disputed" covers most of the volume, the graded vote fraction (how many predictions dissent) is the
   useful map, not the binary disputed/unanimous split.
"""
display(Markdown(obs))

# %% [markdown]
# **Open questions.**
#
# - Are the predictions real model outputs, synthetic corruptions of a reference, or both? The punched
#   squares and discs and the noise blobs look synthetic. If they are, recognising the corruption type
#   (holes, smoothing, noise, shift) may be the most direct route to a score.
# - Is label 1 really villous tissue and label 0 the intervillous (blood) space? The texture numbers agree,
#   but someone with placenta anatomy should confirm on a few slices.
# - The voxel size is not in the files. Ask the organisers if physical sizes are needed (they are not for
#   ranking).
#
# **Files written by this notebook** (under `results/max/first_look/placenta/`, not in git): the PNG
# figures shown above and the two movies.

# %%
for p in sorted(OUT.iterdir()):
    print(f"{p.name:45s} {p.stat().st_size / 1e6:6.2f} MB")
print(f"\nnotebook run time: {time.time() - T0:.0f} s")
