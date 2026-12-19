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
# # First look at the CryoET synaptic vesicle data (subject 1.8)
#
# This notebook is for a teammate who has never opened this dataset. It follows one tomogram
# through every file, shows what the eight predictions and the ground truth look like, and
# ends with a few numbers that could feed a quality score that does not need ground truth.
#
# ## What cryo-ET is, in short
# - **Cryo-electron tomography (cryo-ET)**: a frozen-hydrated sample (here, a piece of a neuron
#   around a synapse) is imaged in a transmission electron microscope while the stage is tilted,
#   typically from about -60 to +60 degrees. This gives a *tilt series* of 2D projections, which
#   is then *reconstructed* into a 3D volume, the *tomogram*.
# - **Low contrast and noise**: the electron dose must stay low so that the frozen sample is not
#   destroyed, so each tomogram is very noisy. Dense material (membranes, proteins) scatters more
#   electrons and usually appears *darker* in a raw reconstruction; we check this below.
# - **Missing wedge**: because the stage cannot tilt to 90 degrees, part of the information is
#   never recorded. In practice objects look stretched and blurred along Z (the beam direction),
#   and membranes that run parallel to the XY plane (the top and bottom of a vesicle) are faint.
# - **Thin Z**: the sample is a thin slab, so the volumes here have only 25 to 135 slices in Z
#   against 512 x 512 pixels in XY.
#
# ## What synaptic vesicles look like
# Synaptic vesicles are small, roughly spherical membrane bags that store neurotransmitter, about
# 40 nm across in the literature (we did not measure this here). In a tomogram slice each vesicle
# shows up as a small dark **ring** (its membrane cut by the slice), with a lighter lumen inside.
# The labels in this dataset follow that: they mark the **membrane shell**, not a filled ball.
#
# ## What the challenge asks
# For every tomogram we get eight binary predictions from unknown models, and ground truth for only
# five tomograms. We must deliver, without ground truth: a **quality score per prediction**, a
# **ranking per volume**, **error maps** (where a prediction is probably wrong) and a
# **review-prioritisation strategy** (what a human should check first). The five ground-truth
# volumes let us check whether a score works.
#
# Things we are not sure about are marked as such below.

# %%
import time

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from IPython.display import Video, display
from scipy import ndimage as ndi
from scipy.stats import spearmanr

from hack.common import io, paths

T0 = time.time()
ROOT = paths.cryoet_root()
IMG_DIR, SEG_DIR, GT_DIR = ROOT / "image", ROOT / "segmentations", ROOT / "sample_groundtruth"
OUT = paths.results("first_look", "cryoet")
PREDS = io.group_predictions(SEG_DIR)
GT_VOLS = sorted(p.name.replace("_gt.tiff", "") for p in GT_DIR.glob("*_gt.tiff"))

# Colours used throughout (chosen to stay distinguishable for colour-blind readers):
GT_RGB = np.array([0, 184, 148])  # aqua: ground truth
TP_RGB = np.array([235, 235, 235])  # near white: prediction and GT agree
FP_RGB = np.array([244, 114, 48])  # orange: prediction says vesicle, GT does not
FN_RGB = np.array([106, 171, 241])  # light blue: GT says vesicle, prediction missed it

pd.set_option("display.precision", 3)
print("data root:", ROOT)
print("results go to:", OUT)
print(f"{len(list(IMG_DIR.glob('*.tif*')))} tomograms, "
      f"{sum(len(v) for v in PREDS.values())} predictions, {len(GT_VOLS)} GT volumes: {GT_VOLS}")


# %%
def stretch(img, lo=None, hi=None, p=(1, 99)):
    """Map intensities to 0..1 with a percentile contrast stretch."""
    img = np.asarray(img, dtype=np.float32)
    if lo is None or hi is None:
        lo, hi = np.percentile(img, p)
    return np.clip((img - lo) / (hi - lo + 1e-12), 0, 1)


def gray_rgb(img01):
    return np.repeat((img01[..., None] * 255), 3, axis=-1).astype(np.float32)


def overlay(img01, mask, rgb=GT_RGB, alpha=0.65):
    """Grey image with a coloured mask on top (uint8 RGB)."""
    out = gray_rgb(img01)
    m = np.asarray(mask) > 0
    out[m] = (1 - alpha) * out[m] + alpha * rgb
    return out.astype(np.uint8)


def error_overlay(img01, pred, gt, alpha=0.8):
    """Grey image with TP (white), FP (orange) and FN (blue) voxels."""
    out = gray_rgb(img01)
    p, g = np.asarray(pred) > 0, np.asarray(gt) > 0
    for m, rgb in [(p & g, TP_RGB), (p & ~g, FP_RGB), (~p & g, FN_RGB)]:
        out[m] = (1 - alpha) * out[m] + alpha * rgb
    return out.astype(np.uint8)


def pid(p):
    return f"pred_{io.pred_id(p):03d}"


# %% [markdown]
# ## 1. How the files are organised
#
# The data root has three folders:
# - `image/CryoET###.tiff`: the tomograms, float32, one file per tomogram.
# - `segmentations/CryoET###_pred_###.tif`: the binary predictions, eight per tomogram. The number
#   after `pred_` is unique over the whole dataset (1 to 376) and does **not** tell which model made it.
# - `sample_groundtruth/CryoET###_gt.tiff`: ground truth for five tomograms only.
#
# We follow **CryoET024** through every file: it has ground truth and the most vesicles of the five,
# so differences between predictions are easy to see. The table below lists its ten files, read from
# the TIFF headers only (no pixels loaded).

# %%
VOL = "CryoET024"
files = [IMG_DIR / f"{VOL}.tiff", *PREDS[VOL], GT_DIR / f"{VOL}_gt.tiff"]
info = pd.DataFrame([io.tiff_info(p) for p in files])
info.insert(0, "file", [p.name for p in files])
info.insert(1, "role", ["image"] + ["prediction"] * len(PREDS[VOL]) + ["ground truth"])
info = info.drop(columns="path")
info

# %% [markdown]
# The image is stored uncompressed (so `read_tiff` can memory-map it), while the masks are
# deflate-compressed and tiny (a few hundred kB) because they are almost all zeros.
#
# **Is there a voxel size?** The next cell prints the resolution tags of the image and of one mask.
# `XResolution = (1, 1)` with `ResolutionUnit = 1` (no unit) means the voxel size was **not stored**;
# the `ImageDescription` only holds the array shape. So all sizes in this notebook are in voxels.

# %%
for p in [files[0], files[1]]:
    with tifffile.TiffFile(p) as tf:
        tags = tf.pages[0].tags
        print(p.name, {k: tags[k].value for k in ["XResolution", "YResolution", "ResolutionUnit",
                                                   "ImageDescription", "Software"] if k in tags})

# %% [markdown]
# ### Inventory of all 47 tomograms (headers only)
# Z depth varies a lot between tomograms (25 to 135 slices); XY is always 512 x 512. Every tomogram
# has exactly eight predictions with the same shape as the image.

# %%
rows = []
for img_path in sorted(IMG_DIR.glob("*.tif*")):
    vol = img_path.stem
    ti = io.tiff_info(img_path)
    pred_shapes = {io.tiff_info(p)["shape"] for p in PREDS.get(vol, [])}
    rows.append({"tomogram": vol, "z": ti["shape"][0], "y": ti["shape"][1], "x": ti["shape"][2],
                 "image_mb": round(ti["mb"], 1), "n_preds": len(PREDS.get(vol, [])),
                 "preds_match_shape": pred_shapes == {ti["shape"]}, "has_gt": vol in GT_VOLS})
inv = pd.DataFrame(rows)
print(inv[["z", "image_mb", "n_preds"]].describe().loc[["min", "50%", "max"]].to_string())
print("all predictions match the image shape:", inv["preds_match_shape"].all())
print("tomograms with GT:", inv.loc[inv.has_gt, "tomogram"].tolist())
with pd.option_context("display.max_columns", 60):
    display(inv.set_index("tomogram").T)

# %% [markdown]
# ## 2. Load the followed tomogram
# One image (about 110 MB in RAM), its ground truth and its eight predictions (as booleans,
# 28 MB each) fit easily in memory. We print the value ranges: the image is float32 with values
# around 0.1 to 0.3 (the unit is unknown; it is already normalised in some way), the masks are 0/1.

# %%
img = np.asarray(io.read_tiff(IMG_DIR / f"{VOL}.tiff"))
gt = np.asarray(io.read_tiff(GT_DIR / f"{VOL}_gt.tiff")) > 0
preds = {pid(p): np.asarray(io.read_tiff(p)) > 0 for p in PREDS[VOL]}
NZ = img.shape[0]
LO, HI = np.percentile(img[::4], (1, 99))  # one contrast stretch for the whole volume
print(f"image {img.shape} {img.dtype}: min {img.min():.3f}, 1% {LO:.3f}, "
      f"median {np.median(img[::4]):.3f}, 99% {HI:.3f}, max {img.max():.3f}")
print(f"mask values: GT {np.unique(io.read_tiff(GT_DIR / f'{VOL}_gt.tiff'))}, "
      f"pred {np.unique(io.read_tiff(PREDS[VOL][0]))}")
print(f"mean intensity on GT membrane voxels {img[gt].mean():.4f} vs elsewhere {img[~gt].mean():.4f}"
      " -> membranes are darker, as expected for a raw (not inverted) reconstruction")

# %% [markdown]
# ### The image, one slice from the top and one from the side
# Left: the central XY slice, raw. Middle: the same slice lightly smoothed (Gaussian, sigma 1.5
# voxels), which makes the vesicles easier to see by eye. Right: the same slice with the ground truth
# in aqua. Look for the clusters of small dark rings: those are the vesicles. Bigger membranes
# (the cell membranes, larger organelles) are *not* labelled.
#
# Compare the middle and right panels: some rings that look like vesicles to us seem to have no
# label (for example in the lower part of the right-hand cluster). We are not experts and some may be
# out-of-focus vesicles centred in another slice, so treat this as a question, not a finding.
# It matters because, as section 3 shows, the predictions never contain anything the GT lacks
# far from a GT ring, so a vesicle missing from the GT is missing from every prediction too.
#
# The second figure is an XZ cut (a side view through the middle row of the volume). Note how thin the
# volume is in Z and how blurred features are in Z compared with XY: that is the missing wedge.
# The side view is stretched vertically by 2x so it can be read.

# %%
zc = NZ // 2
sl = stretch(img[zc], LO, HI)
sl_s = stretch(ndi.gaussian_filter(img[zc], 1.5), *np.percentile(ndi.gaussian_filter(img[zc], 1.5), (1, 99)))
fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
ax[0].imshow(sl, cmap="gray"); ax[0].set_title(f"{VOL}, raw, z = {zc} of {NZ}")
ax[1].imshow(sl_s, cmap="gray"); ax[1].set_title("smoothed (sigma 1.5)")
ax[2].imshow(overlay(sl_s, gt[zc])); ax[2].set_title("ground truth (aqua)")
for a in ax:
    a.axis("off")
plt.tight_layout(); fig.savefig(OUT / f"{VOL}_central_slice.png", dpi=100); plt.show()

yc = 256
xz = stretch(ndi.gaussian_filter(img[:, yc, :], 1.0), LO, HI)
fig, ax = plt.subplots(2, 1, figsize=(15, 6.5))
ax[0].imshow(xz, cmap="gray", aspect=2); ax[0].set_title(f"XZ side view at y = {yc} (Z is vertical, stretched 2x)")
ax[1].imshow(overlay(xz, gt[:, yc, :]), aspect=2); ax[1].set_title("same, with ground truth")
for a in ax:
    a.set_yticks([]); a.set_xticks([])
plt.tight_layout(); fig.savefig(OUT / f"{VOL}_side_view.png", dpi=100); plt.show()

# %% [markdown]
# ### Ground truth and the eight predictions on the central slice
# Each panel shows one mask on the same smoothed slice, with its Dice score against the ground truth.
# At this zoom the predictions all look similar, which is the main difficulty of the challenge:
# Dice values are all between about 0.80 and 0.88. Look at the thickness of the rings (some
# predictions draw thicker, some thinner membranes) and at the scattered dots in two of them.

# %%
fig, axes = plt.subplots(3, 3, figsize=(15, 15))
axes = axes.ravel()
axes[0].imshow(overlay(sl_s, gt[zc])); axes[0].set_title("ground truth")
for a, (name, m) in zip(axes[1:], preds.items()):
    a.imshow(overlay(sl_s, m[zc], rgb=FP_RGB))
    a.set_title(f"{name}  Dice {io.dice(m, gt):.3f}")
for a in axes:
    a.axis("off")
plt.tight_layout(); fig.savefig(OUT / f"{VOL}_grid_central.png", dpi=80); plt.show()

# %% [markdown]
# ### Zoom on a few vesicles: the ring structure
# We crop a 128 x 128 window where the ground truth is densest. Top left: smoothed image; then the
# ground truth; then each prediction coloured by its error against the ground truth:
# **white** = correct, **orange** = false positive (extra voxels), **blue** = false negative (missed voxels).
#
# Things to look at:
# - the labels really are rings, about 4 to 5 voxels thick, drawn over the dark membrane (the
#   label is thicker than the membrane looks);
# - the errors come in a few distinct styles, each prediction having one style:
#   - **whole arcs cut out** of a ring (blue sectors): pred_039, pred_271;
#   - **thinned rings**, voxels removed along the inner or outer edge (thin blue rims): pred_057, pred_326;
#   - **extra crescents** glued to the outside of a ring (orange): pred_066, pred_238;
#   - **ragged edges**, voxels flipped on both sides of the boundary plus specks in the background
#     (mixed orange and blue): pred_038, pred_327.
# - The image under the errors gives no obvious hint of them: a cut-out arc sits on membrane that looks
#   just like the kept part. Errors are mostly about *shape*, not about following the image.

# %%
dens = ndi.uniform_filter(gt[zc].astype(np.float32), 128)
cy, cx = np.unravel_index(np.argmax(dens[64:-64, 64:-64]), (384, 384))
cy, cx = cy + 64, cx + 64
win = (slice(cy - 64, cy + 64), slice(cx - 64, cx + 64))
crop_img = stretch(ndi.gaussian_filter(img[zc], 1.0)[win], LO, HI)
fig, axes = plt.subplots(2, 5, figsize=(20, 8.4))
axes = axes.ravel()
axes[0].imshow(crop_img, cmap="gray"); axes[0].set_title(f"image, y {cy-64}:{cy+64}, x {cx-64}:{cx+64}")
axes[1].imshow(overlay(crop_img, gt[zc][win])); axes[1].set_title("ground truth")
for a, (name, m) in zip(axes[2:], preds.items()):
    a.imshow(error_overlay(crop_img, m[zc][win], gt[zc][win])); a.set_title(name)
for a in axes:
    a.axis("off")
plt.tight_layout(); fig.savefig(OUT / f"{VOL}_zoom_errors.png", dpi=80); plt.show()

# %% [markdown]
# **One vesicle through Z.** If the labels were complete hollow spheres, a vesicle would appear as a
# small disc near its top and bottom and as a ring through its middle. Below we take the biggest
# ground-truth object inside the zoom window and show it at six slices across its Z range.
#
# What we see instead: the label is a ring of nearly **constant size** over most of its Z range, and
# then it simply stops, with only a few stray voxels at the ends. The caps (top and bottom of the
# sphere) are not labelled. This fits the missing wedge: membrane that lies nearly flat in XY is
# almost invisible in the image (look at z = 45 and z = 62), so whoever (or whatever) made the ground
# truth could not see it. The XZ side view above shows the same thing: each vesicle appears as two
# vertical bars with no top or bottom. So a "vesicle" in this dataset is closer to a short open tube,
# and a shape prior based on full spheres would be wrong. We do not know how the GT was made.

# %%
lab_gt, n_gt = ndi.label(gt)
ids, counts = np.unique(lab_gt[zc][win], return_counts=True)
ids, counts = ids[ids > 0], counts[ids > 0]
obj = ids[np.argmax(counts)]
bb = ndi.find_objects((lab_gt == obj).astype(np.uint8))[0]
zs = np.linspace(bb[0].start, bb[0].stop - 1, 6).round().astype(int)
pad = 8
ys = slice(max(bb[1].start - pad, 0), bb[1].stop + pad)
xs = slice(max(bb[2].start - pad, 0), bb[2].stop + pad)
fig, axes = plt.subplots(2, 6, figsize=(18, 6.4))
for j, z in enumerate(zs):
    c = stretch(ndi.gaussian_filter(img[z], 1.0)[ys, xs], LO, HI)
    axes[0, j].imshow(c, cmap="gray", interpolation="nearest"); axes[0, j].set_title(f"z = {z}")
    axes[1, j].imshow(overlay(c, (lab_gt[z] == obj)[ys, xs]), interpolation="nearest")
for a in axes.ravel():
    a.axis("off")
ext = [s.stop - s.start for s in bb]
fig.suptitle(f"GT object {obj}: bounding box {ext[0]} (z) x {ext[1]} (y) x {ext[2]} (x) voxels")
plt.tight_layout(); fig.savefig(OUT / f"{VOL}_one_vesicle_z.png", dpi=80); plt.show()

sizes_gt = np.bincount(lab_gt.ravel())[1:]
objs = ndi.find_objects(lab_gt)
xy_ext = np.array([max(o[1].stop - o[1].start, o[2].stop - o[2].start) for o in objs])
z_ext = np.array([o[0].stop - o[0].start for o in objs])
big = sizes_gt >= 100
print(f"{n_gt} GT components; {np.sum(sizes_gt < 10)} of them are tiny (< 10 voxels).")
print(f"GT objects >= 100 voxels: n = {big.sum()}, median XY extent {np.median(xy_ext[big]):.0f} px, "
      f"median Z extent {np.median(z_ext[big]):.0f} slices, median size {np.median(sizes_gt[big]):.0f} voxels")

# %% [markdown]
# If vesicles are really about 40 nm wide, the median XY extent above would put the pixel size at
# very roughly 1.5 to 2 nm. This is an **inference from biology, not from the metadata**; ask the
# organisers before relying on it. Also note the ground truth itself has tiny components (a few
# voxels), so "number of components" in the ground truth is a bit more than the number of vesicles.

# %% [markdown]
# ## 3. Numbers for the followed tomogram
# For each prediction:
# - **dice_gt**: Dice against the ground truth (what we want to predict without GT);
# - **fg_frac**: fraction of voxels that are foreground;
# - **n_cc**: number of 3D connected components (`scipy.ndimage.label` default: voxels touching by a
#   face are connected), and **n_tiny** those smaller than 10 voxels;
# - **fp_vox / fn_vox**: voxels the prediction adds / misses compared with the GT;
# - **agreement**: mean Dice with the other seven predictions. This needs **no ground truth**.

# %%
def per_pred_table(preds, gt):
    names = list(preds)
    D = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            D[i, j] = D[j, i] = io.dice(preds[names[i]], preds[names[j]])
    rows = []
    for i, n in enumerate(names):
        m = preds[n]
        sizes = np.bincount(ndi.label(m)[0].ravel())[1:]
        rows.append({"pred": n, "dice_gt": io.dice(m, gt), "agreement": (D[i].sum() - 1) / (len(names) - 1),
                     "fg_frac": m.mean(), "n_cc": len(sizes), "n_tiny": int((sizes < 10).sum()),
                     "fp_vox": int((m & ~gt).sum()), "fn_vox": int((~m & gt).sum())})
    return pd.DataFrame(rows).set_index("pred"), D


tab, D = per_pred_table(preds, gt)
gt_sizes = np.bincount(lab_gt.ravel())[1:]
gt_row = pd.DataFrame([{"dice_gt": 1.0, "agreement": np.nan, "fg_frac": gt.mean(), "n_cc": n_gt,
                        "n_tiny": int((gt_sizes < 10).sum()), "fp_vox": 0, "fn_vox": 0}], index=["ground truth"])
tab_show = pd.concat([tab.sort_values("dice_gt", ascending=False), gt_row])
tab_show.to_csv(OUT / f"{VOL}_per_prediction.csv")
rho = spearmanr(tab.agreement, tab.dice_gt).statistic
print(f"Spearman(agreement, Dice to GT) on {VOL}: {rho:.2f}")
dist_to_gt = ndi.distance_transform_edt(~gt)
for n, m in preds.items():
    d = dist_to_gt[m & ~gt]
    if d.size:
        print(f"{n}: extra voxels lie at most {d.max():.1f} voxels from a GT voxel (median {np.median(d):.1f})")
del dist_to_gt
tab_show

# %% [markdown]
# What to read in this table:
# - Six of the eight predictions have **either zero false positives or zero false negatives**: they are
#   strict subsets of the GT (only missing voxels) or strict supersets (only extra voxels). Real model
#   outputs would almost never do that, so these predictions look like **synthetic corruptions of the
#   ground truth** (thinning or removing pieces, thickening or filling, adding noise). This is a guess,
#   but it matters: the errors are of a few clean types, which a score could target.
# - No prediction invents a vesicle far from the GT: the extra voxels printed above all sit within
#   about 15 voxels (half a vesicle) of a GT ring. So "missed vesicle" and "hallucinated vesicle" are
#   not error types in this data, at least on this tomogram.
# - Dice falls in **two groups**: four predictions near 0.86-0.88 and four near 0.80-0.81, one of each
#   error style in each group (for example pred_271 and pred_039 both cut arcs, at two strengths).
# - The two predictions with thousands of components owe it almost entirely to **single-voxel specks**
#   (`n_tiny`). These specks hold few voxels, so they lower Dice only a little. The component count is a
#   cheap ground-truth-free flag for this one error type, not a general quality score.
# - **fg_frac** varies about 2x between predictions with similar Dice: thick or thin rings.

# %% [markdown]
# ### Agreement between predictions as a first error map
# Per voxel, we count how many of the eight predictions call it foreground (0 to 8).
# - **Left**: that count on the zoom window (white = nobody, dark blue = all eight).
# - **Middle**: where the predictions are wrong against the GT, as the number of predictions (out of 8)
#   that disagree with the GT at that voxel.
# - **Right**: the GT on the image for reference.
#
# Where the count is 8 the predictions are confident; voxels with an intermediate count are where
# they disagree, which is where a reviewer should look. The middle panel is the "truth" we would
# like the left panel to reveal. Look at whether the dark parts of the middle panel coincide
# with the pale-to-mid parts of the left panel (rims of the rings), and whether there are errors
# where all eight agree (those are invisible to agreement).

# %%
votes = np.zeros(img.shape, np.uint8)
for m in preds.values():
    votes += m
n_wrong = np.where(gt, 8 - votes, votes)
fig, ax = plt.subplots(1, 3, figsize=(18, 6.2))
im0 = ax[0].imshow(votes[zc][win], cmap="Blues", vmin=0, vmax=8, interpolation="nearest")
ax[0].set_title("number of predictions calling foreground")
plt.colorbar(im0, ax=ax[0], fraction=0.046)
im1 = ax[1].imshow(n_wrong[zc][win], cmap="Oranges", vmin=0, vmax=8, interpolation="nearest")
ax[1].set_title("number of predictions wrong vs GT")
plt.colorbar(im1, ax=ax[1], fraction=0.046)
ax[2].imshow(overlay(crop_img, gt[zc][win])); ax[2].set_title("ground truth")
for a in ax:
    a.axis("off")
plt.tight_layout(); fig.savefig(OUT / f"{VOL}_agreement_map.png", dpi=80); plt.show()

fg_any = votes > 0
print(f"voxels touched by at least one prediction or the GT: {(fg_any | gt).sum():,}")
print(f"  all 8 agree on foreground: {(votes == 8).sum():,}  (GT agrees on {(gt & (votes == 8)).mean() / (votes == 8).mean():.1%} of them)")
print(f"  disputed (1 to 7 votes): {((votes > 0) & (votes < 8)).sum():,}")
print(f"  GT voxels that NO prediction found: {(gt & (votes == 0)).sum():,} of {gt.sum():,} "
      f"({(gt & (votes == 0)).sum() / gt.sum():.1%})")
maj = votes >= 5
print(f"majority vote (>= 5 of 8) Dice vs GT: {io.dice(maj, gt):.3f}  "
      f"(best single prediction {tab.dice_gt.max():.3f})")

# %% [markdown]
# Read the printout above as follows. Wherever all eight predictions say "vesicle", the GT agrees, and
# no GT voxel is missed by all eight. So, in this data, **the errors live exactly where the predictions
# disagree**, and a simple majority vote is much closer to the GT than any single prediction. This is
# what makes agreement work here. It would break if several predictions shared the same mistake
# (for example, if real models all missed the same faint vesicle); this dataset does not seem to test that.

# %% [markdown]
# **Per-prediction error maps without GT.** For one prediction, we can mark as "suspect" the voxels where
# it disagrees with the majority of the *other seven* (at least 4 of 7). How well does that suspect map
# match its true error map against the GT? The table gives, per prediction, the precision (share of suspect
# voxels that are true errors) and recall (share of true errors that are flagged).

# %%
rows = []
for n, m in preds.items():
    others = votes - m
    suspect = m != (others >= 4)
    true_err = m != gt
    tp = (suspect & true_err).sum()
    rows.append({"pred": n, "dice_gt": tab.loc[n, "dice_gt"], "true_err_vox": int(true_err.sum()),
                 "suspect_vox": int(suspect.sum()), "precision": tp / max(suspect.sum(), 1),
                 "recall": tp / max(true_err.sum(), 1)})
err_tab = pd.DataFrame(rows).set_index("pred").sort_values("dice_gt", ascending=False)
err_tab

# %% [markdown]
# The leave-one-out majority finds most of each prediction's true errors (high recall) and most of what
# it flags is a true error (high precision); see the numbers above. Below, the suspect map for the worst
# and the best prediction next to their true error maps. Colours: white = agrees with the reference,
# orange = the prediction has voxels the reference lacks, blue = the reference has voxels the prediction
# lacks. The reference is the majority of the other seven on the left and the GT on the right. The two
# columns should look almost the same.

# %%
best, worst = tab.dice_gt.idxmax(), tab.dice_gt.idxmin()
fig, ax = plt.subplots(2, 2, figsize=(12, 12))
for r, n in enumerate([worst, best]):
    m = preds[n]
    ref = (votes - m) >= 4
    ax[r, 0].imshow(error_overlay(crop_img, m[zc][win], ref[zc][win]))
    ax[r, 0].set_title(f"{n} vs majority of the other 7 (no GT)")
    ax[r, 1].imshow(error_overlay(crop_img, m[zc][win], gt[zc][win]))
    ax[r, 1].set_title(f"{n} vs ground truth (Dice {tab.loc[n, 'dice_gt']:.3f})")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout(); fig.savefig(OUT / f"{VOL}_suspect_vs_true_errors.png", dpi=80); plt.show()

# %% [markdown]
# ## 4. Does agreement rank predictions like Dice does, on all five GT tomograms?
# We repeat the per-prediction table on the five ground-truth tomograms (one at a time, about 15 s each)
# and plot agreement against Dice to GT, one panel per tomogram. A perfect ground-truth-free score would
# give points on a rising line. We also count how many predictions are pure subsets (fp = 0) or pure
# supersets (fn = 0) of the GT.

# %%
del img, votes, n_wrong  # free memory before looping over the other volumes
all_tabs = []
for vol in GT_VOLS:
    g = np.asarray(io.read_tiff(GT_DIR / f"{vol}_gt.tiff")) > 0
    pr = {pid(p): np.asarray(io.read_tiff(p)) > 0 for p in PREDS[vol]}
    t, _ = per_pred_table(pr, g)
    t["tomogram"] = vol
    t["gt_n_cc"] = ndi.label(g)[1]
    all_tabs.append(t.reset_index())
    del g, pr
all_tab = pd.concat(all_tabs, ignore_index=True)
all_tab.to_csv(OUT / "gt_tomograms_per_prediction.csv", index=False)

summary = all_tab.groupby("tomogram").apply(lambda t: pd.Series({
    "dice_min": t.dice_gt.min(), "dice_max": t.dice_gt.max(),
    "spearman_agree": spearmanr(t.agreement, t.dice_gt).statistic,
    "spearman_fg_frac": spearmanr(t.fg_frac, t.dice_gt).statistic,
    "n_fp0_subset": int((t.fp_vox == 0).sum()), "n_fn0_superset": int((t.fn_vox == 0).sum()),
    "n_speckled(>1000cc)": int((t.n_cc > 1000).sum()), "gt_n_cc": t.gt_n_cc.iloc[0],
    "n_dice_above_0.85": int((t.dice_gt > 0.85).sum()),
    "top4_agree_eq_top4_dice": set(t.nlargest(4, "agreement").pred) == set(t.nlargest(4, "dice_gt").pred),
}), include_groups=False)
summary

# %%
fig, axes = plt.subplots(1, len(GT_VOLS), figsize=(18, 3.9), sharey=True)
for a, (vol, t) in zip(axes, all_tab.groupby("tomogram")):
    speck = t.n_cc > 1000
    a.scatter(t.agreement[~speck], t.dice_gt[~speck], s=50, color="#257de0", edgecolor="white", linewidth=1.5,
              label="normal")
    a.scatter(t.agreement[speck], t.dice_gt[speck], s=60, color="#f47230", marker="s", edgecolor="white",
              linewidth=1.5, label="speckled (> 1000 components)")
    a.set_title(f"{vol}  Spearman {summary.loc[vol, 'spearman_agree']:.2f}", fontsize=10)
    a.set_xlabel("agreement (mean Dice with the other 7)")
    a.grid(alpha=0.25)
    for s in ["top", "right"]:
        a.spines[s].set_visible(False)
axes[0].set_ylabel("Dice vs ground truth")
axes[0].legend(fontsize=8, loc="upper left", frameon=False)
plt.tight_layout(); fig.savefig(OUT / "agreement_vs_dice_5gt.png", dpi=100); plt.show()

# %% [markdown]
# What the table and the plots say:
# - The same structure repeats in **every** GT tomogram: 4 subsets of the GT, 2 supersets, 2 speckled
#   predictions, and a Dice range of about 0.79 to 0.90. That strongly suggests the eight predictions
#   were made by the same recipe for every tomogram (our guess: corruptions of the GT at two strengths).
# - Agreement always puts the "good" group (Dice above 0.85) above the "bad" group (the column
#   `top4_agree_eq_top4_dice`, check it is True for all five). The Spearman values (0.62 to 0.95) are
#   lower than that suggests because, *inside* each group, the Dice differences are small (about 0.02
#   to 0.05) and agreement orders them less reliably. In CryoET030 the two groups almost touch (0.849 vs 0.852).
# - The foreground fraction alone says nothing about quality (Spearman with Dice between -0.07 and 0.33).
# - So the hard part of the ranking is inside each group. Telling apart, for example, "arcs cut out"
#   from "rims thinned" at equal strength will need shape features (ring completeness, ring
#   thickness, smoothness of the boundary), not only agreement.

# %% [markdown]
# ## 5. Movies
# Two short movies, saved as mp4 under the results folder and embedded below.
# 1. **Scroll through Z with the ground truth** (left: smoothed image, right: same with GT in aqua; the
#    white bar at the top shows the Z position). Watch the rings switch on and off at nearly full size, as
#    seen for the single vesicle above, and the image get blurrier towards the top and bottom of the slab.
# 2. **Side by side**: image, GT, then the best and worst predictions by Dice and the most speckled one, each
#    coloured by its error against the GT (white correct, orange extra, blue missed). Panels are downsampled
#    2x (block average) to keep the file small. Watch where the orange and blue appear as you move in Z.

# %%
img = io.read_tiff(IMG_DIR / f"{VOL}.tiff")  # memory-mapped again; frames are read one at a time
FPS = 10


def write_movie(path, frames, crf=28):
    """H.264 mp4; crf sets the quality/size trade-off (higher = smaller file)."""
    with imageio.get_writer(path, fps=FPS, codec="libx264", quality=None, macro_block_size=16,
                            ffmpeg_params=["-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p"],
                            ffmpeg_log_level="error") as w:
        for f in frames:
            w.append_data(f)
    return path


def label_bar(width, text_items, h=22):
    """A dark strip with text, drawn with matplotlib once and reused for every frame."""
    fig = plt.figure(figsize=(width / 100, h / 100), dpi=100)
    fig.patch.set_facecolor("black")
    n = len(text_items)
    for i, t in enumerate(text_items):
        fig.text((i + 0.5) / n, 0.5, t, color="white", ha="center", va="center", fontsize=9)
    fig.canvas.draw()
    bar = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return bar


def frames_gt():
    for z in range(NZ):
        s = stretch(ndi.gaussian_filter(np.asarray(img[z]), 1.0), LO, HI)
        left = gray_rgb(s).astype(np.uint8)
        right = overlay(s, gt[z])
        f = np.concatenate([left, np.zeros((512, 16, 3), np.uint8), right], axis=1)  # width 1040 = 65 x 16
        f[:6, : int(f.shape[1] * (z + 1) / NZ)] = 255  # progress bar = Z position
        yield f


m1 = write_movie(OUT / f"{VOL}_z_scroll_gt.mp4", frames_gt(), crf=30)
print(m1.name, f"{m1.stat().st_size / 1e6:.2f} MB")
display(Video(str(m1), embed=True, width=900))

# %%
speckled = tab.n_cc.idxmax()
chosen = [best, worst] + ([speckled] if speckled not in (best, worst) else [])
titles = ["image (smoothed)", "ground truth"] + [f"{n} Dice {tab.loc[n, 'dice_gt']:.3f}" for n in chosen]
bar = label_bar(256 * len(titles) + 4 * (len(titles) - 1), titles)


def frames_side():
    for z in range(NZ):
        s = stretch(ndi.gaussian_filter(np.asarray(img[z]), 1.0), LO, HI)
        panels = [gray_rgb(s).astype(np.uint8), overlay(s, gt[z])]
        panels += [error_overlay(s, preds[n][z], gt[z]) for n in chosen]
        panels = [p.reshape(256, 2, 256, 2, 3).mean((1, 3)).astype(np.uint8) for p in panels]  # 2x block mean
        sep = np.zeros((256, 4, 3), np.uint8)
        row = np.concatenate(sum([[p, sep] for p in panels], [])[:-1], axis=1)
        f = np.concatenate([bar[:, : row.shape[1]], row], axis=0)
        f[-4:, : int(f.shape[1] * (z + 1) / NZ)] = 255
        h, w = f.shape[:2]
        yield np.pad(f, ((0, (-h) % 16), (0, (-w) % 16), (0, 0)))


m2 = write_movie(OUT / f"{VOL}_side_by_side.mp4", frames_side())
print(m2.name, f"{m2.stat().st_size / 1e6:.2f} MB")
display(Video(str(m2), embed=True, width=1100))

# %% [markdown]
# ## 6. What the challenge asks vs what the data gives us

# %%
pd.DataFrame([
    ["quality score per prediction", "8 binary predictions per tomogram, 47 tomograms (376 in total)",
     "GT for 5 tomograms (40 predictions) to validate a score; Dice range inside a tomogram is narrow (about 0.79 to 0.90)"],
    ["ranking per volume", "always exactly 8 predictions per tomogram, same shape as the image",
     "pred ids do not identify models, so no 'model A is always best' shortcut"],
    ["error maps", "voxel-wise vote count over the 8 predictions; the image itself",
     "errors look like a few clean types (thinner/broken, thicker/filled, specks)"],
    ["review prioritisation", "per tomogram: disagreement volume, speck counts, Z depth",
     "no voxel size in the files; sizes only in voxels"],
], columns=["challenge asks", "we have", "caveats"])

# %% [markdown]
# ## Observations that could feed a scoring method
# The numbers come from the cells above (CryoET024 unless noted; the five-tomogram table in section 4).
#
# 1. **Agreement sorts the predictions into the right two groups.** In all five GT tomograms the four
#    predictions with the highest agreement are exactly the four with Dice above 0.85
#    (`top4_agree_eq_top4_dice`). Spearman over all eight is 0.62 to 0.95, because inside each group
#    (Dice spread 0.02 to 0.05) agreement orders them less reliably. Consensus is the baseline to beat;
#    the work is in the within-group ordering.
# 2. **Errors sit exactly where predictions disagree.** On CryoET024, voxels called by all eight are 100%
#    GT, no GT voxel is missed by all eight, and the majority vote reaches Dice 0.952 against 0.878 for the
#    best single prediction. A leave-one-out majority used as an error map has precision 0.75 to 0.97
#    and recall 0.89 to 1.00 per prediction. This gives error maps almost for free.
# 3. **Same recipe for every tomogram.** Each GT tomogram has 4 strict subsets of the GT (fp = 0),
#    2 strict supersets (fn = 0) and 2 speckled predictions (more than 1000 components, almost all of
#    them under 10 voxels, e.g. 9094 of 9354 for pred_038). Our guess is that the predictions are
#    corruptions of the GT of four styles (arcs cut out, rims thinned, crescents added, ragged edges
#    with specks) at two strengths. Features aimed at each style (ring completeness, ring thickness,
#    boundary roughness, speck count) could order predictions inside a group.
# 4. **Simple global statistics are weak.** Foreground fraction vs Dice has Spearman between -0.07 and
#    0.33. The component count flags the speckled style perfectly but speckled predictions fall in
#    either quality group (Dice 0.80 to 0.87), so it is a feature, not a score.
# 5. **Labels are open rings, not spheres, and sizes are in voxels only.** In CryoET024 a typical GT
#    vesicle is about 29 px wide, 16 slices tall and 4 to 5 voxels thick, with no caps (missing wedge).
#    There is no voxel size in the TIFFs. The GT has many tiny components (103 of 394 in CryoET024)
#    and may miss some visible vesicles. Shape priors should be learned from the GT volumes, not from an
#    ideal sphere.
#
# **A first review-prioritisation idea:** per tomogram, show a reviewer the predictions of the
# low-agreement group first, and inside a prediction, the connected regions with the largest
# leave-one-out disagreement (observation 2).
#
# Open questions for the organisers: the voxel size; how the GT and the predictions were made (are the
# predictions really corruptions of the GT?); and whether the hidden evaluation also uses this recipe.

# %%
print(f"notebook runtime: {time.time() - T0:.0f} s")
print("files written:", sorted(p.name for p in OUT.iterdir()))
