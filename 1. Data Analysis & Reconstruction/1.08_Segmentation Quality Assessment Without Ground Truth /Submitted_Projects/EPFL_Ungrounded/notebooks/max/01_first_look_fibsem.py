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
# # First look at the cryo-FIB SEM lamella data (subject 1.8)
#
# This notebook is for a teammate who has never opened this dataset. It walks through what the images are,
# how the files are organised, what the four candidate labels look like, and where they disagree.
# It is mostly pictures, movies and small tables.
#
# ## What we are looking at
#
# **Cryo-FIB milling.** To look inside a frozen cell with cryo-electron tomography, the sample has to be thinner
# than about 200-300 nm. A focused ion beam (FIB) is used to mill away material above and below a region of
# interest, leaving a thin slab called a **lamella**. The milling is done in steps, finishing with gentle
# "polishing" passes. The folder name `adaptive_polish` suggests these images were taken during such a
# polishing stage; we have not found documentation of what "adaptive" means here.
#
# **Why SEM images.** The microscope has two beams: the ion beam that cuts, and an electron beam (SEM) that images.
# Imaging with electrons does not remove material, so the SEM view is used to check progress: is the lamella intact,
# is it thin enough, has it cracked. The TIFF metadata of every image says `"beam_type": "ELECTRON"`, so all
# images here are SEM views.
#
# **The five classes** (as given by the organisers; physical descriptions are our best understanding):
#
# | id | name | what it is |
# |---|---|---|
# | 0 | background | everything that is not one of the other classes: the bulk material and grid around the milled window |
# | 1 | GIS | the protective platinum layer laid down from the gas injection system (GIS) on the front edge of the lamella, so the ion beam does not damage it |
# | 2 | lamella | the thin slab we want to keep |
# | 3 | cracks / holes | defects: places where the lamella broke or was milled through |
# | 4 | vacuum | the empty space where material has been milled away (dark in the images) |
#
# **The challenge.** Each image comes with four label maps in slots A, B, C and D. One of them was proofread by a human,
# the other three come from three segmentation models. For each image we must say which slot is the proofread one.
# A hidden test set of 169 more images is scored. Nobody gives us ground truth for the test set, so we need a way to
# judge label quality from the image and the labels alone.
#
# We do have `key.csv`, which tells us the answer for the 169 training images. In this notebook we only use it for
# illustration (section 6), never to build anything.

# %%
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from IPython.display import Video, display
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from skimage.measure import label as cc_label

from hack.common import io, paths

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 4)

T_START = time.time()
ROOT = paths.fibsem_root()
OUT = paths.results("first_look", "fibsem")
SLOTS = list("ABCD")
print("data root :", ROOT)
print("outputs to:", OUT)

# %% [markdown]
# ### A path gotcha
#
# The CSV files give paths such as `data/hackathon/batch_01/...` and say they are relative to the folder that holds
# the CSVs. On our copy the zip unpacked with one extra `data/` level, so the files actually sit at
# `<root>/data/data/hackathon/...`. The helper below tries the documented location first and falls back to the
# extra level. The cell checks that every one of the 1352 paths (169 images x 4 slots x image + label) resolves.

# %%
def fpath(rel: str) -> Path:
    """Absolute path of a CSV entry, tolerant of the extra 'data/' level from unzipping."""
    p = ROOT / rel
    return p if p.exists() else ROOT / "data" / rel


data = pd.read_csv(ROOT / "data.csv")
labels_long = pd.read_csv(ROOT / "labels.csv")
key = pd.read_csv(ROOT / "key.csv")
data["batch"] = data["image"].str.split("/").str[2]

all_rel = pd.concat([labels_long["image"], labels_long["label"]]).unique()
documented = sum((ROOT / r).exists() for r in all_rel)
resolved = sum(fpath(r).exists() for r in all_rel)
print(f"{len(all_rel)} distinct paths; {documented} exist at root/<path>, {resolved} exist after the fallback")

# %% [markdown]
# Colours used everywhere below. They match the organisers' annotation tool (see `data_preview.png`):
# GIS orange, lamella green, cracks/holes red, vacuum yellow. Background is left uncoloured in overlays and
# drawn dark grey in pure label maps.

# %%
CLASS_NAMES = ["background", "GIS", "lamella", "crack/hole", "vacuum"]
CLASS_RGB = np.array(
    [[60, 60, 60], [255, 140, 0], [30, 160, 60], [230, 20, 30], [255, 225, 25]], dtype=np.uint8
)
LABEL_CMAP = ListedColormap(CLASS_RGB / 255)
LEGEND = [Patch(color=CLASS_RGB[i] / 255, label=f"{i} {n}") for i, n in enumerate(CLASS_NAMES)]
DISAGREE_RGB = np.array([255, 0, 255], dtype=np.uint8)  # magenta marks disagreement


def load_image(image_id: str) -> np.ndarray:
    """Raw SEM image (slot A copy; the four slot copies are identical, see section 2)."""
    return io.read_tiff(fpath(data.set_index("image_id").at[image_id, "image"]), mmap=False)


def load_labels(image_id: str) -> np.ndarray:
    """The four label maps, stacked as (4, H, W) in slot order A, B, C, D."""
    row = data.set_index("image_id").loc[image_id]
    return np.stack([io.read_tiff(fpath(row[f"label_{s}"]), mmap=False) for s in SLOTS])


def to_display(img: np.ndarray) -> np.ndarray:
    """Float image in [0, 1] stretched between the 0.5 and 99.5 percentiles (works for 8 and 16 bit).

    Percentiles are taken on every 4th pixel, which is plenty for a display stretch and 10x faster.
    """
    lo, hi = np.percentile(img[::4, ::4], [0.5, 99.5])
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)


def overlay(img01: np.ndarray, lab: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """RGB uint8: grey image with the classes 1-4 tinted on top."""
    grey = np.repeat((img01 * 255)[..., None], 3, axis=2)
    col = CLASS_RGB[lab].astype(np.float32)
    a = np.where(lab[..., None] > 0, alpha, 0.0)
    return (grey * (1 - a) + col * a).astype(np.uint8)


def majority(L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-wise majority class of the 4 slots, and how many slots voted for it (1-4)."""
    counts = np.stack([(L == c).sum(0, dtype=np.uint8) for c in range(5)])
    return counts.argmax(0), counts.max(0)


# %% [markdown]
# ## 1. The tables
#
# There are three CSV files next to the images:
#
# * `data.csv`: one row per image, with the image path and the four label paths (wide format).
# * `labels.csv`: the same information in long format, one row per (image, slot): 169 x 4 = 676 rows.
# * `key.csv`: for each image, which slot holds the `proofread` label and which holds `model_1`, `model_2`, `model_3`.
#   This is the answer sheet for the training images. The test set will not have it.

# %%
print("data.csv  ", data.shape, " labels.csv", labels_long.shape, " key.csv", key.shape)
display(data.drop(columns="batch").head(3))
display(labels_long.head(4))
display(key.head(3))

# %% [markdown]
# ## 2. Following one image through every file: img_0001
#
# Below are all the rows that mention `img_0001`. Note the paths: each slot points to **its own copy of the image**
# (`sem-A/img_0001.tif`, `sem-B/img_0001.tif`, ...) and its own label (`sem-A_labels/img_0001.tif`, ...).
# `key.csv` says the proofread label for this image is in slot B.

# %%
IID = "img_0001"
print("data.csv row:")
display(data[data.image_id == IID].drop(columns="batch").T)
print("labels.csv rows:")
display(labels_long[labels_long.image_id == IID])
print("key.csv row:")
display(key[key.image_id == IID])

# %% [markdown]
# Now the files themselves. For each slot we list the image file and the label file: shape, data type, size on disk,
# compression, and a SHA-1 hash of the bytes. The image TIFFs also carry a small JSON description with the pixel size.

# %%
rows = []
for _, r in labels_long[labels_long.image_id == IID].iterrows():
    for kind in ("image", "label"):
        p = fpath(r[kind])
        info = io.tiff_info(p)
        rows.append(
            dict(slot=r.slot, kind=kind, file="/".join(p.parts[-2:]), shape=info["shape"], dtype=info["dtype"],
                 kB=round(info["mb"] * 1000, 1), compression=info["compression"], sha1=io.file_digest(p)[:12])
        )
files_0001 = pd.DataFrame(rows)
display(files_0001)

with tifffile.TiffFile(fpath(data.set_index("image_id").at[IID, "image"])) as tf:
    print("TIFF description of the image:", tf.pages[0].description)

imgs = [io.read_tiff(fpath(p), mmap=False) for p in labels_long[labels_long.image_id == IID]["image"]]
print("four image copies pixel-identical:", all(np.array_equal(imgs[0], x) for x in imgs[1:]))

# %% [markdown]
# **What this shows.** The four image files of img_0001 have the same SHA-1 hash: they are byte-for-byte copies.
# The four label files have different hashes and slightly different sizes, so the labels really differ.
# Labels are stored as 8-bit TIFFs with one class id (0-4) per pixel; they compress to a few kB because they
# are mostly large flat regions.
#
# Next we check the same thing for all 169 images in one pass, and collect per-image statistics at the same time
# (intensity range, pixel size, class fractions, label disagreement). This reads about 1350 files and takes
# about a minute.

# %%
t0 = time.time()
per_image, per_slot, iou_parts, pair_rows = [], [], [], []
thumbs, half_frames = {}, {}  # small copies kept in memory for later cells
key_idx = key.set_index("image_id")

for _, row in data.iterrows():
    iid = row.image_id
    slot_imgs = [io.read_tiff(fpath(p), mmap=False) for p in labels_long[labels_long.image_id == iid]["image"]]
    img = slot_imgs[0]
    with tifffile.TiffFile(fpath(row.image)) as tf:
        px_nm = json.loads(tf.pages[0].description)["pixel_size"]["x"] * 1e9
    L = load_labels(iid)
    maj, nvote = majority(L)
    any_dis = (L != L[0]).any(0)
    crack_any, crack_all = (L == 3).any(0), (L == 3).all(0)
    rec = dict(
        image_id=iid, batch=row.batch, dtype=str(img.dtype), min=int(img.min()), max=int(img.max()),
        p1=float(np.percentile(img[::4, ::4], 1)), p99=float(np.percentile(img[::4, ::4], 99)),
        pixel_nm=round(px_nm, 1),
        slots_identical=all(np.array_equal(img, x) for x in slot_imgs[1:]),
        disagree_frac=any_dis.mean(), crack_any_px=int(crack_any.sum()),
        crack_agree_iou=(crack_all.sum() / crack_any.sum()) if crack_any.any() else np.nan,
        proofread_slot=SLOTS[list(key_idx.loc[iid]).index("proofread")],
    )
    for c in range(5):
        rec[f"frac_{c}"] = (L == c).mean()
    per_image.append(rec)

    # 64 x 96 block-averaged thumbnail for a near-duplicate check, and a half-size frame for movie 3
    disp = to_display(img)
    thumbs[iid] = disp.reshape(64, 16, 96, 16).mean((1, 3))
    dis_half = ndi.binary_dilation(any_dis, iterations=1)[::2, ::2]
    half_frames[iid] = ((disp.reshape(512, 2, 768, 2).mean((1, 3)) * 255).astype(np.uint8), dis_half)

    # how much each pair of slots differs (sources come from the key, used in section 6 only)
    names = [key_idx.at[iid, s] for s in SLOTS]
    for a in range(4):
        for b in range(a + 1, 4):
            pa, pb = sorted([names[a], names[b]])
            pair_rows.append(dict(pair=f"{pa} vs {pb}", diff_pct=100 * (L[a] != L[b]).mean()))

    # per-slot features that need no key; the key column is attached only for illustration
    pr = L[SLOTS.index(rec["proofread_slot"])]
    for i, s in enumerate(SLOTS):
        l = L[i]
        regions = cc_label(l, background=-1, connectivity=1)  # connected regions of equal class
        sizes = np.bincount(regions.ravel())[1:]
        per_slot.append(dict(
            image_id=iid, batch=row.batch, slot=s, source=key_idx.at[iid, s],
            off_majority=float((l != maj).mean()),
            alone_px=int(((l != maj) & (nvote == 3)).sum()),
            crack_px=int((l == 3).sum()), crack_parts=int(ndi.label(l == 3)[1]),
            regions=int(len(sizes)), tiny_regions=int((sizes < 50).sum()),
            boundary_px=int((l[1:] != l[:-1]).sum() + (l[:, 1:] != l[:, :-1]).sum()),
        ))
        conf = np.bincount((l.astype(np.int16) * 5 + pr).ravel(), minlength=25).reshape(5, 5)  # vs proofread
        for c in range(5):
            inter = int(conf[c, c])
            iou_parts.append(dict(source=key_idx.at[iid, s], cls=c, inter=inter,
                                  union=int(conf[c, :].sum() + conf[:, c].sum() - inter)))

per_image = pd.DataFrame(per_image)
per_slot = pd.DataFrame(per_slot)
iou_parts = pd.DataFrame(iou_parts)
print(f"done in {time.time() - t0:.0f} s")
print("images whose four slot copies are pixel-identical:", per_image.slots_identical.sum(), "of", len(per_image))

# %% [markdown]
# **Result:** in every one of the 169 images the four slot copies of the image are pixel-identical. So the image tells
# us nothing about which slot is which; all the information is in the label maps.

# %% [markdown]
# ## 3. Overview per batch
#
# The images come in 7 folders `batch_01` ... `batch_07`. The table shows, per batch: the number of images, how many
# are 8-bit and 16-bit, the pixel sizes found in the TIFF metadata, the median intensity range (1st to 99th
# percentile, in the image's own units), the mean fraction of pixels in each class (averaged over the 4 slots),
# the median fraction of pixels where the four labels do not all agree, and how many images contain any crack/hole pixel.

# %%
def _fmt_set(s):
    return ", ".join(str(x) for x in sorted(set(s)))


batch_table = per_image.groupby("batch").agg(
    n=("image_id", "size"),
    n_8bit=("dtype", lambda s: int((s == "uint8").sum())),
    n_16bit=("dtype", lambda s: int((s == "uint16").sum())),
    pixel_nm=("pixel_nm", _fmt_set),
    p1_median=("p1", "median"), p99_median=("p99", "median"),
    **{f"{CLASS_NAMES[c]} %": (f"frac_{c}", lambda s: 100 * s.mean()) for c in range(5)},
    disagree_median_pct=("disagree_frac", lambda s: 100 * s.median()),
    n_with_cracks=("crack_any_px", lambda s: int((s > 0).sum())),
)
display(batch_table.round(2))

print("bit depth vs pixel size (all images):")
display(pd.crosstab(per_image.dtype, per_image.pixel_nm))

# %% [markdown]
# **What to notice in the table.**
#
# * Bit depth is **mixed inside every batch**: each batch has a few 16-bit images among the 8-bit ones
#   (our earlier note "batches 3 and 7 are 16-bit" was wrong). 16-bit images use almost the full 0-65535 range,
#   8-bit ones 0-255, so any intensity feature must be normalised per image.
# * The pixel size is **not always 54 nm**. The TIFF metadata gives 26 nm for most images, and 19.5, 27, 32.6 and 54 nm
#   for the rest. img_0001 happens to be one of the 54 nm images, which may be where the "54 nm" figure came from.
#   Shape features measured in pixels (crack size, boundary length) should be converted to nm.
# * Bit depth and pixel size go together: all 129 images at 26 nm are 8-bit, while the 16-bit images are at
#   19.5, 27 or 54 nm. This hints at two acquisition set-ups (or two export paths); we do not know which.
# * Vacuum and background dominate the pixel count; lamella and GIS are a few percent; cracks/holes are a tiny
#   fraction and appear in only part of the images.
# * The four labels disagree on well under 1% of the pixels in a typical image.
#
# The next figure shows a few images from each bit depth and pixel size, so you can see what these differences look like.

# %%
examples = (per_image.sort_values("image_id").groupby(["dtype", "pixel_nm"]).head(1)
            .sort_values(["pixel_nm", "dtype"]).reset_index(drop=True))
fig, axes = plt.subplots(1, len(examples), figsize=(3.3 * len(examples), 2.9))
for ax, (_, e) in zip(np.atleast_1d(axes), examples.iterrows()):
    ax.imshow(to_display(load_image(e.image_id))[::2, ::2], cmap="gray")
    ax.set_title(f"{e.image_id} ({e.batch})\n{e['dtype']}, {e.pixel_nm} nm/px", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# The 54 nm images are zoomed-out overviews: the holey support film of the grid is visible as a pattern of dots
# on the left. The 26 nm images show the milled window: a vertical trench, the lamella as a horizontal band
# across it, and vacuum (dark) above and below. Some 16-bit images are visibly noisier.

# %% [markdown]
# ### Are there near-duplicate images?
#
# While flipping through the data, many images look like the same lamella seen again. To check, we compare
# 64 x 96 thumbnails (block averages, which removes most of the SEM noise) with a correlation coefficient, and join
# images into a group when their correlation is above 0.95. A group is our guess at "the same lamella, imaged again";
# check it by eye in the montage below.

# %%
ids = per_image.image_id.tolist()
T = np.stack([thumbs[i].ravel() for i in ids])
T = (T - T.mean(1, keepdims=True)) / (T.std(1, keepdims=True) + 1e-6)
C = (T @ T.T) / T.shape[1]
A = C > 0.95
np.fill_diagonal(A, False)
_, group_of = connected_components(A, directed=False)
gsize = pd.Series(group_of).map(pd.Series(group_of).value_counts()).to_numpy()
# readable group names, largest group first; singletons get no group
order = pd.Series(group_of[gsize > 1]).value_counts().index
gnames = {g: f"G{k + 1:02d}" for k, g in enumerate(order)}
per_image["group"] = [gnames.get(g, "") for g in group_of]

groups = (per_image[per_image.group != ""].groupby("group")
          .agg(n=("image_id", "size"), batches=("batch", lambda s: " ".join(sorted({b[-2:] for b in s}))),
               pixel_nm=("pixel_nm", _fmt_set), images=("image_id", lambda s: " ".join(x[-4:] for x in s))))
n_in = int((per_image.group != "").sum())
print(f"{n_in} of {len(per_image)} images fall into {len(groups)} groups of look-alikes; "
      f"{int((groups.batches.str.len() > 2).sum())} groups span more than one batch")
display(groups.head(12))

iu = np.triu_indices(len(ids), 1)
pairs = (pd.DataFrame({"a": np.array(ids)[iu[0]], "b": np.array(ids)[iu[1]], "corr": C[iu]})
         .sort_values("corr", ascending=False).reset_index(drop=True))
print("closest pairs:")
display(pairs.head(5).round(4))

# %% [markdown]
# Below: first the closest pair, whole image and a full-resolution crop, so you can see whether the two files are
# the same picture or two separate exposures. Then every member of the largest group.

# %%
a, b = pairs.loc[0, "a"], pairs.loc[0, "b"]
ia, ib = to_display(load_image(a)), to_display(load_image(b))
cy, cx = 400, 650
fig, axes = plt.subplots(1, 4, figsize=(18, 3.4))
for ax, im_, name in zip(axes, (ia, ib), (a, b)):
    ax.imshow(im_, cmap="gray")
    ax.set_title(f"{name} ({per_image.set_index('image_id').at[name, 'batch']})", fontsize=9)
for ax, im_, name in zip(axes[2:], (ia, ib), (a, b)):
    ax.imshow(im_[cy:cy + 200, cx:cx + 300], cmap="gray")
    ax.set_title(f"{name}: full-resolution crop", fontsize=9)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
print(f"pixel-identical: {np.array_equal(load_image(a), load_image(b))}")

big = per_image[per_image.group == "G01"]
ncol = 6
nrow = int(np.ceil(len(big) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.7 * nrow), squeeze=False)
for ax in axes.ravel():
    ax.axis("off")
for ax, (_, e) in zip(axes.ravel(), big.iterrows()):
    ax.imshow(thumbs[e.image_id], cmap="gray")
    ax.set_title(f"{e.image_id} {e.batch} {e.pixel_nm} nm", fontsize=8)
fig.suptitle("group G01 (thumbnails)", fontsize=10)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows.** The closest pairs are not copies of the same file (the noise differs) but separate exposures
# of the same scene, and they sit in **different batches**. Most images belong to such a group, and almost every group
# spans several batches. So a batch is not one lamella or one session that we can hold out cleanly; the same lamella
# turns up across batches, probably at different stages of polishing.
#
# Why this matters:
# * Validation: if a method is tuned on one frame and tested on its near-twin, the score will look better than it
#   will be on new lamellae. Cross-validation should be split by these groups, not by batch or at random.
# * The hidden test set may well contain more frames of these same lamellae.
# * Caveat: the 54 nm overview images all show similar holey film and might be grouped even when they show different
#   places; look at the montage before trusting a group.

# %% [markdown]
# ## 4. The four labels of one image
#
# Back to img_0001. Left: the raw SEM image. Then the four label maps A-D drawn with the fixed colour map.
# Look for differences: at this size they are almost invisible, which is the whole difficulty of the challenge.

# %%
img01 = to_display(load_image(IID))
L = load_labels(IID)
fig, axes = plt.subplots(1, 5, figsize=(20, 3.4))
axes[0].imshow(img01, cmap="gray")
axes[0].set_title(f"{IID} raw SEM")
for i, s in enumerate(SLOTS):
    axes[i + 1].imshow(L[i], cmap=LABEL_CMAP, vmin=0, vmax=4, interpolation="nearest")
    axes[i + 1].set_title(f"slot {s}")
for ax in axes:
    ax.axis("off")
fig.legend(handles=LEGEND, loc="lower center", ncol=5, frameon=False)
plt.tight_layout(rect=(0, 0.08, 1, 1))
plt.show()

# %% [markdown]
# Now the same labels as a **disagreement map**. Each pixel is coloured by how many distinct classes the four slots
# give it: black = all four agree, magenta = two classes, white = three or more. On the right, the label of slot A
# overlaid on the image for orientation.

# %%
def n_distinct(L: np.ndarray) -> np.ndarray:
    return np.stack([(L == c).any(0) for c in range(5)]).sum(0)


nd = n_distinct(L)
dis_rgb = np.zeros(nd.shape + (3,), np.uint8)
dis_rgb[nd == 2] = DISAGREE_RGB
dis_rgb[nd >= 3] = 255
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].imshow(dis_rgb)
axes[0].set_title(f"{IID}: where the 4 labels disagree ({100 * (nd > 1).mean():.2f}% of pixels)")
axes[1].imshow(overlay(img01, L[0]))
axes[1].set_title("slot A over the image")
for ax in axes:
    ax.axis("off")
axes[1].legend(handles=LEGEND[1:], loc="lower right", fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# Disagreement lives almost entirely on **thin lines along class boundaries** (one or two pixels wide: where exactly
# the lamella edge or the GIS edge is), plus a few **blobs** where one label has a region the others do not.
# The thin lines are mostly boundary placement; the blobs are the interesting, decision-changing errors.
#
# ### Zooming on the disagreements
#
# We pick the images where the slots disagree most about **cracks/holes** (the largest number of pixels that at
# least one slot calls crack but not all four), and zoom on the biggest disagreement blob in each.

# %%
def zoom_box(mask: np.ndarray, h: int = 160, w: int = 240) -> tuple[slice, slice]:
    """A h x w window centred on the largest connected blob of `mask`."""
    lab, n = ndi.label(ndi.binary_dilation(mask, iterations=3))
    if n == 0:
        cy, cx = np.array(mask.shape) // 2
    else:
        big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
        cy, cx = [int(v) for v in ndi.center_of_mass(lab == big)]
    y0 = int(np.clip(cy - h // 2, 0, mask.shape[0] - h))
    x0 = int(np.clip(cx - w // 2, 0, mask.shape[1] - w))
    return slice(y0, y0 + h), slice(x0, x0 + w)


per_image["crack_dis_px"] = per_image.crack_any_px * (1 - per_image.crack_agree_iou.fillna(1))
crack_cases = per_image.sort_values("crack_dis_px", ascending=False).head(4).image_id.tolist()
print("images with the most crack/hole disagreement:", crack_cases)

for iid in crack_cases[:3]:
    im = to_display(load_image(iid))
    Li = load_labels(iid)
    crack_dis = (Li == 3).any(0) & ~(Li == 3).all(0)
    ys, xs = zoom_box(crack_dis)
    fig, axes = plt.subplots(1, 6, figsize=(22, 3.2))
    axes[0].imshow(im, cmap="gray")
    axes[0].add_patch(Rectangle((xs.start, ys.start), xs.stop - xs.start, ys.stop - ys.start,
                                fill=False, ec="cyan", lw=2))
    axes[0].set_title(f"{iid}: full image, zoom box in cyan", fontsize=9)
    axes[1].imshow(im[ys, xs], cmap="gray")
    axes[1].set_title("raw zoom", fontsize=9)
    for i, s in enumerate(SLOTS):
        axes[i + 2].imshow(overlay(im[ys, xs], Li[i][ys, xs], alpha=0.45))
        n3 = int((Li[i] == 3).sum())
        axes[i + 2].set_title(f"slot {s}: {n3} crack px in image", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.legend(handles=LEGEND[1:], loc="lower center", ncol=4, frameon=False, fontsize=9)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()

# %% [markdown]
# In the zooms, compare the red regions across slots. Typical patterns: one slot marks a dark notch in the lamella
# edge as crack/hole and another calls it vacuum (first row); slots agree that a dark band is a crack but place its
# edges a few pixels apart (second row); one slot misses a region entirely. The raw zoom (second panel) is what a
# judge has to decide from.
#
# Note that a hole and vacuum look the same in the image: both are dark, empty space. Calling a dark region
# "crack/hole" rather than "vacuum" seems to depend on geometry (is it enclosed by or cut into the lamella?), not on
# its intensity. That is a convention the annotator applies, and the models apply it inconsistently.
#
# How often do the four slots agree on cracks/holes overall? For every image that has any crack pixel we compute
# "pixels all four call crack" divided by "pixels at least one calls crack".

# %%
ca = per_image.dropna(subset=["crack_agree_iou"])
print(f"{len(ca)} of {len(per_image)} images have crack/hole pixels in at least one slot")
print(f"4-way crack agreement (all / any): median {ca.crack_agree_iou.median():.2f}, "
      f"{(ca.crack_agree_iou == 0).sum()} images where no pixel is crack in all four slots")
n_slots_with_crack = per_slot.groupby("image_id").crack_px.apply(lambda s: int((s > 0).sum()))
print("number of slots that contain any crack pixel, per image:")
display(n_slots_with_crack.value_counts().sort_index().rename("images").to_frame().T)

# %% [markdown]
# ## 5. Movies
#
# Movies make the subtle differences much easier to see than side-by-side panels. All movies are downsampled
# (half resolution) and saved under `results/max/first_look/fibsem/`.

# %%
try:
    FONT = ImageFont.load_default(size=22)
except TypeError:  # older Pillow
    FONT = ImageFont.load_default()


def banner(rgb: np.ndarray, text: str, h: int = 48) -> np.ndarray:
    """Add a black strip with white text above an RGB frame."""
    out = Image.new("RGB", (rgb.shape[1], rgb.shape[0] + h))
    out.paste(Image.fromarray(rgb), (0, h))
    ImageDraw.Draw(out).text((10, (h - 24) // 2), text, fill=(255, 255, 255), font=FONT)
    return np.asarray(out)


def resize_rgb(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    """Box-average when shrinking (also averages out SEM noise), nearest-neighbour when enlarging."""
    shrink = w < rgb.shape[1]
    return np.asarray(Image.fromarray(rgb).resize((w, h), Image.BOX if shrink else Image.NEAREST))


def draw_box(rgb: np.ndarray, ys: slice, xs: slice, scale: float, color=(0, 255, 255)) -> np.ndarray:
    im = Image.fromarray(rgb)
    ImageDraw.Draw(im).rectangle([xs.start * scale, ys.start * scale, xs.stop * scale, ys.stop * scale],
                                 outline=color, width=3)
    return np.asarray(im)


def save_movie(path: Path, frames: list[np.ndarray], fps: float, target_mb: float = 2.0) -> Path:
    """H.264 mp4, constant quality but with the bitrate capped so the file stays near `target_mb`."""
    kbps = int(target_mb * 8000 * fps / len(frames))
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=None, macro_block_size=16,
                     pixelformat="yuv420p",
                     output_params=["-crf", "23", "-maxrate", f"{kbps}k", "-bufsize", f"{kbps}k"])
    print(f"{path.name}: {len(frames)} frames at {fps} fps, {path.stat().st_size / 1e6:.2f} MB")
    return path


# %% [markdown]
# ### Movie 1: the four labels blinking on one image
#
# The image with the most crack/hole disagreement, shown with the label of slot A, then B, C, D, then the raw image,
# repeated four times. Left: whole image (cyan box = zoom area). Right: the zoom, enlarged.
# Watch the red and yellow regions inside the box jump between frames: that is the difference between the labels.

# %%
BLINK_ID = crack_cases[0]
im = to_display(load_image(BLINK_ID))
Lb = load_labels(BLINK_ID)
ys, xs = zoom_box((Lb == 3).any(0) & ~(Lb == 3).all(0))
frames = []
for _ in range(4):
    for i, s in enumerate(SLOTS + ["raw"]):
        if s == "raw":
            full = overlay(im, np.zeros_like(Lb[0]))
            text = f"{BLINK_ID}   raw image (no label)"
        else:
            full = overlay(im, Lb[i], alpha=0.45)
            text = f"{BLINK_ID}   label slot {s}"
        left = draw_box(resize_rgb(full, 768, 512), ys, xs, 0.5)
        right = resize_rgb(full[ys, xs], 768, 512)
        frames.append(banner(np.concatenate([left, right], axis=1), text))
blink_path = save_movie(OUT / f"blink_slots_{BLINK_ID}.mp4", frames, fps=2, target_mb=1.5)
display(Video(str(blink_path), embed=True, width=900))

# %% [markdown]
# ### Movie 2: flipping through one batch
#
# All 25 images of `batch_01`, three per second. Left: the raw image. Right: the pixel-wise **majority** of the four
# labels (no key needed), with pixels where the four slots do not all agree painted magenta.
# Watch how the lamella shape changes from image to image, and where the magenta concentrates: along the lamella
# and GIS edges, and on cracks.

# %%
frames = []
for iid in data[data.batch == "batch_01"].image_id:
    im = to_display(load_image(iid))
    Li = load_labels(iid)
    maj, _ = majority(Li)
    ov = overlay(im, maj, alpha=0.4)
    dis = ndi.binary_dilation((Li != Li[0]).any(0), iterations=1)  # thicken 1 px so it survives downsampling
    ov[dis] = DISAGREE_RGB
    raw = np.repeat((im * 255).astype(np.uint8)[..., None], 3, axis=2)
    pane = np.concatenate([resize_rgb(raw, 768, 512), resize_rgb(ov, 768, 512)], axis=1)
    e = per_image.set_index("image_id").loc[iid]
    frames.append(banner(pane, f"{iid}  batch_01  {e['dtype']}  {e.pixel_nm} nm/px   "
                               f"disagreement {100 * e.disagree_frac:.2f}% of pixels"))
batch_path = save_movie(OUT / "batch_01_majority_overlay.mp4", frames, fps=3)
display(Video(str(batch_path), embed=True, width=900))

# %% [markdown]
# ### Movie 3: all 169 images, disagreement only
#
# A fast pass (8 per second) through the whole dataset, showing only the image and the disagreement pixels in magenta,
# so you get a feel for the variety of lamellae and how much the labels differ from image to image.

# %%
frames = []
for _, e in per_image.iterrows():
    grey, dis_half = half_frames[e.image_id]  # 512 x 768, prepared in section 2
    rgb = np.repeat(grey[..., None], 3, axis=2)
    rgb[dis_half] = DISAGREE_RGB
    frames.append(banner(rgb,
                         f"{e.image_id} {e.batch}  {e.pixel_nm} nm  dis {100 * e.disagree_frac:.2f}%"))
all_path = save_movie(OUT / "all_images_disagreement.mp4", frames, fps=8, target_mb=4.0)
display(Video(str(all_path), embed=True, width=640))

# %% [markdown]
# ## 6. What the proofread label looks like (using the key, for illustration only)
#
# Here we open `key.csv` to see which slot is the human one. **The test set has no key**: nothing in this section
# can be used directly to answer the challenge. It only helps us understand what kind of differences separate
# the proofread label from the models.
#
# First, where does the proofread label sit? (This is the slot bias noted before; we must not exploit it, the test
# set is likely shuffled.)

# %%
display(pd.crosstab(per_image.batch, per_image.proofread_slot, margins=True))

# %% [markdown]
# Next, the same zooms as before but now with the slots re-ordered by source: proofread first, then model 1, 2, 3.
# In the model panels, pixels that differ from the proofread label are outlined in magenta.

# %%
for iid in crack_cases[:3]:
    im = to_display(load_image(iid))
    Li = load_labels(iid)
    src = key_idx.loc[iid]
    order = ["proofread", "model_1", "model_2", "model_3"]
    by_src = {name: Li[SLOTS.index(src[src == name].index[0])] for name in order}
    ys, xs = zoom_box((Li == 3).any(0) & ~(Li == 3).all(0))
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.3))
    axes[0].imshow(im[ys, xs], cmap="gray")
    axes[0].set_title(f"{iid} raw zoom", fontsize=9)
    for k, name in enumerate(order):
        ov = overlay(im[ys, xs], by_src[name][ys, xs], alpha=0.45)
        if name != "proofread":
            diff = by_src[name][ys, xs] != by_src["proofread"][ys, xs]
            edge = diff & ~ndi.binary_erosion(diff)
            ov[edge] = DISAGREE_RGB
            n = int((by_src[name] != by_src["proofread"]).sum())
            title = f"{name} (slot {src[src == name].index[0]}): {n} px differ"
        else:
            title = f"proofread (slot {src[src == name].index[0]})"
        axes[k + 1].imshow(ov)
        axes[k + 1].set_title(title, fontsize=9)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# Look at the first row (img_0127): where the proofread crack region meets the vacuum, its border is a **straight
# line**, as if drawn with a polygon tool, while the model borders follow the image texture. If the human corrected
# labels with straight-edged strokes, that leaves a geometric fingerprint (long straight boundary segments) that
# needs no key to measure. We have only looked at a few images; this needs checking on all of them.
#
# Now in numbers. First, per-class IoU of each model against the proofread label, pooled over all 169 images
# (sum of intersections / sum of unions). Second, the mean fraction of pixels on which two sources disagree,
# for every pair of sources.

# %%
iou_tab = iou_parts.groupby(["source", "cls"])[["inter", "union"]].sum()
iou_tab = (iou_tab.inter / iou_tab.union).unstack("cls").drop(index="proofread")
iou_tab.columns = [CLASS_NAMES[c] for c in iou_tab.columns]
print("IoU vs proofread, pooled over all images:")
display(iou_tab.round(3))

pair_tab = pd.DataFrame(pair_rows).groupby("pair").diff_pct.agg(["mean", "median"]).sort_values("mean")
print("percent of pixels that differ between two sources:")
display(pair_tab.round(3))

# %% [markdown]
# How consistent is the human? For the closest look-alike pairs from section 3 we compare the **proofread** label of
# one frame with the proofread label of its twin. The frames are separate exposures and may be shifted by a pixel or
# two, so this is an upper bound on how much the human labels of the same scene differ.

# %%
def proofread_label(iid: str) -> np.ndarray:
    return load_labels(iid)[SLOTS.index(per_image.set_index("image_id").at[iid, "proofread_slot"])]


twins = pairs.head(10).copy()
twins["proofread_diff_pct"] = [100 * (proofread_label(a) != proofread_label(b)).mean()
                               for a, b in zip(twins.a, twins.b)]
display(twins.round(4))
print(f"median difference between proofread labels of twin frames: {twins.proofread_diff_pct.median():.3f}% of pixels "
      f"(compare with model vs proofread in the table above)")

# %% [markdown]
# A related question: if we pair up the four slots of one frame with the four slots of its twin so that matched labels
# are as similar as possible (a 4 x 4 assignment that uses **no key**), does each slot get matched to the slot holding
# the same source? The key is used only to check the answer.

# %%
link_rows = []
for a, b in zip(twins.a, twins.b):
    La, Lb = load_labels(a), load_labels(b)
    D = np.array([[(La[i] != Lb[j]).mean() for j in range(4)] for i in range(4)])
    ri, ci = linear_sum_assignment(D)
    src_a, src_b = key_idx.loc[a], key_idx.loc[b]
    link_rows.append(dict(a=a, b=b, matched=" ".join(f"{SLOTS[i]}-{SLOTS[j]}" for i, j in zip(ri, ci)),
                          all_same_source=all(src_a.iloc[i] == src_b.iloc[j] for i, j in zip(ri, ci))))
links = pd.DataFrame(link_rows)
display(links)
print(f"slot matching recovers the same source for all four slots in {links.all_same_source.sum()} of {len(links)} twin pairs")

# %% [markdown]
# **What this shows.** Each model gives almost the same output on two exposures of the same scene, and so does the
# human, so labels can be **linked across twin frames** without the key. Two consequences:
# * Within a look-alike group, the four slots of every frame can be sorted into four consistent "tracks", one per
#   source. Evidence can then be pooled over a whole group instead of judged frame by frame.
# * If hidden test images are new exposures of these same lamellae, their slots could be linked to training slots
#   whose source the key tells us. That would use only the training data we were given, but it is close to a
#   shortcut, so we should ask the organisers whether it is acceptable before relying on it.

# %% [markdown]
# Finally, some simple features of each label that need **no key** (computed per slot in section 2), averaged by
# source. `off_majority` = fraction of pixels where this slot differs from the 4-way majority; `alone_px` = pixels
# where this slot is the single dissenter against three others; `tiny_regions` = connected regions smaller than 50 px
# (specks); `crack_parts` = separate crack/hole blobs; `boundary_px` = length of all class boundaries.
#
# The last table asks: if we picked, in each image, the slot with the lowest (or highest) value of a feature,
# how often would we pick the proofread one? Ties are split evenly (if the proofread slot ties with one other for
# the minimum, it counts as 0.5). Chance is 25%.

# %%
feat_cols = ["off_majority", "alone_px", "tiny_regions", "crack_parts", "crack_px", "boundary_px", "regions"]
display(per_slot.groupby("source")[feat_cols].mean().round(4))


def pick_rate(df: pd.DataFrame, col: str, lowest: bool) -> float:
    hits = []
    for _, g in df.groupby("image_id"):
        v = g[col].to_numpy()
        best = v.min() if lowest else v.max()
        winners = g.source[v == best].tolist()
        hits.append(("proofread" in winners) / len(winners))
    return float(np.mean(hits))


pick = pd.DataFrame(
    [dict(feature=c, pick_lowest=pick_rate(per_slot, c, True), pick_highest=pick_rate(per_slot, c, False))
     for c in feat_cols]
).set_index("feature")
display((100 * pick).round(1).rename(columns=lambda c: c + " %"))

# %% [markdown]
# ## 7. What the challenge asks vs what we have
#
# | the challenge asks | what the data gives us |
# |---|---|
# | pick the proofread slot among A-D for each test image | 4 label maps per image; the 4 image copies are byte-identical, so only the labels differ |
# | work without ground truth on 169 hidden test images | 169 training images with `key.csv` (answer sheet), usable to develop and validate a method, not at test time |
# | robustness across images | 7 batches, mixed 8/16-bit, pixel sizes from 19.5 to 54 nm; most images are re-exposures of a few dozen lamellae, spread across batches |
# | judge segmentation quality | labels differ on well under 1% of pixels; differences sit on class boundaries and on small crack/hole regions |
# | (implicit) no shortcut | proofread is in slot A 59/169 times; must not be used. Zenodo record 21804785 (source images) must not be used |
#
# ### Observations that could feed a scoring method
#
# The numbers below are printed by the next cell from the tables above, so they stay in sync with the data.

# %%
pr_feat = per_slot.groupby("source")[feat_cols].mean()
# how central is each source: mean % of pixels it differs from the other three sources
pt = pd.DataFrame(pair_rows)
pt[["s1", "s2"]] = pt.pair.str.split(" vs ", expand=True)
centrality = pd.concat([pt.rename(columns={"s1": "src"}), pt.rename(columns={"s2": "src"})]).groupby("src").diff_pct.mean()
obs = [
    f"Labels differ on {100 * per_image.disagree_frac.median():.2f}% of pixels in the median image "
    f"(max {100 * per_image.disagree_frac.max():.1f}%). Any score has to focus on the few disagreement pixels; "
    "whole-image metrics are drowned by the agreeing majority.",
    "Mean % of pixels where a source differs from the other three: "
    + ", ".join(f"{k} {v:.3f}" for k, v in centrality.sort_values().items())
    + ". The proofread label is not the most central one: model_1 sits about as close to everyone, which is why "
    "consensus alone cannot find the proofread label reliably.",
    f"Picking the slot closest to the pixel-wise 4-way majority finds the proofread label "
    f"{100 * pick.at['off_majority', 'pick_lowest']:.1f}% of the time (chance 25%). The earlier figure of 27.8% "
    "used a different agreement measure, so the exact definition of consensus matters.",
    f"Fewest tiny regions (< 50 px specks): picks proofread {100 * pick.at['tiny_regions', 'pick_lowest']:.1f}% "
    f"of the time; mean specks per label: "
    + ", ".join(f"{s} {pr_feat.at[s, 'tiny_regions']:.1f}" for s in pr_feat.index)
    + ". model_2 and model_3 are noisier than proofread and model_1, so label cleanliness can rule out some slots "
    "but does not separate proofread from model_1.",
    f"Cracks/holes are the weak class: IoU vs proofread "
    + ", ".join(f"{m} {iou_tab.at[m, 'crack/hole']:.2f}" for m in iou_tab.index)
    + f"; {len(ca)} images contain crack pixels and the 4-way crack agreement has median "
    f"{ca.crack_agree_iou.median():.2f}. Checking crack regions against the image (dark, sharp-edged holes vs "
    "smooth vacuum) is a candidate image-label consistency feature.",
    f"The data is heterogeneous and repetitive: {int((per_image['dtype'] == 'uint16').sum())} of 169 images are "
    f"16-bit, pixel sizes range {per_image.pixel_nm.min()}-{per_image.pixel_nm.max()} nm, and {n_in} images fall "
    f"into {len(groups)} look-alike groups that cross batches. Validate by group; proofread labels of twin frames "
    f"differ by a median {twins.proofread_diff_pct.median():.2f}% of pixels.",
    f"Slots link across twin frames: a key-free 4 x 4 matching between the labels of two look-alike frames pairs "
    f"each slot with the same source in {links.all_same_source.sum()} of {len(links)} twin pairs. Evidence can be "
    "pooled per source over a whole look-alike group.",
]
print(f"(notebook ran in {time.time() - T_START:.0f} s)\n")
for i, o in enumerate(obs, 1):
    print(f"{i}. {o}\n")

# %% [markdown]
# ### Open questions
#
# * What exactly does `adaptive_polish` mean, and are the batches separate grids or sessions? (Ask the organisers.)
# * Were the proofread labels made by correcting the output of one of these three models? If so, the proofread
#   label would sit unusually close to that model, which is worth checking without the key (for example, which
#   slot pair is closest in each image).
# * Is the hidden test set drawn from the same lamellae (new exposures of the look-alike groups found here), and are
#   its slots shuffled? If so, is linking test slots to training slots through twin frames allowed?
# * Does the proofread label carry a drawing-tool fingerprint (straight polygon edges) on more than the few images
#   we looked at?
