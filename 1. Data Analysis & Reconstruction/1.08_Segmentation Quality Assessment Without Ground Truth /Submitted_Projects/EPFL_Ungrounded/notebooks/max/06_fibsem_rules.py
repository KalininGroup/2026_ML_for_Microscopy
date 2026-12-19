# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
# ---

# %% [markdown]
# # FIB-SEM lamellae: what the image shows and what a label must look like (T011)
#
# This is the T011 notebook. Before any check is written, it sets out what these images are, what the microscope is
# doing when it takes them, and so what a correct label must look like. Everything here is seen **without the key**:
# `key.csv` is not read, and when a single label is shown it is slot A, which says nothing about whether it is the
# proofread one. The checks, the damage test and, last, the key check will be added as later sections.
#
# **What we are trying to do.** Each image comes with four candidate labels: one proofread by a person, three from
# models. We want a score for each label that says how likely it is to be right, computed from the image and that
# label alone. We never compare a label with the other three, because the organisers do not want the labels combined.
# So the score has to come from rules that any correct label obeys: where each class can sit, what each class looks
# like in the image, and whether the class boundaries follow edges in the image.

# %%
import collections
import itertools
import os
import re
from pathlib import Path

# DATA_DIR, HACK_USER and RESULTS_DIR from CLAUDE.local.md when the kernel was started without them (e.g. VS Code).
_local = next((p / "CLAUDE.local.md" for p in [Path.cwd(), *Path.cwd().parents] if (p / "CLAUDE.local.md").exists()), None)
if _local:
    for k, v in re.findall(r"^(DATA_DIR|HACK_USER|RESULTS_DIR)=(.+)$", _local.read_text(), re.M):
        os.environ.setdefault(k, v.strip())

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage as ndi

from hack.common import paths
from hack.features import fibsem as F

CLASS_NAMES = ["background", "GIS", "lamella", "crack/hole", "vacuum"]
SHORT = ["bg", "GIS", "lam", "crack", "vac"]
CLASS_RGB = np.array([[60, 60, 60], [255, 140, 0], [30, 160, 60], [230, 20, 30], [255, 225, 25]], dtype=np.uint8)
LABEL_CMAP = ListedColormap(CLASS_RGB / 255)
LEGEND = [Patch(color=CLASS_RGB[i] / 255, label=f"{i} {n}") for i, n in enumerate(CLASS_NAMES)]
RNG = np.random.default_rng(0)


def display(img: np.ndarray) -> np.ndarray:
    """Normalised image (1st percentile 0, 99th 1) clipped to [0, 1] for display."""
    return np.clip(img, 0, 1)


def overlay(img: np.ndarray, lab: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """RGB uint8: grey image with the classes 1-4 tinted on top, background left as is."""
    grey = np.repeat((display(img) * 255)[..., None], 3, axis=2)
    a = np.where(lab[..., None] > 0, alpha, 0.0)
    return (grey * (1 - a) + CLASS_RGB[lab].astype(np.float32) * a).astype(np.uint8)


# %% [markdown]
# ## 1. The experiment
#
# **Why a lamella.** Cryo-electron tomography (cryo-ET) images the inside of frozen cells in 3D at near-molecular
# detail, but the electron beam only goes through samples thinner than about 200-300 nm. Cells frozen on an EM grid
# are several micrometres thick. So a thin slab is cut out of them: a **lamella**, a window of cell that stays attached
# to the surrounding material at its two ends and is then moved to the cryo-electron microscope.
#
# **The microscope.** The slab is cut in a dual-beam microscope, a FIB-SEM, which points two beams at the same spot
# from different angles:
# - the **focused ion beam (FIB)** removes material (milling). It meets the sample at a shallow angle and removes a box
#   of material on each side of the future lamella, leaving the slab in between;
# - the **scanning electron microscope (SEM)** takes pictures without removing anything, and is used to watch the
#   milling. All 169 images here are SEM images (the TIFF metadata says `"beam_type": "ELECTRON"`).
#
# **The protective layer (GIS).** Before milling, the needle of a gas injection system (GIS) lays a thin
# platinum-containing layer on the sample surface. Where the ion beam first meets the lamella, its front edge, this
# layer protects it from being worn away and makes the milling more even. In the labels this is the class GIS: a thin
# strip along one long edge of the lamella.
#
# **Milling in steps.** Milling goes from coarse to fine and ends with gentle polishing passes that bring the lamella
# to its final thickness. The SEM image taken after a step is how the operator, or an automated pipeline, checks the
# result: is the lamella still there, is the protective layer intact, has it cracked. Every image here sits in a folder
# called `adaptive_polish`, so all come from the polishing stage. Segmenting these images is what lets a pipeline make
# those checks by itself, and that is where the four labels come from (FIB-SEM paper, Glen et al. 2026, see
# `notes/sam.md`).
#
# **How the SEM image looks.** This is our reading of the images below; the files carry no description of the
# geometry.
# - The milled boxes are **vacuum**: nothing is left there to send electrons back, so they are the darkest part of the
#   image (the darkest class in 168 of 169 images, section 5).
# - The **lamella** bridges the milled window. It is seen at an angle, so its face is visible.
# - The **GIS** strip lies along the edge of the lamella that faces the bottom of the image, in every image we looked
#   at. The faint vertical stripes on many lamella faces fit this: ion milling leaves stripes ("curtains") along the
#   direction of the ion beam, which runs from the front edge into the lamella.
# - **Background** is everything not milled: the bulk material on both sides of the window, with its surface specks.
#   Many images also show thin dark slits beside the window. They look like stress-relief cuts, milled to keep the
#   lamella from bending, but that is a guess.
# - **Cracks and holes** are places where the lamella broke or was milled through. They are dark, close to vacuum,
#   because there is nothing behind them.

# %% [markdown]
# The same layout drawn as an idealised label: the picture a correct label should roughly match. Each check in T011
# tests one part of it.

# %%
# An idealised label of the layout described above, drawn by hand (not taken from any file).
H, W = 200, 300
ideal = np.zeros((H, W), np.uint8)
ideal[:, 110:190] = F.VACUUM  # the milled window
ideal[80:120, 110:190] = F.LAMELLA  # the lamella bridging the window
ideal[120:128, 110:190] = F.GIS  # protective layer on its front edge
ideal[88:120, 172:176] = F.CRACK  # a crack, inside the lamella
fig, ax = plt.subplots(figsize=(7, 4.7))
ax.imshow(ideal, cmap=LABEL_CMAP, vmin=0, vmax=4, interpolation="nearest")
for y, txt in [(40, "vacuum: milled away\n(dark in the image)"), (100, "lamella"), (165, "vacuum")]:
    ax.text(140, y, txt, ha="center", va="center", fontsize=9)
ax.annotate("GIS (platinum),\nfront edge", xy=(180, 125), xytext=(205, 150), fontsize=9,
            color="white", arrowprops=dict(arrowstyle="->", color="white"))
ax.annotate("crack, inside\nthe lamella", xy=(174, 95), xytext=(205, 62), fontsize=9, color="white",
            arrowprops=dict(arrowstyle="->", color="white"))
ax.text(55, 100, "background:\nbulk material,\nnot milled", ha="center", va="center", color="white", fontsize=9)
ax.text(245, 100, "background", ha="center", va="center", color="white", fontsize=9)
ax.set_title("Idealised layout of one SEM image (drawn by hand)")
ax.axis("off")
plt.show()

# %% [markdown]
# ## 2. The data
#
# There are 169 images, all 1536 x 1024 pixels, in 7 batches. They mix 8-bit and 16-bit files and five pixel sizes,
# so the image can be anything from 30 um to 83 um wide. The loader (`hack.features.fibsem.load_fibsem`) puts every
# image on the same scale (1st percentile at 0, 99th percentile at 1) and returns the pixel size in nm, so the checks
# can work in nm rather than in pixels.

# %%
table = pd.read_csv(paths.fibsem_root() / "data.csv")[["image_id", "image"]]
table["batch"] = table["image"].str.split("/").str[2]
table["stage"] = table["image"].str.split("/").str[3]
meta = []
for iid in table.image_id:
    raw, px = F.read_image(iid)
    meta.append(dict(image_id=iid, bit_depth=8 * raw.dtype.itemsize, pixel_nm=round(px, 1), height=raw.shape[0],
                     width=raw.shape[1]))
table = table.merge(pd.DataFrame(meta), on="image_id")
table["group"] = table.bit_depth.astype(str) + "-bit, " + table.pixel_nm.astype(str) + " nm"
table["field_um"] = (table.width * table.pixel_nm / 1000).round(1)
print("milling stage in the folder names:", table.stage.unique())
print("image sizes:", table.groupby(["height", "width"]).size().to_dict())
summary = table.groupby(["bit_depth", "pixel_nm"]).agg(images=("image_id", "size"), field_width_um=("field_um", "first"),
                                                       batches=("batch", lambda b: ", ".join(sorted(set(b)))))
summary

# %% [markdown]
# ## 3. One image, read from top to bottom
#
# img_0002 at 26 nm per pixel, the most common kind. Left: the raw image. Middle: the label in slot A. Right: the
# intensity down one column through the middle of the window (cyan line), shaded by the class the label gives each
# row.
#
# Going down the profile:
# - vacuum at the top: dark and flat;
# - a bright spike where vacuum meets lamella. Edges look bright in SEM images, because more electrons escape from an
#   edge than from a flat surface, so class boundaries show up as thin bright lines. Check 6 (boundaries on edges)
#   relies on this;
# - the lamella: mid-grey, getting slowly brighter towards its front edge;
# - the GIS: only 9 px thick here, and another bright line;
# - vacuum again, then the bulk material at the bottom of the window (background).
#
# So down this column the order is vacuum, lamella, GIS, vacuum. Section 6 checks whether that holds everywhere.

# %%
f = F.load_fibsem("img_0002")
lab = f.labels["A"]
cols_with_lamella = np.where((lab == F.LAMELLA).any(0))[0]
col = int(np.median(cols_with_lamella))

fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
ax[0].imshow(display(f.image), cmap="gray")
ax[0].set_title(f"{f.image_id}: SEM image, {f.pixel_nm:.0f} nm per pixel")
ax[1].imshow(overlay(f.image, lab))
ax[1].axvline(col, color="cyan", lw=1)
ax[1].set_title("label in slot A over the image; cyan: the column profiled on the right")
ax[1].legend(handles=LEGEND[1:], loc="lower right", fontsize=7)
for a in ax[:2]:
    a.axis("off")
prof = f.image[:, col]
ax[2].plot(prof, np.arange(len(prof)), color="k", lw=0.6)
runs = np.r_[0, np.where(np.diff(lab[:, col]))[0] + 1, len(prof)]
for r0, r1 in zip(runs[:-1], runs[1:]):
    k = lab[r0, col]
    ax[2].axhspan(r0, r1, color=CLASS_RGB[k] / 255, alpha=0.35, lw=0)
    ax[2].text(1.6, (r0 + r1) / 2, f"{CLASS_NAMES[k]} ({r1 - r0} px)", va="center",
               fontsize=8)
ax[2].set_ylim(len(prof), 0)
ax[2].set_xlim(-0.4, 2.6)
ax[2].set_xlabel("normalised intensity")
ax[2].set_ylabel("row (top of the image at the top)")
ax[2].set_title(f"intensity down column {col}, shaded by the class of slot A")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Twelve images, from every bit depth and pixel size
#
# Slot A on each, picked evenly within each group. The layout of section 1 holds in all twelve, including the 54 nm
# overviews where the field is twice as wide. What else they show:
# - **Repeats.** img_0002 and img_0086 are two exposures of the same lamella, and so are img_0009 and img_0153. 131 of
#   the 169 images fall into 36 such look-alike groups (notebook 01), so any evaluation must keep a group together.
# - **The lamella is not always a neat rectangle.** It can be tilted, with diagonal edges (img_0001), have a large piece
#   broken away (img_0169, where the window also holds bright debris that the label leaves as background), or have a
#   stepped front edge (img_0009, img_0153).
# - **Its brightness is not uniform.** There are bright patches on img_0015, img_0167 and img_0059, probably from
#   charging or changes in thickness, and the lamella is darker than its surroundings at 54 nm (img_0001, img_0014).
# - **Noise.** The 16-bit 54 nm images (img_0014, img_0158) are grainy, so a check that reads pixel values must
#   average over a few pixels there.
# - **Dark holes in the bulk material** (the 54 nm images, img_0015, img_0028, img_0169) are background. A label should
#   not call them vacuum: slot A of img_0015 has a speck of vacuum in one of them (bottom right).

# %%
quota = {"8-bit, 26.0 nm": 3, "8-bit, 27.0 nm": 1, "8-bit, 32.6 nm": 2, "8-bit, 54.0 nm": 1, "16-bit, 19.5 nm": 1,
         "16-bit, 27.0 nm": 2, "16-bit, 54.0 nm": 2}
picks = []
for g, k in quota.items():
    ids = list(table.loc[table.group == g, "image_id"])
    picks += [(g, ids[int(i)]) for i in np.linspace(0, len(ids) - 1, k)]
fig, axes = plt.subplots(4, 3, figsize=(18, 16))
for a, (g, iid) in zip(axes.flat, picks):
    f = F.load_fibsem(iid)
    a.imshow(overlay(f.image, f.labels["A"], alpha=0.35))
    a.set_title(f"{iid}, {g}, field {1536 * f.pixel_nm / 1000:.0f} um wide", fontsize=10)
    a.axis("off")
fig.legend(handles=LEGEND[1:], loc="lower center", ncol=4)
plt.tight_layout(rect=(0, 0.02, 1, 1))
plt.show()

# %% [markdown]
# ## 5. What each class looks like
#
# One pass over all 169 images and their 676 labels collects what the next sections need: which classes touch, the
# order of the classes down each column, a sample of pixel values per class, and where the four labels differ. Pixel
# values come from slot A only. That is enough for the shape of the distributions, since the four labels differ on
# about 0.5% of pixels.

# %%
# One pass over all 169 images and their 676 labels: class-pair contacts, transitions down the columns, column
# orders, a sample of pixel values per class (slot A), and where the four labels differ.
contacts, directed, orders, samples, disagree = [], [], collections.Counter(), [], []
for iid, g in zip(table.image_id, table.group):
    f = F.load_fibsem(iid)
    L = np.stack([f.labels[s] for s in F.SLOTS])
    disagree.append(dict(image_id=iid, share=float((L != L[0]).any(0).mean())))
    for s, lab in f.labels.items():
        und = np.zeros((5, 5), int)
        for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:])):
            d = a != b
            np.add.at(und, (a[d], b[d]), 1)
        und = und + und.T
        contacts.append({f"{SHORT[i]} | {SHORT[j]}": und[i, j] for i, j in itertools.combinations(range(5), 2)}
                        | dict(image_id=iid, slot=s, group=g))
        a, b = lab[:-1], lab[1:]
        d = a != b
        down = np.zeros((5, 5), int)
        np.add.at(down, (a[d], b[d]), 1)
        directed.append({f"{SHORT[i]} above {SHORT[j]}": down[i, j] for i in range(5) for j in range(5) if i != j}
                        | dict(image_id=iid, slot=s, group=g))
    lab = f.labels["A"]
    for c in range(0, lab.shape[1], 8):
        cl = lab[:, c]
        keep = np.r_[True, cl[1:] != cl[:-1]]
        orders[(g, " - ".join(SHORT[k] for k in cl[keep]))] += 1
    for k in range(5):
        v = f.image[lab == k]
        if v.size:
            samples.append(pd.DataFrame(dict(image_id=iid, group=g, cls=k,
                                             value=RNG.choice(v, size=min(v.size, 3000), replace=False))))
contacts, directed = pd.DataFrame(contacts), pd.DataFrame(directed)
samples, disagree = pd.concat(samples, ignore_index=True), pd.DataFrame(disagree)
print(f"{len(contacts)} labels, {len(samples)} sampled pixels")

# %%
fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
bins = np.linspace(-0.6, 2.2, 120)
for k in range(5):
    v = samples.loc[samples.cls == k, "value"]
    ax[0].hist(v, bins=bins, density=True, histtype="step", lw=1.6, color=CLASS_RGB[k] / 255,
               label=CLASS_NAMES[k])
ax[0].set_xlabel("normalised intensity (each image: 1st percentile 0, 99th percentile 1)")
ax[0].set_ylabel("density")
ax[0].set_title("pixel values per class, all 169 images pooled (slot A)")
ax[0].legend(fontsize=8)
per_image = samples.groupby(["image_id", "cls"]).value.median().unstack()
order = per_image[F.LAMELLA].sort_values().index
for k in range(5):
    ax[1].plot(np.arange(len(order)), per_image.loc[order, k], ".", ms=3, color=CLASS_RGB[k] / 255,
               label=CLASS_NAMES[k])
ax[1].set_xlabel("image, sorted by the median of its lamella")
ax[1].set_ylabel("median normalised intensity")
ax[1].set_title("median per class in each image")
plt.tight_layout()
plt.show()
print("how often each class is the darkest / the brightest of the image (by median):")
print(pd.DataFrame({"darkest": per_image.idxmin(axis=1).map(dict(enumerate(CLASS_NAMES))).value_counts(),
                    "brightest": per_image.idxmax(axis=1).map(dict(enumerate(CLASS_NAMES))).value_counts()})
      .fillna(0).astype(int))

# %% [markdown]
# What this shows:
# - **Vacuum** is the darkest class in 168 of 169 images, and **cracks/holes** sit just above it: both are dark because
#   there is nothing behind them. A crack that is bright in the image is suspect.
# - **Background, GIS and lamella overlap almost entirely** in brightness, and which of them is brightest changes from
#   image to image (right panel). Brightness alone cannot tell GIS from lamella; that takes position (GIS is a thin
#   strip on the lamella edge), texture, or the edge between them.
# - The median of the lamella ranges from 0.2 to 0.85 across images. So what each class looks like must be learned per
#   image, from the label being scored, not fixed once for all images. Check 5 is set up this way.
#
# ## 6. Where each class sits
#
# Three tables over all 676 labels, without the key:
# 1. which classes touch, in any direction: the share of labels where the pair touches, and the boundary length in
#    pixels;
# 2. the same down the columns, with the direction kept: "lam above vac" counts the pixels where lamella sits directly
#    above vacuum;
# 3. the order of the classes met going down a column (every 8th column of slot A): the four most common orders per
#    group.

# %%
pairs = [c for c in contacts.columns if " | " in c]
v = contacts[pairs]
pd.DataFrame({"share of labels": (v > 0).mean().round(2),
              "median length, px (when present)": v.where(v > 0).median().round(0),
              "90th percentile, px": v.quantile(0.9).round(0), "max, px": v.max()}).sort_values("share of labels")

# %%
tr = [c for c in directed.columns if " above " in c]
v = directed[tr]
pd.DataFrame({"share of labels": (v > 0).mean().round(2),
              "median length, px (when present)": v.where(v > 0).median().round(0),
              "90th percentile, px": v.quantile(0.9).round(0), "max, px": v.max()}).sort_values("share of labels")

# %%
rows = []
for g in sorted(table.group.unique()):
    tot = sum(n for (gg, _), n in orders.items() if gg == g)
    for n, o in sorted(((n, o) for (gg, o), n in orders.items() if gg == g), reverse=True)[:4]:
        rows.append(dict(group=g, order_top_to_bottom=o, share_of_columns=round(n / tot, 2)))
pd.DataFrame(rows).set_index(["group", "order_top_to_bottom"])

# %% [markdown]
# What the tables say:
# - Five contacts occur in every label: background with GIS, lamella and vacuum, and GIS with lamella and vacuum.
#   Lamella touches vacuum in 87% of labels (its top edge).
# - Going down a column, the order is **vacuum, lamella, GIS, vacuum** in every group, including the 54 nm overviews.
#   60% to 80% of the columns are background only, because the window covers only a fifth to a third of the width.
# - The three long transitions (vacuum to lamella, lamella to GIS, GIS to vacuum) are about 430 px each, the width of
#   the window. The three that break the order are short, but common:
#
# | down a column | means | labels with it | median length |
# |---|---|---|---|
# | lamella above vacuum | no GIS under the lamella | 38% | 5 px |
# | vacuum above GIS | no lamella above the GIS | 42% | 3 px |
# | GIS above lamella | order flipped | 42% | 2 px |
#
# - Cracks touch every class, and legitimately so: a crack through the whole lamella meets the vacuum above and the
#   GIS below (img_0015 in section 4). Only crack-background contacts and cracks below the GIS are rare (2-3% of
#   labels).
#
# Short and common is what the differences between labels look like (1-2 px lines), so these order breaks could be
# the signal we want. They could also be real geometry. Below is one typical case of each, taken at the 75th
# percentile of its length rather than the worst one, with magenta marking the pixels.

# %%
def crop_around(mask: np.ndarray, h: int = 120, w: int = 180) -> tuple[slice, slice]:
    """An h x w window centred on the densest part of `mask`."""
    density = ndi.uniform_filter(mask.astype(np.float32), size=(h // 2, w // 2))
    r, c = np.unravel_index(int(density.argmax()), mask.shape)
    r0 = int(np.clip(r - h // 2, 0, mask.shape[0] - h))
    c0 = int(np.clip(c - w // 2, 0, mask.shape[1] - w))
    return slice(r0, r0 + h), slice(c0, c0 + w)


breaks = [("lam above vac", F.LAMELLA, F.VACUUM), ("vac above GIS", F.VACUUM, F.GIS), ("GIS above lam", F.GIS, F.LAMELLA)]
fig, axes = plt.subplots(len(breaks), 3, figsize=(16, 4.3 * len(breaks)))
for row, (name, up, down) in zip(axes, breaks):
    v = directed[name]
    target = v[v > 0].quantile(0.75)  # a typical case, not the worst
    pick = directed.loc[(v - target).abs().idxmin()]
    f = F.load_fibsem(pick.image_id)
    lab = f.labels[pick.slot]
    hit = np.zeros(lab.shape, bool)
    hit[:-1] = (lab[:-1] == up) & (lab[1:] == down)
    rs, cs = crop_around(hit)
    row[0].imshow(overlay(f.image, lab, alpha=0.3))
    row[0].contour(hit, levels=[0.5], colors="magenta", linewidths=2)
    row[0].add_patch(plt.Rectangle((cs.start, rs.start), cs.stop - cs.start, rs.stop - rs.start, fill=False,
                                   ec="cyan", lw=1.5))
    row[0].set_title(f"'{name}': {pick.image_id} slot {pick.slot}, {int(pick[name])} px", fontsize=10)
    row[1].imshow(display(f.image[rs, cs]), cmap="gray", interpolation="nearest")
    row[1].set_title("image, cyan box", fontsize=10)
    row[2].imshow(overlay(f.image[rs, cs], lab[rs, cs], alpha=0.45), interpolation="nearest")
    yy, xx = np.nonzero(hit[rs, cs])
    row[2].plot(xx, yy + 0.5, "s", ms=3, mfc="none", mec="magenta")
    row[2].set_title("label, magenta: the transition", fontsize=10)
    for a in row:
        a.axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# What the three cases show:
# - **Lamella above vacuum** (img_0071, slot B). Where the lamella meets the right wall of the window, the label puts
#   ragged fingers of lamella, with holes in them, up into the vacuum. The image shows at most a faint grey strip
#   along the wall. The ragged shape looks like a label error, though a thin strip of material may really be there.
# - **Vacuum above GIS** (img_0006, slot B). A dark notch really does cut into the GIS here, and the label follows it:
#   this is real geometry. The second magenta spot is a small dark pit inside the GIS that the label calls vacuum. The
#   image is dark there too, so it is a matter of taste rather than a clear error.
# - **GIS above lamella** (img_0012, slot D). A crack reaches the front edge, and where crack, lamella and GIS meet,
#   the label leaves a pocket of lamella one or two pixels wide inside the GIS. Hard to call either way.
#
# So the order breaks mix label errors with real shapes. That is fine for a feature, provided the damage test shows
# that they grow when a boundary is moved or fragments are added, but they cannot be a hard rule. Keeping each of
# the three as its own feature lets T013 weigh them.
#
# ## 7. Where the four labels differ
#
# This is not used for any feature (no agreement). It only shows how small the differences are that a check must
# detect. The image is the one with the median share of differing pixels, and the crop sits on the GIS strip in all
# four slots.

# %%
med = disagree.share.median()
iid = disagree.loc[(disagree.share - med).abs().idxmin(), "image_id"]
f = F.load_fibsem(iid)
L = np.stack([f.labels[s] for s in F.SLOTS])
diff = (L != L[0]).any(0)
near_gis = ndi.binary_dilation((L == F.GIS).any(0), iterations=3)
rs, cs = crop_around(diff & near_gis, h=70, w=110)
fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), gridspec_kw=dict(width_ratios=[1.5, 1, 1, 1, 1]))
axes[0].imshow(display(f.image), cmap="gray")
yy, xx = np.nonzero(diff)
axes[0].plot(xx, yy, ",", color="magenta")
axes[0].add_patch(plt.Rectangle((cs.start, rs.start), cs.stop - cs.start, rs.stop - rs.start, fill=False, ec="cyan"))
axes[0].set_title(f"{iid}: magenta where the 4 labels differ ({diff.mean():.2%} of pixels)", fontsize=10)
for a, s in zip(axes[1:], F.SLOTS):
    a.imshow(overlay(f.image[rs, cs], f.labels[s][rs, cs], alpha=0.5), interpolation="nearest")
    a.set_title(f"slot {s}, cyan box", fontsize=10)
for a in axes:
    a.axis("off")
plt.tight_layout()
plt.show()
print("share of pixels where the four labels differ, over the 169 images:")
print(disagree.share.describe(percentiles=[0.1, 0.5, 0.9]).round(4).to_string())

# %% [markdown]
# The four labels differ on 0.5% of the pixels in the median image (0.3% to 2.5% from the 10th to the 90th
# percentile). Almost all of it lies on class boundaries: thin lines along the top of the lamella, both sides of the
# GIS strip and the walls of the window, plus a few blobs. In the crop, the four slots put the end of the GIS strip a
# few pixels apart. A check that averages over the whole image cannot see this; it has to count pixels at the
# boundaries.
#
# ## 8. What this means for the checks
#
# The layout is the same in every image, so a correct label has to follow it. Here are the checks of T011, with what
# this notebook changed:
#
# | check | what it counts | from this notebook |
# |---|---|---|
# | 1. forbidden neighbours | boundary length, in nm, between classes that should never touch | only crack-background is rare enough to forbid; every other pair occurs in real lamellae |
# | 2. cracks outside the lamella | crack pixels outside the filled lamella-GIS-crack object, and cracks below the GIS | "enclosed by lamella" is too strict: a crack can cross the whole lamella |
# | 3. one object | pieces of lamella, GIS or crack outside the largest one | unchanged; add the same for vacuum: pieces besides the two windows (205 of 676 labels have some, like the speck in a hole of img_0015) |
# | 4. layer order | length of each of the three order breaks down a column, kept apart | a mix of label errors and real notches: a feature, not a rule |
# | 5. class appearance | how well the label separates the classes in this image | vacuum and cracks are dark; GIS, lamella and background overlap in brightness, so texture or position is needed, learned per image |
# | 6. boundaries on edges | gradient on the label boundary against the boundary moved a few pixels | edges are bright lines in SEM images (section 3), so true boundaries should sit on them |
#
# Open questions:
# - The GIS faces the bottom of the image in all twelve images looked at, and in the column orders of every group. If
#   the hidden test set has rotated or flipped images, check 4 must first find the orientation from the label, for
#   example from which side of the lamella the GIS lies on.
# - The physics in section 1 is our reading of the images. The organisers or the FIB-SEM paper could confirm the
#   viewing geometry, and what the dark slits beside the window are.

# %% [markdown]
# ## 9. Checks 1-4 on the images
#
# The four checks of section 8 that read the label only, now as code in `hack.features.fibsem_checks`. Each returns
# named values (lengths in nm, areas in nm^2, so images of different pixel sizes compare) and a map of suspect
# pixels. In the figures below the maps are grouped in three colours: **misplaced crack** (checks 1 and 2: a crack
# touching the bulk, or a crack outside the lamella), **stray pieces** (check 3: lamella, GIS or vacuum away from where
# it belongs) and **sequence misfit** (check 4). The suspect pixels are thickened by 2 px so that small ones show;
# the label is drawn as thin white outlines, and the three largest suspect regions are boxed.
#
# Three things were changed in check 4 after looking at maps like these, because they flagged geometry rather than
# label errors:
# - background between vacuum above and vacuum below is the bulk at the two ends of the lamella, where it is anchored
#   and the walls of the window step inwards: kept as a value (`bg_between_windows_nm2`) but not blamed;
# - background inside the window must be enclosed along its row as well as its column; otherwise every column running
#   just inside a wall was flagged;
# - a crack may touch any class inside the window: in img_0015 all four labels show a crack running through the whole
#   lamella and its GIS. Only a crack below the GIS stays an error.

# %%
from hack.features import fibsem_checks as C
from hack.features import fibsem_damage as D

# Three groups of checks, coloured with the first three categorical slots, in fixed order.
GROUPS = {"misplaced crack": (["forbidden", "crack_out"], "#257de0"),
          "stray pieces": (["stray"], "#f47230"),
          "sequence misfit": (["sequence"], "#00b894")}


def hex_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


def check_overlay(img: np.ndarray, maps: dict[str, np.ndarray], grow: int = 2) -> np.ndarray:
    """Grey image with the suspect pixels of each group of checks painted, thickened by `grow` px."""
    rgb = np.repeat((display(img) * 255).astype(np.uint8)[..., None], 3, axis=2)
    for names, colour in GROUPS.values():
        hit = np.maximum.reduce([maps[n] for n in names]) > 0
        if grow and hit.any():
            hit = ndi.binary_dilation(hit, iterations=grow)
        rgb[hit] = hex_rgb(colour)
    return rgb


def show_checks(ax, f, slot: str, n_boxes: int = 3) -> dict[str, float]:
    lab = f.labels[slot]
    vals, maps = C.run_label_checks(lab, f.image, f.pixel_nm)
    ax.imshow(check_overlay(f.image, maps))
    ax.contour(lab, levels=[0.5, 1.5, 2.5, 3.5], colors="white", linewidths=0.4, alpha=0.7)
    reg = C.regions(np.maximum.reduce(list(maps.values())), f.pixel_nm).head(n_boxes)
    for _, g in reg.iterrows():
        ax.add_patch(plt.Rectangle((g.left - 6, g.top - 6), g.right - g.left + 12, g.bottom - g.top + 12, fill=False,
                                   ec="white", lw=1))
    total = sum(vals[k] for k in ["crack_outside_nm2", "stray_object_nm2", "stray_vacuum_nm2", "misfit_nm2"])
    ax.set_title(f"{f.image_id} slot {slot}, {f.pixel_nm:.0f} nm: {total / 1e6:.2f} um2 suspect", fontsize=10)
    ax.axis("off")
    return vals


cases = [("img_0169", "A"), ("img_0015", "A"), ("img_0015", "B"), ("img_0071", "B"), ("img_0012", "D"),
         ("img_0006", "B"), ("img_0001", "A"), ("img_0059", "A"), ("img_0014", "A")]
fig, axes = plt.subplots(3, 3, figsize=(18, 13))
for a, (iid, s) in zip(axes.flat, cases):
    show_checks(a, F.load_fibsem(iid), s)
fig.legend(handles=[Patch(color=c, label=n) for n, (_, c) in GROUPS.items()], loc="lower center", ncol=3)
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.show()

# %% [markdown]
# What the nine labels show:
# - **img_0169 slot A**: the large region over the undetected lamella (12.6 um2), boxed first. This is the case that
#   started the "background inside the window" rule.
# - **img_0015**: slot A has a vacuum speck in a hole of the bulk (stray pieces, bottom right) and small regions where
#   its lamella meets the wall; slot B has neither and is clean. The crack through the whole lamella is no longer
#   flagged in either.
# - **img_0071 slot B, img_0012 slot D, img_0006 slot B**: the cases of section 6 now give small regions (0.02 to
#   0.65 um2): the ragged fingers at the wall in img_0071, the pocket and the end of the crack on the left of
#   img_0012, the pits in the GIS of img_0006.
# - **img_0001 slot A** (54 nm, tilted lamella): 10.5 um2 along the tilted top edge, where the label puts a wedge of
#   vacuum between a thin line of lamella and the rest of the lamella. Either the label splits the bright edge off the
#   lamella by mistake, or there is a real gap. Deciding that is what the review list is for.
# - **img_0059 slot A, img_0014 slot A**: small regions only; the grainy 16-bit 54 nm image (img_0014) gives a few
#   more along the right end of the lamella.
#
# Over all 676 labels: how often each value is above zero, its median when it is, and its 90th percentile. The pass
# also keeps the largest suspect region of every label, for the review list below. It takes about 3 minutes.

# %%
rows, top_regions = [], []
for iid in table.image_id:
    f = F.load_fibsem(iid)
    for s, lab in f.labels.items():
        vals, maps = C.run_label_checks(lab, f.image, f.pixel_nm)
        rows.append(vals | dict(image_id=iid, slot=s))
        reg = C.regions(np.maximum.reduce(list(maps.values())), f.pixel_nm).head(1)
        if len(reg):
            top_regions.append(reg.iloc[0].to_dict() | dict(image_id=iid, slot=s))
checks = pd.DataFrame(rows)
top_regions = pd.DataFrame(top_regions)
num = checks.drop(columns=["image_id", "slot", "turned"])
scale = pd.Series({c: 1e-6 if c.endswith("nm2") else 1.0 for c in num.columns})  # areas in um2
unit = pd.Series({c: "um2" if c.endswith("nm2") else ("nm" if c.endswith("nm") else "count") for c in num.columns})
s = num * scale
pd.DataFrame({"unit": unit, "share of labels > 0": (num > 0).mean().round(2),
              "median when > 0": s.where(s > 0).median().round(3), "90th percentile": s.quantile(0.9).round(3),
              "max": s.max().round(2)})

# %% [markdown]
# How to read the table:
# - **Checks 1 and 2 are rare**: a crack touching the bulk in 3% of labels, a crack outside the lamella in 1%. When
#   they fire, they point at one spot.
# - **Stray pieces** occur in about 30% of labels, usually two small pieces (0.02 to 0.03 um2 in total).
# - **The three order breaks** occur in about 40% of labels each, but are short: a median of 80 to 160 nm, a few
#   pixels.
# - **Background inside the window** occurs in 68% of labels and is usually tiny (median 0.025 um2), but its 90th
#   percentile is 0.7 um2 and its maximum 75 um2: a few labels miss a large piece of lamella, as the review list
#   shows.
# - **Background between the windows** (the anchors, not blamed) is in almost every label, as expected.
# - The total misfit is near zero for most labels (median 0.05 um2), so the few large ones stand out.
#
# **The review list.** Every label's suspect pixels, joined into regions and sorted by area, are the order in which a
# person would check them. Below: the largest region of all, then the next largest from other images, each with the
# label around it.

# %%
first = top_regions.sort_values("area_nm2", ascending=False).drop_duplicates("image_id").head(6)
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for a, (_, g) in zip(axes.flat, first.iterrows()):
    f = F.load_fibsem(g.image_id)
    lab = f.labels[g.slot]
    pad = 40
    rs = slice(max(int(g.top) - pad, 0), min(int(g.bottom) + pad, lab.shape[0]))
    cs = slice(max(int(g.left) - pad, 0), min(int(g.right) + pad, lab.shape[1]))
    _, maps = C.run_label_checks(lab, f.image, f.pixel_nm)
    a.imshow(overlay(f.image[rs, cs], lab[rs, cs], alpha=0.35), interpolation="nearest")
    m = np.maximum.reduce(list(maps.values()))[rs, cs]
    a.contour(m, levels=[0.5], colors="#257de0", linewidths=1.5)
    a.set_title(f"{g.image_id} slot {g.slot}: {g.area_nm2 / 1e6:.1f} um2", fontsize=10)
    a.axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# The largest regions over all labels are nearly all the same error: a large bright part of the lamella left as
# background, with lamella labelled around it (img_0145, img_0085, img_0008, img_0136, img_0072: 29 to 69 um2 each).
# In the three largest, the pixels left out are brighter than the lamella that is labelled (median 0.47 to 0.58
# against 0.33 to 0.36). That fits section 5: bright lamella looks like the bulk, so a labeller that goes by
# brightness calls it background. img_0169 comes next. Which source these labels come from is for the key check at
# the end; here they are simply the first things a person should look at.
#
# ## 10. Damage test
#
# A check is only worth keeping if it reacts to the error it is meant for. So we take labels, add a known damage, and
# see which values move, and whether they grow with the damage. No key is needed: the damage is the only thing that
# changes. The damages (`hack.features.fibsem_damage`, sizes in nm):
# - a disk of crack in vacuum, a disk of crack in the bulk, a disk of vacuum in the bulk, a disk of background in the
#   lamella (radius 100 to 800 nm);
# - speckles: 5 to 80 squares of 100 nm, each of a random other class;
# - a boundary moved: lamella eating the GIS, GIS spilling over the lamella, vacuum eating the top of the lamella
#   (1 to 16 px);
# - every crack deleted and called lamella (labels with cracks only).
#
# First, what four of them look like on one label (img_0015 slot A, which has cracks), then the test on 25 labels.

# %%
f = F.load_fibsem("img_0015")
lab = f.labels["A"]
g = np.random.default_rng(1)
examples = {
    "crack in vacuum, r 400 nm": D.blob(lab, F.CRACK, F.VACUUM, 400, f.pixel_nm, g),
    "background in lamella, r 400 nm": D.blob(lab, F.BACKGROUND, F.LAMELLA, 400, f.pixel_nm, g),
    "speckles, 20 x 100 nm": D.speckle(lab, 20, 100, f.pixel_nm, g),
    "cracks deleted": D.remove(lab, F.CRACK, F.LAMELLA),
}
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for col, (name, dl) in enumerate(examples.items()):
    diff = dl != lab
    rs, cs = crop_around(diff, h=240, w=360) if name != "speckles, 20 x 100 nm" else (slice(None), slice(None))
    axes[0, col].imshow(overlay(f.image[rs, cs], dl[rs, cs], alpha=0.45), interpolation="nearest")
    axes[0, col].contour(diff[rs, cs], levels=[0.5], colors="white", linewidths=1)
    axes[0, col].set_title(f"{name}: damaged label (white: changed)", fontsize=10)
    _, maps = C.run_label_checks(dl, f.image, f.pixel_nm)
    axes[1, col].imshow(check_overlay(f.image, maps)[rs, cs], interpolation="nearest")
    axes[1, col].set_title("what checks 1-4 flag", fontsize=10)
for a in axes.flat:
    a.axis("off")
fig.legend(handles=[Patch(color=c, label=n) for n, (_, c) in GROUPS.items()], loc="lower center", ncol=3)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.show()

# %%
# The test: 25 labels (slot A of every 7th image), each damage at several strengths, change of each value.
DAMAGES = {
    "crack in vacuum": ("radius, nm", (100, 200, 400, 800), lambda l, f, g, x: D.blob(l, F.CRACK, F.VACUUM, x, f.pixel_nm, g)),
    "crack in the bulk": ("radius, nm", (100, 200, 400, 800), lambda l, f, g, x: D.blob(l, F.CRACK, F.BACKGROUND, x, f.pixel_nm, g)),
    "vacuum in the bulk": ("radius, nm", (100, 200, 400, 800), lambda l, f, g, x: D.blob(l, F.VACUUM, F.BACKGROUND, x, f.pixel_nm, g)),
    "background in lamella": ("radius, nm", (100, 200, 400, 800), lambda l, f, g, x: D.blob(l, F.BACKGROUND, F.LAMELLA, x, f.pixel_nm, g)),
    "speckles": ("number of 100 nm squares", (5, 20, 80), lambda l, f, g, x: D.speckle(l, x, 100, f.pixel_nm, g)),
    "lamella eats GIS": ("boundary moved, px", (1, 2, 4, 8, 16), lambda l, f, g, x: D.grow(l, F.LAMELLA, F.GIS, x)),
    "GIS spills over lamella": ("boundary moved, px", (1, 2, 4, 8), lambda l, f, g, x: D.grow(l, F.GIS, F.LAMELLA, x)),
    "vacuum eats lamella top": ("boundary moved, px", (2, 4, 8), lambda l, f, g, x: D.grow(l, F.VACUUM, F.LAMELLA, x)),
    "cracks deleted": ("share of cracks deleted", (0.5, 1.0), lambda l, f, g, x: D.remove(l, F.CRACK, F.LAMELLA, x, g)),
}
EXPECTED = {"crack in vacuum": "crack_outside_nm2", "crack in the bulk": "forbid_crack_bg_nm",
            "vacuum in the bulk": "stray_vacuum_nm2", "background in lamella": "bg_in_window_nm2",
            "speckles": "misfit_nm2", "lamella eats GIS": "lam_over_vac_nm", "GIS spills over lamella": "misfit_nm2",
            "vacuum eats lamella top": "misfit_nm2", "cracks deleted": "misfit_nm2"}
rows = []
for k, iid in enumerate(table.image_id[::7]):
    f = F.load_fibsem(iid)
    lab = f.labels["A"]
    base = C.run_label_checks(lab, f.image, f.pixel_nm)[0]
    for dname, (_, levels, fn) in DAMAGES.items():
        for x in levels:
            dl = fn(lab, f, np.random.default_rng(k), x)
            if (dl == lab).all():
                continue  # nothing to damage (e.g. no crack)
            vals = C.run_label_checks(dl, f.image, f.pixel_nm)[0]
            rows.append(dict(image_id=iid, damage=dname, strength=x) | {c: vals[c] - base[c] for c in base})
damage = pd.DataFrame(rows)
print("labels per damage:", damage.groupby("damage").image_id.nunique().to_dict())

# %%
fig, axes = plt.subplots(3, 3, figsize=(16, 11))
for a, (dname, (xlabel, levels, _)) in zip(axes.flat, DAMAGES.items()):
    col = EXPECTED[dname]
    d = damage[damage.damage == dname]
    y = d[col] * (1e-6 if col.endswith("nm2") else 1)
    q = y.groupby(d.strength).quantile([0.25, 0.5, 0.75]).unstack()
    fired = (d[col] > 0).groupby(d.strength).mean()
    a.fill_between(q.index, q[0.25], q[0.75], color="#257de0", alpha=0.2, lw=0)
    a.plot(q.index, q[0.5], "-o", color="#257de0", lw=2, ms=6)
    a.axhline(0, color="#9c9c9c", lw=0.8)
    for x, v in fired.items():
        a.annotate(f"{v:.0%}", (x, q.loc[x, 0.5]), textcoords="offset points", xytext=(0, 8), ha="center",
                   fontsize=8, color="#333333")
    if dname not in ("speckles", "cracks deleted"):
        a.set_xscale("log", base=2)
    a.set_xticks(list(levels))
    a.set_xticklabels([str(v) for v in levels])
    a.set_xlabel(xlabel)
    a.set_ylabel(f"change in {col.replace('_nm2', ', um2').replace('_nm', ', nm')}")
    a.set_title(dname, fontsize=11)
    if col == "misfit_nm2" and dname != "speckles":
        # damages the layout checks should not see: a fixed range, so that noise does not look like a response
        a.set_ylim(min(-0.3, q.values.min()), max(1.2, 1.15 * q.values.max()))
    else:
        a.margins(y=0.15)
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e5e5e5", lw=0.6)
fig.suptitle("Damage test: change of the matching value (median, band: 25th-75th percentile; "
             "labels: share of labels where it went up)", fontsize=12)
plt.tight_layout()
plt.show()
d = damage[damage.damage == "cracks deleted"]
values = [c for c in d.columns if c.endswith(("_nm", "_nm2"))]
down = (d[values] < 0).groupby(d.strength).mean()
print("cracks deleted: share of labels where a value went DOWN (only values that ever did)")
print(down.loc[:, down.any()].round(2).to_string())

# %% [markdown]
# What the damage test shows:
# - **Each placed damage is caught by its check, and the value grows with the damage**: a crack in vacuum (cracks
#   outside, 100%), a crack in the bulk (crack touching background, 100%), vacuum in the bulk (stray vacuum, 96%: one
#   label had no room for the disk), background in the lamella (background inside the window, 100%). For the disks the
#   change equals the disk's area (0.03 um2 at 100 nm, 2.0 um2 at 800 nm), so the values are in real units.
# - **Speckles** raise the misfit in 96-100% of labels, growing with their number.
# - **Moved boundaries are not seen** while the layout stays valid: GIS spilling over the lamella and vacuum eating
#   its top leave the misfit near zero (it can drop slightly when the move swallows a ragged bit). Lamella eating the
#   GIS is only caught once the GIS is gone (28% of labels at 8 px, 44% at 16 px), because the GIS is thicker than
#   that in most labels.
# - **Deleted cracks** are caught only where the crack cut through the GIS (half of the labels with cracks): the
#   deletion then leaves lamella directly over vacuum, as in the example above. A crack inside the lamella can be
#   deleted without trace.
#
# So checks 1-4 catch misplaced classes, fragments and missing lamella, and are blind to boundaries in the wrong place
# and to missing cracks, as expected from checks that read the label only. Those errors are left to checks 5 and 6,
# which compare the label with the image (img_0012 slot D: too much GIS and most of the crack missed).
#
# One caution for T013, from the printout under the figure: deleting cracks makes some crack values go down, because
# checks 1 and 2 can only punish cracks that are there. A label that misses cracks looks cleaner on them, and checks
# 5 and 6 must balance that.

# %% [markdown]
# ## 11. Checks 5-6: does the label follow the image?
#
# Checks 1-4 cannot see a boundary drawn a few pixels off, or a crack left out, as long as the layout stays valid
# (section 10). Checks 5 and 6 compare the label with the image instead (`hack.features.fibsem_checks`):
#
# - **Check 6, boundaries on edges.** Class boundaries show up as edges in SEM images (section 3). At every boundary
#   pixel, we look along the normal of the boundary, up to 160 nm each way, for the strongest grey-level change, and
#   record how far it is. Per class pair: the median signed offset in nm (+ means the edge lies beyond the boundary,
#   so the inside class is drawn too small), the mean absolute offset, the share of boundary pixels off by more than
#   60 nm, and sam's edge ratio (notebook sam/05, section 8). The map is the boundary pixels that are off.
# - **Check 5, class appearance.** Each class's local brightness is learned from the label itself, on a 400 nm scale,
#   because brightness differs between images and drifts across the lamella (section 5). Near a boundary, a pixel
#   whose value is closer to the neighbouring class's local level than to its own is suspect
#   (`looks_<a>_as_<b>_nm2`). Inside the lamella, a pixel as dark as vacuum is a possible missed crack
#   (`dark_lamella_nm2`), since cracks are as dark as vacuum. Pieces under 6 pixels are dropped as noise.
#
# First the case that motivated them: img_0012, where slot D draws too much GIS and misses most of the crack (as
# read by eye in section 6). Below, the same corner of the image in all four slots.

# %%
IMG_GROUPS = {"boundary off the edge (check 6)": "#257de0",
              "looks like the neighbouring class (check 5)": "#f47230",
              "dark lamella, possible crack (check 5)": "#00b894"}


def image_check_overlay(img: np.ndarray, maps: dict[str, np.ndarray], grow: int = 1) -> np.ndarray:
    """Grey image with the suspect pixels of checks 5-6 painted (thickened by `grow` px), one colour per kind."""
    rgb = np.repeat((display(img) * 255).astype(np.uint8)[..., None], 3, axis=2)
    kinds = [maps["edges"] > 0, maps["appearance"] == 1, maps["appearance"] == 2]
    for hit, colour in zip(kinds, IMG_GROUPS.values()):
        if grow and hit.any():
            hit = ndi.binary_dilation(hit, iterations=grow)
        rgb[hit] = hex_rgb(colour)
    return rgb


f = F.load_fibsem("img_0012")
grad = C.gradient(f.image, f.pixel_nm)
rs, cs = crop_around(f.labels["A"] == F.CRACK, h=300, w=420)
fig, axes = plt.subplots(2, 4, figsize=(20, 8.4))
for col, s in enumerate(F.SLOTS):
    lab = f.labels[s]
    vals, maps = C.run_image_checks(lab, f.image, f.pixel_nm, grad)
    axes[0, col].imshow(overlay(f.image[rs, cs], lab[rs, cs], alpha=0.45), interpolation="nearest")
    axes[0, col].set_title(f"slot {s}: label", fontsize=10)
    axes[1, col].imshow(image_check_overlay(f.image, maps)[rs, cs], interpolation="nearest")
    axes[1, col].contour(lab[rs, cs], levels=[0.5, 1.5, 2.5, 3.5], colors="white", linewidths=0.4, alpha=0.7)
    axes[1, col].set_title(f"dark lamella {vals['dark_lamella_nm2'] / 1e6:.2f} um2, GIS looks like lamella "
                           f"{vals['looks_gis_as_lam_nm2'] / 1e6:.2f} um2\nlamella-GIS offset "
                           f"{vals['edge_lam_gis_offset_nm']:+.0f} nm", fontsize=9)
for a in axes.flat:
    a.axis("off")
fig.legend(handles=[Patch(color=c, label=n) for n, c in IMG_GROUPS.items()], loc="lower center", ncol=3)
plt.tight_layout(rect=(0, 0.05, 1, 1))
plt.show()

# %% [markdown]
# **Slot D stands out on the missing crack.** Its dark-lamella area (0.71 um2) is about twice that of slots A, B
# and C (0.31 to 0.39 um2), and it sits exactly on the part of the dark crack that slot D leaves as lamella. In the
# other slots the dark-lamella pixels are a thin rim along the crack, where the crack is drawn a little narrow. Slot D
# also has the most GIS that looks like lamella (0.07 um2, against 0.00 to 0.04), which fits the GIS spilling over
# the bottom of the lamella. The lamella-GIS offset is less telling here (-117, +13, -91, -91 nm): this corner holds
# only a short stretch of that boundary, and the bright patch on the GIS at the right (charging, probably) makes
# "looks like the neighbouring class" fire along it in all four slots.
#
# The same nine labels as in section 9, whole images.

# %%
fig, axes = plt.subplots(3, 3, figsize=(18, 13))
for a, (iid, s) in zip(axes.flat, cases):
    f = F.load_fibsem(iid)
    lab = f.labels[s]
    vals, maps = C.run_image_checks(lab, f.image, f.pixel_nm)
    a.imshow(image_check_overlay(f.image, maps))
    a.contour(lab, levels=[0.5, 1.5, 2.5, 3.5], colors="white", linewidths=0.4, alpha=0.7)
    looks = sum(v for k, v in vals.items() if k.startswith("looks_"))
    a.set_title(f"{iid} slot {s}, {f.pixel_nm:.0f} nm: looks-like {looks / 1e6:.2f} um2, dark lamella "
                f"{vals['dark_lamella_nm2'] / 1e6:.2f} um2", fontsize=9)
    a.axis("off")
fig.legend(handles=[Patch(color=c, label=n) for n, c in IMG_GROUPS.items()], loc="lower center", ncol=3)
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.show()

# %% [markdown]
# What the nine labels show:
# - **Check 6** marks short stretches of boundary only (thin blue lines), mostly where the lamella meets the walls.
#   Its values are per class pair, so they matter as features more than as a review map.
# - **"Looks like the neighbouring class"** fires along the lamella-GIS boundary wherever the lamella glows next to
#   the GIS (img_0012, img_0059), and along the top edge of the lamella.
# - **"Dark lamella"** also fires on things the image does, not the label: a dark band under the top edge of the
#   lamella (img_0071: 4.7 um2, img_0015), and the whole lamella at 54 nm, which is darker and grainy (img_0014:
#   3.2 um2). These are the same in every slot of an image (img_0015: 1.56 um2 in slot A, 1.60 in slot B).
#
# So the check 5 values carry a part that belongs to the image, not to the label. That part cancels out when the
# four labels of one image are compared with each other, which is how T013 picks a slot. For the review list,
# where images are compared with each other, these values should not be used raw. Comparing them across images
# would need a per-image baseline taken from the image alone, which is still to do.
#
# **Damage test for checks 5-6.** The damages checks 1-4 missed: a boundary moved by 1, 2 and 4 px in either
# direction at the two edges of the lamella, and every crack deleted. 13 labels (slot A of every 14th image), about
# 6 minutes. For check 6 the change of the signed offset is shown in pixels, with the dashed line where it would sit
# if it followed the move exactly.

# %%
MOVES = {
    "GIS spills over lamella": (lambda l, x: D.grow(l, F.GIS, F.LAMELLA, x), "edge_lam_gis_offset_nm", +1, "looks_gis_as_lam_nm2"),
    "lamella eats GIS": (lambda l, x: D.grow(l, F.LAMELLA, F.GIS, x), "edge_lam_gis_offset_nm", -1, "looks_lam_as_gis_nm2"),
    "vacuum eats lamella top": (lambda l, x: D.grow(l, F.VACUUM, F.LAMELLA, x), "edge_lam_vac_offset_nm", +1, "looks_vac_as_lam_nm2"),
    "lamella grows into vacuum": (lambda l, x: D.grow(l, F.LAMELLA, F.VACUUM, x), "edge_lam_vac_offset_nm", -1, "looks_lam_as_vac_nm2"),
}
rows = []
for iid in table.image_id[::14]:
    f = F.load_fibsem(iid)
    lab = f.labels["A"]
    grad = C.gradient(f.image, f.pixel_nm)
    base = C.run_image_checks(lab, f.image, f.pixel_nm, grad)[0]
    damaged = [(name, x, fn(lab, x)) for name, (fn, *_) in MOVES.items() for x in (1, 2, 4)]
    damaged.append(("cracks deleted", 1, D.remove(lab, F.CRACK, F.LAMELLA)))
    for name, x, dl in damaged:
        if (dl == lab).all():
            continue
        vals = C.run_image_checks(dl, f.image, f.pixel_nm, grad)[0]
        rows.append(dict(image_id=iid, pixel_nm=f.pixel_nm, damage=name, px=x)
                    | {k: vals[k] - base[k] for k in base})
damage56 = pd.DataFrame(rows)
print("labels per damage:", damage56.groupby("damage").image_id.nunique().to_dict())

# %%
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for col, (name, (_, off_col, sign, looks_col)) in enumerate(MOVES.items()):
    d = damage56[damage56.damage == name]
    off_px = d[off_col] / d.pixel_nm
    q = off_px.groupby(d.px).quantile([0.25, 0.5, 0.75]).unstack()
    a = axes[0, col]
    a.plot([0, 4.3], [0, sign * 4.3], "--", color="#9c9c9c", lw=1)
    a.fill_between(q.index, q[0.25], q[0.75], color="#257de0", alpha=0.2, lw=0)
    a.plot(q.index, q[0.5], "-o", color="#257de0", lw=2, ms=6)
    a.set_title(name, fontsize=11)
    a.set_xlabel("boundary moved, px")
    a.set_ylabel(f"change in {off_col.replace('_nm', '')}, px")
    q5 = (d[looks_col] / 1e6).groupby(d.px).quantile([0.25, 0.5, 0.75]).unstack()
    up = (d[looks_col] > 0).groupby(d.px).mean()
    b = axes[1, col]
    b.fill_between(q5.index, q5[0.25], q5[0.75], color="#257de0", alpha=0.2, lw=0)
    b.plot(q5.index, q5[0.5], "-o", color="#257de0", lw=2, ms=6)
    for x, v in up.items():
        b.annotate(f"{v:.0%}", (x, q5.loc[x, 0.5]), textcoords="offset points", xytext=(0, 8), ha="center",
                   fontsize=8, color="#333333")
    b.axhline(0, color="#9c9c9c", lw=0.8)
    b.set_xlabel("boundary moved, px")
    b.set_ylabel(f"change in {looks_col.replace('_nm2', '')}, um2")
    b.margins(y=0.15)
    for ax in (a, b):
        ax.set_xticks([1, 2, 4])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
fig.suptitle("Checks 5-6 on moved boundaries. Top: check 6 offset (median, band 25th-75th percentile; dashed: "
             "follows the move exactly). Bottom: check 5 area (labels: share where it went up)", fontsize=11)
plt.tight_layout()
plt.show()
d = damage56[damage56.damage == "cracks deleted"]
print(f"cracks deleted ({len(d)} labels with cracks): dark lamella went up in {(d.dark_lamella_nm2 > 0).mean():.0%}, "
      f"median change {d.dark_lamella_nm2.median() / 1e6:.3f} um2")

# %% [markdown]
# What the damage test shows:
# - **Check 6 follows a moved boundary to the pixel.** At 1 and 2 px the median change of the offset sits on the
#   dashed line, in both directions and at both edges of the lamella. At 4 px it falls a little short (3 px), as the
#   search starts to find the next edge. This is the check that sees the 1-2 px boundary differences between the
#   labels (section 7).
# - **Check 5 reacts more weakly.** Its area goes up in 46% to 85% of labels and grows slowly with the move. It is
#   better at large moves (lamella grown 4 px into vacuum: up in 85%) than at small ones.
# - **Deleted cracks** raise the dark-lamella area in 3 of the 5 labels with cracks (median +0.32 um2), which
#   partly balances the bias of checks 1-2 against labels with cracks (section 10).
#
# **Where T011 stands.** All six checks exist as code and pass their damage tests, each on the damage it is meant
# for. Section 12 turns them into the feature table the combiner reads, with error maps and a review list.

# %% [markdown]
# ## 12. The feature table, the error maps and the review list
#
# The checks are now turned into what the rest of the project reads, by two scripts that run on any folder of images
# laid out like ours, so also on the hidden test set:
# - `scripts/fibsem_features.py` writes one row per label (`results/<user>/fibsem/features.parquet`), built by
#   `hack.features.fibsem_features.features(image, label, pixel_nm)`. It has two kinds of columns. **Quality
#   features**: higher is better, NaN where the feature does not apply (the lamella-crack edge of a label without
#   cracks). An amount of error becomes a negative share (an area over the image area, a length over the image width,
#   a count with its sign flipped), so a perfect label sits at 0 on most of them. **Context columns** (`ctx_...`):
#   what the case is like, not how good the label is: the pixel size, the image's noise and contrast, the share of
#   each class. The combiner (T013) is allowed to use them to decide which quality features matter for which image,
#   with no constraint on their direction.
# - `scripts/fibsem_errormaps.py` writes one error map per label (the number of checks that flag each pixel, 0 =
#   confident) and the review list: every suspect region of every check, ranked by area within each label.
#
# Nothing in either script reads the other labels of an image or the key.

# %%
from joblib import Parallel, delayed

from hack.features import fibsem_checks as C
from hack.features import fibsem_damage as D
from hack.features.fibsem_features import features, image_context, quality_columns

feat = pd.read_parquet(paths.results("fibsem", "features.parquet"))
Q = quality_columns(feat.columns)
CTX = [c for c in feat.columns if c.startswith("ctx_")]
FAMILIES = ["layout (checks 1-4)", "appearance (check 5)", "edges (check 6)", "structure (T009)"]


def family(name: str) -> str:
    if name.startswith(("looks_", "dark_lamella", "sep_")):
        return FAMILIES[1]
    if name.startswith("edge_"):
        return FAMILIES[2]
    if re.match(r"c\d_", name):
        return FAMILIES[3]
    return FAMILIES[0]


summary = pd.DataFrame({"family": [family(c) for c in Q],
                        "not applicable (NaN)": feat[Q].isna().mean().values,
                        "not 0": (feat[Q].fillna(0) != 0).mean().values}, index=Q)
print(f"{len(feat)} labels from {feat.volume.nunique()} images: {len(Q)} quality features, {len(CTX)} context columns\n")
print(summary.groupby("family", sort=False).agg(features=("not 0", "size"),
                                                median_share_not_0=("not 0", "median"),
                                                largest_share_NaN=("not applicable (NaN)", "max"))
      .reindex(FAMILIES).round(2).to_string())

# %% [markdown]
# The two families that compare the label with the image (checks 5 and 6) are not 0 on almost any label: they measure
# where the boundaries sit to the pixel, and no label, proofread or not, is perfect at that scale. The layout and
# structure features are 0 on most labels and only move when a label breaks a rule. The features about the
# lamella-crack pair are NaN on about 80% of the labels, those with no crack: the combiner reads that as "does not
# apply", not as a value.

# %% [markdown]
# ### 12.1 What the images are like
#
# The context columns measured on the image alone are the same for the four labels of an image. They are there so
# that the combiner can learn things like "edge offsets mean less on a noisy image". Four of them, one value per
# image:
# - **signal to noise** (`ctx_snr`): bright level minus dark level (on either side of an Otsu threshold), over the
#   pixel-to-pixel noise;
# - **split** (`ctx_split`): how cleanly one threshold splits the image into dark and bright (0 to 1);
# - **drift** (`ctx_drift`): how much the brightness of the bright pixels wanders across the image, on a 2 um scale;
# - **sharpness** (`ctx_sharp`): the strength of the strongest edges, over bright minus dark.

# %%
per_image = feat.drop_duplicates("volume").set_index("volume")
show = {"ctx_snr": "signal to noise", "ctx_split": "split", "ctx_drift": "drift", "ctx_sharp": "sharpness"}
fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
for ax, (col, name) in zip(axes, show.items()):
    v = per_image[col]
    ax.scatter(v, per_image.ctx_pixel_nm + RNG.uniform(-1.5, 1.5, len(v)), s=14, color="#257de0", alpha=0.6, lw=0)
    ax.set_xlabel(name)
    ax.set_ylabel("pixel size, nm")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
fig.suptitle("Image context, one dot per image (169), by pixel size", fontsize=11)
plt.tight_layout()
plt.show()
by_px = per_image.groupby(per_image.ctx_pixel_nm.round())
print(by_px[list(show)].median().round(2).rename(columns=show).assign(images=by_px.size()).to_string())

# %% [markdown]
# The images fall into two kinds. The 54 nm images (11 of 169) are the noisiest (signal to noise about 2, against 3-6 at the
# finer pixel sizes) and have the sharpest edges for their contrast (0.42 against 0.10-0.15), since an edge spans
# fewer pixels when the pixels are larger. On those images a one-pixel offset of a boundary is 54 nm, twice what it is
# on a 26 nm image, and the noise can move an edge by a pixel. This is the case the context columns are for: the same
# edge offset should count for less there, and the combiner can learn that from pixel size and signal to noise
# without being told.

# %% [markdown]
# ### 12.2 Direction test of the whole table
#
# Every quality feature should be at its best on a correct label, so damaging a label should lower it or leave it
# alone, never raise it. This is what the combiner relies on: it is told that higher is better on every quality
# feature (a monotone constraint). The test takes one label from every sixth image (29 labels, no key: any slot will
# do, since the damage is what is measured), applies seven damages, and records for each feature whether it went
# down, stayed, or went up.

# %%
GIS_, LAM_, CRACK_, VAC_ = 1, 2, 3, 4


def direction_damages(lab: np.ndarray, px: float, rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "speckles": D.speckle(lab, 20, 200, px, rng),
        "crack blob in vacuum": D.blob(lab, CRACK_, VAC_, 300, px, rng),
        "lamella blob in vacuum": D.blob(lab, LAM_, VAC_, 300, px, rng),
        "lamella grown 3 px": D.grow(lab, LAM_, VAC_, 3),
        "vacuum grown 3 px": D.grow(lab, VAC_, LAM_, 3),
        "GIS grown 3 px": D.grow(lab, GIS_, LAM_, 3),
        "cracks deleted": D.remove(lab, CRACK_, LAM_),
    }


def direction_run(image_id: str, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    f = F.load_fibsem(image_id)
    grad = C.gradient(f.image, f.pixel_nm)
    ctx = image_context(f.image, f.pixel_nm, grad)
    lab = f.labels[F.SLOTS[seed % 4]]
    base = features(f.image, lab, f.pixel_nm, grad, ctx)
    rows = []
    for kind, dmg in direction_damages(lab, f.pixel_nm, rng).items():
        if np.array_equal(dmg, lab):
            continue  # no room for this damage in this label
        new = features(f.image, dmg, f.pixel_nm, grad, ctx)
        rows.append({"image_id": image_id, "damage": kind} | {c: new[c] - base[c] for c in Q})
    return rows


direction = pd.DataFrame([r for rs in Parallel(n_jobs=8)(delayed(direction_run)(i, s)
                                                         for s, i in enumerate(F.image_ids()[::6])) for r in rs])
DAMAGE_ORDER = ["speckles", "crack blob in vacuum", "lamella blob in vacuum", "lamella grown 3 px", "vacuum grown 3 px",
                "GIS grown 3 px", "cracks deleted"]
went_down = direction.groupby("damage")[Q].agg(lambda s: (s < -1e-12).mean()).reindex(DAMAGE_ORDER)
went_up = direction.groupby("damage")[Q].agg(lambda s: (s > 1e-12).mean()).reindex(DAMAGE_ORDER)
caught = direction.groupby("damage")[Q].apply(lambda x: (x < -1e-12).any(axis=1).mean()).reindex(DAMAGE_ORDER)
print("labels damaged:", direction.damage.value_counts().reindex(DAMAGE_ORDER).to_dict())
print("share of damaged labels where at least one quality feature went down:", caught.round(2).to_dict())

# %%
from matplotlib.colors import LinearSegmentedColormap

DIVERGING = LinearSegmentedColormap.from_list("down_up", ["#1b64be", "#efefef", "#ec4647"])
order = sorted(Q, key=lambda c: (FAMILIES.index(family(c)), c))
net = (went_up - went_down)[order].T  # -1: always went down (as it should), +1: always went up
fig, ax = plt.subplots(figsize=(8, 15))
im = ax.imshow(net.values, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
ax.set_yticks(range(len(order)), order, fontsize=7)
ax.set_xticks(range(len(DAMAGE_ORDER)), DAMAGE_ORDER, rotation=40, ha="right", fontsize=9)
starts = [order.index(next(c for c in order if family(c) == fam)) for fam in FAMILIES]
for fam, y in zip(FAMILIES, starts):
    if y:
        ax.axhline(y - 0.5, color="#191919", lw=0.8)
    ax.text(len(DAMAGE_ORDER) - 0.4, y - 0.2, fam, fontsize=8, va="top", color="#191919")
cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.5, pad=0.08, aspect=30)
cb.set_label("share went up minus share went down")
ax.set_title("Direction test: blue = went down under damage (as it should), red = went up", fontsize=10)
plt.tight_layout()
plt.show()
wrong = went_up.stack()
print("features that went up in more than 25% of damaged labels:")
print(wrong[wrong > 0.25].round(2).rename("share went up").to_string())

# %% [markdown]
# What the direction test shows:
# - **Every damaged label is caught by at least one feature**, for all seven damages (100%).
# - **No feature runs backwards across the board.** The red cells have two causes, neither a wrong sign:
#   - *pairs that trade against each other*: when the lamella grows into vacuum, the area of "vacuum that looks like
#     lamella" goes down (some of it is now labelled lamella) while "lamella that looks like vacuum" goes up. Each
#     feature measures one direction of a boundary error, and the combiner sees both;
#   - *the pixels measured change*: growing one class changes which boundary pixels the edge features (`edge_bg_vac`
#     under "lamella grown") and the separation features (`sep_...`) are computed on. The separation features are the
#     least reliable family here: they rise under four of the seven damages.
# - Lamella holes were the one real exception (deleting a crack removes a hole in the lamella, which looked like an
#   improvement), so they are context columns now and are not in this figure.

# %% [markdown]
# ### 12.3 Error maps and the review list
#
# Each label's error map counts the checks that flag each pixel. Below, three labels from sections 9-11, with the
# flagged pixels in three blues (1, 2, 3 or more checks; thickened by 2 px so that small ones show), the label as thin
# white outlines, and the three largest regions of the review list boxed.

# %%
import tifffile

review = pd.read_parquet(paths.results("fibsem", "review.parquet"))
ERR_BLUES = [hex_rgb(h) for h in ("#84b9f3", "#338ced", "#1757ac")]  # 1, 2, 3+ checks


def errormap_overlay(img: np.ndarray, err: np.ndarray, grow: int = 2) -> np.ndarray:
    rgb = np.repeat((display(img) * 255).astype(np.uint8)[..., None], 3, axis=2)
    for k, colour in enumerate(ERR_BLUES, start=1):
        hit = err >= k
        if grow and hit.any():
            hit = ndi.binary_dilation(hit, iterations=grow)
        rgb[hit] = colour
    return rgb


cases12 = [("img_0169", "A"), ("img_0012", "D"), ("img_0015", "B")]
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
for ax, (image_id, slot) in zip(axes, cases12):
    f = F.load_fibsem(image_id)
    err = tifffile.imread(paths.results("errormaps", f"{image_id}_pred_{slot}.tif"))
    ax.imshow(errormap_overlay(f.image, err))
    ax.contour(f.labels[slot], levels=[0.5, 1.5, 2.5, 3.5], colors="white", linewidths=0.4, alpha=0.7)
    top = review[(review.image_id == image_id) & (review.slot == slot)].head(3)
    for _, g in top.iterrows():
        ax.add_patch(plt.Rectangle((g.left - 6, g.top - 6), g.right - g.left + 12, g.bottom - g.top + 12, fill=False,
                                   ec="white", lw=1))
        ax.annotate(str(g["rank"]), (g.left - 6, g.top - 10), color="white", fontsize=9, weight="bold")
    ax.set_title(f"{image_id} slot {slot}: {(err > 0).mean():.1%} of pixels flagged, "
                 f"{len(review[(review.image_id == image_id) & (review.slot == slot)])} regions", fontsize=10)
    ax.axis("off")
fig.legend(handles=[Patch(color=c / 255, label=f"{k} check{'s' if k > 1 else ''}{' or more' if k == 3 else ''}")
                    for k, c in enumerate(ERR_BLUES, start=1)], loc="lower center", ncol=3, frameon=False)
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.show()
top3 = review[review.set_index(["image_id", "slot"]).index.isin(cases12) & (review["rank"] <= 3)].copy()
top3["area_um2"] = top3.area_nm2 / 1e6
print(top3[["image_id", "slot", "rank", "check", "area_um2", "row", "col"]].round(3).to_string(index=False))

# %%
by_check = review.groupby("check").agg(regions=("area_nm2", "size"), median_um2=("area_nm2", "median"),
                                       total_um2=("area_nm2", "sum"))
by_check[["median_um2", "total_um2"]] /= 1e6
by_check = by_check.sort_values("regions")
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.barh(by_check.index, by_check.regions, color="#257de0", height=0.6)
for y, v in enumerate(by_check.regions):
    ax.text(v, y, f" {v}", va="center", fontsize=9, color="#191919")
ax.set_xlabel("regions in the review list (676 labels)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e5e5e5", lw=0.6)
plt.tight_layout()
plt.show()
print(by_check.round(3).to_string())

# %% [markdown]
# What the error maps and the review list show:
# - **img_0169 slot A**: the largest regions are sequence misfits, the background drawn over lamella that the label
#   missed (section 9). This is the kind of error the review list should bring to the top, and does.
# - **img_0012 slot D**: its layout is valid (section 8: a thicker GIS, a missing crack), so checks 1-4 are almost
#   silent, and the largest region (1.06 um2) comes from check 5, along the GIS at the bottom right of the lamella.
# - **Check 5 (appearance) gives most of the regions** (about 72%), and they are small (median 0.04 um2). Part of what
#   it flags comes from the image rather than the label: texture and uneven brightness inside a class. **Check 4
#   (sequence)** and **check 3 (stray pieces)** give far fewer regions, but larger ones (median about 0.06 um2), and
#   they are more often real errors. So the review list is best read one check at a time, or with check 5 last.
# - The error map counts checks, it does not weigh them: a pixel flagged by two checks is not twice as wrong. The
#   weights come from the combiner (T013), which works on the feature table, not on the maps.
#
# **Where T011 stands.** The feature table, the error maps and the review list exist and run on unseen images. The
# key check (how often each check fires on the proofread label and on each model) is left for the end, run once in
# T013, so that no feature is chosen or turned around after seeing the key.
