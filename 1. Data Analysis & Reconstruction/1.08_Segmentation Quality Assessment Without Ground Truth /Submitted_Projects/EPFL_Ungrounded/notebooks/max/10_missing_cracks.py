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
# # Missing cracks in FIB-SEM labels (T029)
#
# **The blind spot.** T013 found that a label whose cracks were deleted (called lamella) scores about the same as the
# right one: 0.51 on held-out copies, even when the combiner had seen that damage in training. The T015 reaction table
# says why. `dark_lamella_share` (check 5: lamella pixels closer to the vacuum level than to the lamella) does drop in
# about 80% of the copies with deleted cracks, but by only 0.05-0.14 of its spread across labels. The signal is there
# but lost among broad dark regions that have nothing to do with cracks.
#
# **What this notebook does.**
# 1. Measures the cracks the labels draw: size, width, darkness and direction (labels only).
# 2. Builds an image-only crack detector and tunes it on two things only: how many labelled cracks it finds, and how
#    much lamella it flags in images that no label gives a crack. Not on damaged copies, not on the key.
# 3. Shows the detections over images of every pixel size and bit depth.
# 4. Reads the damage test (`scripts/fibsem_crack_test.py`), whose pass rule was written in the task file first.
#
# The check is `fibsem_checks.unlabelled_cracks` (check 7), and its feature is `unlabelled_crack_share`. The review
# list and the error maps pick it up as the `cracks` map.

# %%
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
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from hack.common import paths
from hack.features import fibsem as F
from hack.features import fibsem_checks as C

pd.set_option("display.width", 200)

# %% [markdown]
# ## 1. The cracks the labels draw
#
# For every crack piece in every label (all four slots, so the three model labels too): its area, its width (twice the
# largest distance from its edge to its inside), its height and width in the label's own view (turned so that the GIS
# lies below the lamella), the direction of its long axis (90 degrees: running away from the GIS), and how much darker
# it is than the lamella around it, in units of the image's bright-dark gap (the Otsu split of `image_context`).


# %%
def gap(img):
    sub = img[::4, ::4]
    t = threshold_otsu(sub)
    return float(sub[sub > t].mean() - sub[sub <= t].mean())


def crack_pieces(image_id):
    im = F.load_fibsem(image_id)
    px = im.pixel_nm
    smooth = ndi.gaussian_filter(im.image, 1.0)
    g = gap(im.image)
    rows = []
    for slot, lab in im.labels.items():
        if not (lab == F.CRACK).any():
            continue
        fwd, _ = C._VIEWS[C.orientation(lab)]
        v = np.ascontiguousarray(fwd(lab))
        sm = np.ascontiguousarray(fwd(smooth))
        pl, sizes = C._pieces(v == F.CRACK)
        dt = ndi.distance_transform_edt(v == F.CRACK)
        for k, sl in enumerate(ndi.find_objects(pl), 1):
            p = pl == k
            ring = ndi.binary_dilation(p, iterations=max(int(round(150 / px)), 2)) & (v == F.LAMELLA)
            ys, xs = np.nonzero(p)
            angle = 90.0
            if ys.size >= 3:
                _, vec = np.linalg.eigh(np.cov(np.vstack([ys, xs])))
                angle = float(np.degrees(np.arctan2(abs(vec[0, 1]), abs(vec[1, 1]))))
            rows.append(dict(image_id=image_id, slot=slot, pixel_nm=px, area_nm2=sizes[k - 1] * px**2,
                             width_nm=2 * dt[p].max() * px, height_nm=(np.ptp(ys) + 1) * px, angle=angle,
                             contrast=(np.median(sm[ring]) - np.median(sm[p])) / g if ring.any() else np.nan))
    return rows


pieces = pd.DataFrame([r for rs in Parallel(n_jobs=8)(delayed(crack_pieces)(i) for i in F.image_ids()) for r in rs])
n_labels = pieces.groupby(["image_id", "slot"]).ngroups
print(f"{len(pieces)} crack pieces in {n_labels} of 676 labels, {pieces.image_id.nunique()} of 169 images")
print(pieces[["area_nm2", "width_nm", "height_nm", "contrast"]].describe(percentiles=[.1, .5, .9]).round(2).to_string())
big = pieces[pieces.area_nm2 >= 2e4]
print(f"\npieces >= 0.02 um2: {len(big)}; area share by direction (90 = away from the GIS):")
print((big.groupby(pd.cut(big.angle, [-1, 30, 60, 75, 91])).area_nm2.sum() / big.area_nm2.sum()).round(2).to_string())

# %% [markdown]
# What this shows:
# - Cracks are rare: about a fifth of the labels have any, and the slots often disagree (in some images only one or two
#   labels draw a crack).
# - They are slits rather than lines: median width about 260 nm, median height about 1 um, up to 1.4 um wide.
# - About 80% of the crack area runs away from the GIS edge (75-90 degrees in the label's view). Cracks start at the
#   GIS edge and run into the lamella along the milling direction.
# - They are dark (median 0.4 of the image gap below the surrounding lamella), but a tenth are barely darker at all:
#   1-30 px specks that nobody could see in the image (img_0049). No image-based check can find those.

# %% [markdown]
# ## 2. The detector, and why it has this shape
#
# The first try was the task's suggestion: a black top-hat (a grey closing with a disk, minus the image) at the crack
# width. It finds cracks, but in images with no labelled crack it flags a median 5-15% of the lamella. The lamella has
# many dark features that the labels do not call cracks: broad brightness changes (charging), shallow curtaining
# stripes, dark bands along the lamella's edges, and horizontal steps across it (milling steps, see img_0022 and
# img_0135 below). Three changes, each checked on the same two numbers:
#
# | detector (pieces >= 0.02 um2) | labelled cracks found | lamella flagged, crack-free images (median / 90th pct) |
# |---|---|---|
# | disk top-hat, r 600 nm, contrast > 0.5 gap | 0.83 | 0.15 / 0.36 |
# | + depth: dip > 0.5 of the way to the vacuum level | 0.89 | 0.056 / 0.13 |
# | + dip > 8 x noise of the smoothed image | 0.86 | 0.010 / 0.06 |
# | line closing across the crack direction, 400 nm; depth 0.4; 5 x noise | 0.89 | 0.0014 / 0.016 |
# | **same, noise measured on the smoothed image itself; 3.5 x noise** | **0.88** | **0.0027 / 0.016** |
#
# The first three noise rows estimated the noise from the raw pixel-to-pixel differences, scaled down by the smoothing.
# The first full damage test (section 4) showed that this fails on an image that is already slightly blurred: the
# pixel-to-pixel noise vanishes, so the threshold collapses and candidates multiply 10-25 times. The noise is now
# measured on the smoothed image, from pixels further apart than its correlation length, and k was set again on the
# same two numbers (k = 3.5 matches the previous operating point).
#
# - **Depth** compares the dip with the distance from the local bright level (the closing) to the vacuum level (5th
#   percentile of the image): a crack is a hole, nearly as dark as the vacuum, while a charging shadow is not.
# - **Noise** removes the speckle of the noisy 16-bit and 54 nm images, where the depth alone flagged almost everything.
# - **A line instead of a disk.** A grey closing with a horizontal line (in the label's own view) fills a dark slit
#   narrower than the line from both sides. It does not fill a band that runs along the line, or a region wider than
#   it. Cutting horizontal pieces after detection did not work, because a crack usually joins the dark band at the GIS
#   edge, and the merged piece reads as horizontal. The direction has to be in the filter itself.
#
# A rim of 60 nm along the edge of the lamella object is left out (pixels blurred with the vacuum). Line lengths of
# 300-1000 nm, depths of 0.3-0.6 and noise factors of 4-8 were scanned; the values in `fibsem_checks` (CRACK_*) sit at
# the knee. Below, the same two numbers recomputed with the code of the check.


# %%
def detector_numbers(image_id):
    im = F.load_fibsem(image_id)
    cand = C.crack_candidates(im.image, im.pixel_nm)
    labs = im.labels
    any_crack = any((lab == F.CRACK).any() for lab in labs.values())
    rows = []
    for slot, lab in (labs.items() if any_crack else [("A", labs["A"])]):
        det, full = C.detected_cracks(lab, cand, im.pixel_nm)
        if any_crack:
            pl, sizes = C._pieces(lab == F.CRACK)
            hit = ndi.maximum(det, pl, np.arange(1, sizes.size + 1)) if sizes.size else []
            rows += [dict(image_id=image_id, slot=slot, kind="piece", area_nm2=s * im.pixel_nm**2, value=float(h))
                     for s, h in zip(sizes, np.atleast_1d(hit))]
        else:
            lam = full & (lab == F.LAMELLA)
            rows.append(dict(image_id=image_id, slot=slot, kind="crack-free", pixel_nm=im.pixel_nm,
                             value=float((det & lam).sum() / max(lam.sum(), 1))))
    return rows


det = pd.DataFrame([r for rs in Parallel(n_jobs=8)(delayed(detector_numbers)(i) for i in F.image_ids()) for r in rs])
pc = det[det.kind == "piece"]
fa = det[det.kind == "crack-free"]
print(f"labelled crack pieces found: {pc.value.mean():.2f} of all {len(pc)}, "
      f"{pc[pc.area_nm2 >= 2e4].value.mean():.2f} of those >= 0.02 um2")
print(f"lamella flagged in the {len(fa)} crack-free images: median {fa.value.median():.4f}, "
      f"90th pct {fa.value.quantile(.9):.4f}, max {fa.value.max():.4f}")
print(fa.groupby("pixel_nm").value.median().round(4).rename("median flagged share by pixel size").to_string())

# %% [markdown]
# ## 3. Detections on the images
#
# Each panel shows the image with the label's cracks outlined in red. Detected pixels are green where the label calls
# them crack and magenta where the label misses them: those make the check's map and `unlabelled_crack_share`. Missed
# means either a detected piece no labelled crack touches, or the part of a touched piece further than 60 nm from the
# labelled crack. So a crack drawn a little thinner than its slit is not an error here (the edge checks judge
# outlines), but a crack drawn only in part is.
#
# A first version counted only untouched pieces. It made the move under the damage test larger, but it hid exactly this
# case: in img_0012 slot D the slit touches the part D draws, so D scored like the other three.
#
# First, img_0012, where T011 noticed that slot D misses a crack the other three draw.


# %%
def show(image_id, slots=None, ax_row=None, title_extra=""):
    im = F.load_fibsem(image_id)
    cand = C.crack_candidates(im.image, im.pixel_nm)
    slots = slots or list(F.SLOTS)
    for ax, slot in zip(ax_row, slots):
        lab = im.labels[slot]
        r = C.unlabelled_cracks(lab, im.image, im.pixel_nm, cand)
        d, full = C.detected_cracks(lab, cand, im.pixel_nm)
        rgb = np.dstack([np.clip(im.image, 0, 1)] * 3)
        rgb[d & (lab == F.CRACK)] = [0.1, 0.9, 0.1]
        rgb[r.map > 0] = [1, 0, 1]
        ys, xs = np.nonzero(ndi.binary_dilation(full, iterations=15))
        ax.imshow(rgb[ys.min():ys.max(), xs.min():xs.max()])
        ax.contour((lab == F.CRACK)[ys.min():ys.max(), xs.min():xs.max()], [0.5], colors="r", linewidths=0.7)
        ax.set_title(f"{image_id} {slot}: {im.pixel_nm:.1f} nm, {im.bit_depth} bit{title_extra}\n"
                     f"unlabelled {r.values['unlabelled_crack_share']:.4f}, "
                     f"support {r.values['labelled_crack_support']:.2f}", fontsize=8)
        ax.set_axis_off()


fig, axes = plt.subplots(1, 4, figsize=(16, 4))
show("img_0012", ax_row=axes)
fig.tight_layout()

# %% [markdown]
# Slot D draws the slit in two short pieces with a gap. The gap is magenta, and D's `unlabelled_crack_share` is 10
# times that of the others. The small magenta speck in the top right corner is shared by all four labels: a dark
# bit the detector takes for a crack and no label draws, so all four pay for it alike.
#
# Next, one image of each pixel size and bit depth (slot A), from images with and without labelled cracks.

# %%
table = F._table()
info = pd.DataFrame({i: {"px": round(F.read_image(i)[1], 1)} for i in F.image_ids()}).T
has_crack = set(pieces.image_id)
examples = []
for px_, grp in info.groupby("px"):
    ids = list(grp.index)
    examples += [next((i for i in ids if i in has_crack), ids[0]), next((i for i in ids if i not in has_crack), ids[-1])]
examples = list(dict.fromkeys(examples))
fig, axes = plt.subplots(int(np.ceil(len(examples) / 4)), 4, figsize=(16, 3.6 * np.ceil(len(examples) / 4)))
for ax, i in zip(axes.ravel(), examples):
    show(i, ["A"], [ax])
for ax in axes.ravel()[len(examples):]:
    ax.set_axis_off()
fig.tight_layout()

# %% [markdown]
# Two weak spots show here.
# - **Vertical dark bands along the side walls** of the lamella (img_0028, img_0059, and img_0002 and img_0003 to a
#   lesser degree) run in the crack direction and are flagged. They cannot simply be cut: real cracks also sit next to
#   the walls (img_0012, img_0015, img_0067). They are image-level false alarms that all four labels pay alike.
# - **Wide or faint cracks** are hardly found: img_0015 (a slit wider than the 400 nm line) and img_0067 (54 nm, noisy,
#   the crack no darker than the lamella) have `labelled_crack_support` near 0.
#
# Last, images with dark features that no label calls crack, so any detection there is a false alarm or an unlabelled
# crack: img_0013 (two dark slits in the lamella), img_0022 and img_0135 (long horizontal steps), img_0128 (dark bands
# along the edges), img_0104 and img_0081 (noisy, 27 and 54 nm, 16 bit).

# %%
odd = ["img_0013", "img_0022", "img_0135", "img_0128", "img_0104", "img_0081"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, i in zip(axes.ravel(), odd):
    show(i, ["A"], [ax])
fig.tight_layout()

# %% [markdown]
# The horizontal steps (img_0022, img_0135) and the two slits of img_0013 are mostly left alone. They run across the
# crack direction, and only their ends and a few dark specks next to them are flagged. If the img_0013 slits are in
# fact cracks that everyone missed, the check would not see them. They are worth a look by eye, but they do not matter
# for picking: the four labels agree there. The noisy images (img_0104, img_0081) stay almost clean. img_0128 is the
# side-wall case again: 1.4% of its lamella is flagged, all in vertical bands against the walls.

# %% [markdown]
# ## 4. Damage test
#
# The pass rule was written in `tasks/T029-fibsem-missing-cracks.md` before the first run:
# `unlabelled_crack_share` must drop in at least 80% of the copies with `cracks_deleted` and of those with
# `crack_as_vacuum`. Under each image nuisance (noise, blur, gamma, drift, each mild and strong), its median move must
# stay under 0.25 times its spread (IQR) across the original labels. These are the same damages and levels as the
# training copies (`hack.common.damage`), made by `scripts/fibsem_crack_test.py` with 2 draws per label, damage and
# strength.
#
# There were three runs, all under the same rule:
# 1. `crack_test_run1.csv` passed both damage rules but failed the nuisance rule on blur (median move -0.94 IQR under
#    mild blur), because of the noise estimate described in section 2;
# 2. `crack_test_run2.csv`, with the noise fixed and only untouched pieces counted, passed all three;
# 3. `crack_test.csv` (final), which also counts the parts of a crack drawn only in part (section 3).


# %%
def moves(ct, feats):
    orig = ct[ct.copy_kind == "original"].set_index(["image_id", "slot"])[feats]
    q = orig.quantile([0.25, 0.75])
    iqr = (q.loc[0.75] - q.loc[0.25]).where(lambda s: s > 0, orig.std())
    rest = ct[ct.copy_kind != "original"].copy()
    base = orig.loc[pd.MultiIndex.from_frame(rest[["image_id", "slot"]])].to_numpy()
    return rest, pd.DataFrame(rest[feats].to_numpy() - base, index=rest.index, columns=feats), iqr


run1 = paths.results("fibsem", "crack_test_run1.csv")
if run1.exists():
    r1, m1, s1 = moves(pd.read_csv(run1), ["unlabelled_crack_share"])
    n1 = r1.copy_kind == "image_nuisance"
    print("run 1, image nuisances: median move of unlabelled_crack_share in IQR units")
    print((m1[n1].unlabelled_crack_share / s1["unlabelled_crack_share"])
          .groupby([r1.damage[n1], r1.strength[n1]]).median().round(3).unstack().to_string(), "\n")

ct = pd.read_csv(paths.results("fibsem", "crack_test.csv"))
feats = [f for f in ["unlabelled_crack_share", "labelled_crack_support", "dark_lamella_share"] if f in ct]
rest, move, iqr = moves(ct, feats)
dam = rest.copy_kind == "label_damage"
g = [rest.damage[dam], rest.strength[dam]]
print("crack damages: share of copies where each feature drops, and median move in IQR units")
print(pd.concat({"n": move[dam].groupby(g).size(),
                 **{f"drops: {f}": (move[dam][f] < 0).where(move[dam][f].notna()).groupby(g).mean() for f in feats},
                 **{f"median: {f}": (move[dam][f] / iqr[f]).groupby(g).median() for f in feats}},
                axis=1).round(2).to_string())
nui = rest.copy_kind == "image_nuisance"
print("\nimage nuisances: median move of unlabelled_crack_share in IQR units")
print((move[nui].unlabelled_crack_share / iqr["unlabelled_crack_share"])
      .groupby([rest.damage[nui], rest.strength[nui]]).median().round(3).unstack().to_string())

# %%
area = pd.cut(rest.changed_nm2[dam], [0, 2e4, 2e5, np.inf], labels=["< 0.02", "0.02-0.2", "> 0.2"])
by_area = (move[dam].unlabelled_crack_share < 0).groupby([rest.damage[dam], area], observed=False).mean().unstack(0)
fig, ax = plt.subplots(figsize=(7.5, 3.2))
by_area.plot.bar(ax=ax, color=["#257de0", "#ec4647"], rot=0)
ax.legend(title=None, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
ax.axhline(0.8, color="#333333", lw=1, ls="--")
ax.set_xlabel("crack area changed by the damage (um2)")
ax.set_ylabel("share of copies where it drops")
ax.set_ylim(0, 1.05)
ax.set_title("unlabelled_crack_share under crack damages (dashed: pass line)", fontsize=9, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()

# %% [markdown]
# Results and the pass/fail verdict are written in `tasks/T029-fibsem-missing-cracks.md`. Two limits remain. A crack
# wider than the 400 nm line is not filled by the closing, so the widest cracks are found only in part. A crack the
# image does not show (the specks of section 1) cannot be found by any image check. The feature reaches the combiner
# only once the training copies are made again with it (T031).
