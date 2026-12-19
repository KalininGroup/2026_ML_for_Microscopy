# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Placenta: two-sided texture contrast (subject 1.8)
#
# **Idea.** Villous tissue is textured and the intervillous space is smooth. A good prediction should
# therefore have high texture inside its tissue and low texture inside its background:
#
# `contrast = mean texture in predicted tissue - mean texture in predicted background`
#
# Max's `bg texture` (`notebooks/max/03_first_look_placenta`) uses only the background side, so it sees missed
# tissue but not added tissue. The tissue side is meant to catch the second kind of error.
#
# **Boundary band.** Texture is measured in a small window, so next to a boundary it mixes both sides. We leave
# out the voxels close to the predicted boundary, and compare with keeping them.
#
# **How we judge.** The score uses the image and one prediction only. Ground truth (GT) is used only to check
# it, on the two volumes that have one. The score has to beat tissue fraction, which ranks well here only
# because most errors are missing tissue.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage as ndi

from hack.common import io, paths

ROOT = paths.placenta_root()
VOLUMES = ["WL011", "WL019"]   # the two volumes with GT
WINDOW = 7                     # side of the texture window, in voxels (same as max)
BAND = 4                       # voxels left out on each side of the boundary (just over half a window)
STEP = 8                       # use every 8th z slice


# %% [markdown]
# ## 1. Functions

# %%
def texture(image):
    """Local standard deviation of the grey values, in a WINDOW x WINDOW square of each z slice."""
    size = (0, WINDOW, WINDOW)
    mean = ndi.uniform_filter(image, size)
    mean_sq = ndi.uniform_filter(image ** 2, size)
    return np.sqrt(np.clip(mean_sq - mean ** 2, 0, None))


def far_from_boundary(mask, band):
    """True for voxels whose in-plane square of half-width `band` holds a single label."""
    size = (1, 2 * band + 1, 2 * band + 1)
    return ndi.maximum_filter(mask, size) == ndi.minimum_filter(mask, size)


def texture_contrast(tex, mask, band):
    """Mean texture in the predicted tissue and background, and their difference (higher = better).

    Also returns the share of voxels used, because a mask made of small pieces has little left after the band
    is removed. The result is NaN if one side is empty.
    """
    used = far_from_boundary(mask, band)
    tissue, background = tex[mask & used], tex[~mask & used]
    inside = tissue.mean() if tissue.size else np.nan
    outside = background.mean() if background.size else np.nan
    return {"tissue texture": inside, "bg texture": outside, "contrast": inside - outside, "used": used.mean()}


def read_slices(path, dtype=None):
    """Every STEP-th z slice of a volume, as an array in memory."""
    return np.array(io.read_tiff(path)[::STEP], dtype=dtype)


def unique_predictions(vol):
    """Prediction files of a volume, keeping one copy of identical files."""
    files = io.group_predictions(ROOT / "segmentations")[vol]
    copies = {p for group in io.find_duplicates(files) for p in group[1:]}
    return [p for p in files if p not in copies]


def load_volume(vol):
    """Texture of the image, and the masks by name: the GT and each unique prediction."""
    tex = texture(read_slices(ROOT / "image" / f"{vol}.tif", np.float32))
    gt = read_slices(next((ROOT / "sample_groundtruth").glob(f"{vol}_gt.tif*")), bool)
    return tex, {"GT": gt} | {f"{io.pred_id(p):03d}": read_slices(p, bool) for p in unique_predictions(vol)}


def score_volume(vol):
    """One row per prediction (and one for the GT): texture scores with and without the band, and true Dice."""
    tex, masks = load_volume(vol)
    gt = masks["GT"]
    rows = []
    for name, mask in masks.items():
        no_band = texture_contrast(tex, mask, 0)
        rows.append({"volume": vol, "pred": name, **texture_contrast(tex, mask, BAND),
                     "contrast, no band": no_band["contrast"], "bg texture, no band": no_band["bg texture"],
                     "tissue fraction": mask.mean(),
                     "extra": (mask & ~gt).mean(), "missed": (~mask & gt).mean(),
                     "Dice bg": io.dice(~mask, ~gt), "Dice mean": (io.dice(mask, gt) + io.dice(~mask, ~gt)) / 2})
    return pd.DataFrame(rows)


# %% [markdown]
# ## 2. Scores per prediction
#
# Sorted by the true background Dice, best first. `extra` and `missed` are shares of the whole volume. Background
# Dice is the main target because tissue fills about 85% of the volume, so tissue Dice is high for almost any mask.

# %%
scores = pd.concat([score_volume(v) for v in VOLUMES], ignore_index=True)
for vol, t in scores.groupby("volume"):
    print(vol)
    display(t.drop(columns="volume").set_index("pred").sort_values("Dice bg", ascending=False).round(4))

# %% [markdown]
# ## 3. Does the contrast rank the predictions?
#
# Spearman correlation with the true background Dice, GT row left out. 1 = same order as the truth. Background
# texture is multiplied by -1 so that higher is better for every row.

# %%
def rank_check(t):
    """Spearman correlation of each score with the true background Dice, for one volume."""
    t = t[t.pred != "GT"]
    candidates = {"contrast": t["contrast"], "contrast, no band": t["contrast, no band"],
                  "tissue texture": t["tissue texture"], "- bg texture": -t["bg texture"],
                  "- bg texture, no band": -t["bg texture, no band"], "tissue fraction": t["tissue fraction"]}
    return pd.Series({k: v.corr(t["Dice bg"], method="spearman") for k, v in candidates.items()})


display(pd.DataFrame({vol: rank_check(t) for vol, t in scores.groupby("volume")}).round(2))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (vol, t) in zip(axes, scores.groupby("volume")):
    for _, r in t.iterrows():
        ax.scatter(r["contrast"], r["Dice bg"], color="#f47230" if r.pred == "GT" else "#257de0")
        ax.annotate(r.pred, (r["contrast"], r["Dice bg"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set(title=vol, xlabel="texture contrast (no GT used)", ylabel="true background Dice")
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. What we see
#
# 1. **The contrast carries signal, but not a strong one.** With the band, Spearman is 0.58 (WL011) and 0.52
#    (WL019), against 0.53 and 0.40 for tissue fraction. With 9 predictions per volume that gap is too small to
#    call a win.
# 2. **The top of the ranking is better than the middle.** The contrast puts the true best first in WL011 (039) and
#    second in WL019 (020, just behind 175, the true second).
# 3. **The tissue side does not catch added tissue as hoped.** The noise-blob masks are the ones that add the most
#    tissue (035 and 017, about 5% of the volume). They are second worst and worst by background Dice, but rank
#    3rd and 5th of 9 by contrast. Their added 5% is diluted in a tissue region that fills about 77% of the volume.
# 4. **The band is not a clear gain.** It helps in WL019 (0.35 to 0.52) and hurts in WL011 (0.80 to 0.58). It also
#    leaves out up to 42% of the voxels, mostly in masks with many small pieces or holes, and so can hide their
#    errors. Two volumes cannot settle the choice, so it should not be tuned on them.
# 5. **Some predictions rank too low.** 061 (WL011) has almost no contrast although it is 5th of 9 by Dice: its
#    background is the most textured of all. 190, the true worst, is ranked above it.
#
# **Limits.** Two volumes, one window size, every 8th slice. The GT has errors of its own: in WL011, prediction 039
# has a higher contrast than the GT. That fits the smooth areas the GT calls tissue, seen in max's notebook.
#
# **Next.** Score small regions instead of one mean per side, so that a few wrong areas are not averaged away.

# %% [markdown]
# ## 5. Small regions instead of one mean per side
#
# We cut each slice into square tiles and compute the same contrast inside each tile:
#
# `tile contrast = mean texture of the tissue in the tile - mean texture of the background in the tile`
#
# The score of a prediction is the mean over its tiles. Each tile compares both sides of a boundary **at the same
# place**, so every tile counts equally and differences between distant parts of the volume no longer matter.
# A tile contrast of zero or less means the boundary there does not separate textured from smooth.
#
# Only tiles with at least 10% of each label can be scored. There is no boundary band here: it would empty most
# small tiles. We show four tile sizes rather than picking the best one.

# %%
TILES = [8, 16, 32, 64]   # tile sides, in voxels
TILE = 16                 # tile used for the table and the maps (about two texture windows)


def tile_mean(volume, tile):
    """Mean of each tile x tile square, slice by slice."""
    z, y, x = volume.shape
    return volume.reshape(z, y // tile, tile, x // tile, tile).mean((2, 4))


def tile_contrast(tex, mask, tile):
    """Texture of tissue minus texture of background in each tile; NaN if a label covers less than 10% of it."""
    share = tile_mean(mask, tile)
    with np.errstate(invalid="ignore", divide="ignore"):
        contrast = tile_mean(tex * mask, tile) / share - tile_mean(tex * ~mask, tile) / (1 - share)
    return np.where((share >= 0.1) & (share <= 0.9), contrast, np.nan)


def score_regions(vol):
    """One row per mask: mean tile contrast for each tile size, and a check of the tile map against the GT.

    `error if <= 0` and `error if > 0` are the true shares of wrong voxels in the tiles with a bad and a good
    contrast. The map is useful if the first is clearly larger.
    """
    tex, masks = load_volume(vol)
    rows = []
    for name, mask in masks.items():
        c = tile_contrast(tex, mask, TILE)
        error = tile_mean(mask != masks["GT"], TILE)
        rows.append({"volume": vol, "pred": name,
                     **{f"tile {n}": np.nanmean(tile_contrast(tex, mask, n)) for n in TILES},
                     "tiles scored": np.isfinite(c).mean(),
                     "error if <= 0": error[c <= 0].mean(), "error if > 0": error[c > 0].mean()})
    return pd.DataFrame(rows)


# %%
regions = scores[["volume", "pred", "Dice bg", "contrast", "contrast, no band", "tissue fraction"]].merge(
    pd.concat([score_regions(v) for v in VOLUMES]), on=["volume", "pred"])
for vol, t in regions.groupby("volume"):
    t = t.drop(columns="volume").set_index("pred").sort_values("Dice bg", ascending=False)
    print(vol)
    display(t[["Dice bg", "contrast", f"tile {TILE}", "tiles scored", "error if <= 0", "error if > 0"]].round(4))
    ranks = t.drop("GT")[["Dice bg", "contrast", "contrast, no band", f"tile {TILE}"]].rank(ascending=False)
    print("Ranks, 1 = best")
    display(ranks.astype(int))

print("Spearman with the true background Dice")
columns = ["contrast", "contrast, no band", *[f"tile {n}" for n in TILES], "tissue fraction"]
display(pd.DataFrame({vol: t[t.pred != "GT"][columns].corrwith(t["Dice bg"], method="spearman")
                      for vol, t in regions.groupby("volume")}).round(2))

# %% [markdown]
# ## 6. The tile map on one slice
#
# Noise-blob prediction 017 of WL019. Left: the image with the predicted boundary. Middle: the tile contrast, orange
# where the boundary does not separate textured from smooth, blue where it does, white where a tile cannot be scored.
# Right: the true errors (blue = added tissue, orange = missed tissue).

# %%
MAP_COLOURS = LinearSegmentedColormap.from_list("contrast", ["#f47230", "#eeeeee", "#257de0"])


def show_map(vol, pred, z=256):
    """Image with the predicted boundary, tile contrast map, and true errors, for one slice."""
    image = np.array(io.read_tiff(ROOT / "image" / f"{vol}.tif")[z], dtype=np.float32)
    tex, masks = load_volume(vol)
    mask, gt = masks[pred], masks["GT"]
    k = z // STEP
    c = tile_contrast(tex[k:k + 1], mask[k:k + 1], TILE)[0]
    limit = np.nanpercentile(np.abs(c), 95)
    errors = np.ones((*image.shape, 3))
    errors[mask[k] & ~gt[k]] = (0.15, 0.49, 0.88)
    errors[~mask[k] & gt[k]] = (0.96, 0.45, 0.19)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    axes[0].imshow(image, cmap="gray", vmin=np.percentile(image, 0.5), vmax=np.percentile(image, 99.5))
    axes[0].contour(mask[k], [0.5], colors="#00b894", linewidths=0.6)
    axes[1].imshow(c, cmap=MAP_COLOURS, vmin=-limit, vmax=limit)
    axes[2].imshow(errors)
    for ax, title in zip(axes, [f"{vol}, prediction {pred}, z = {z}", "tile contrast (no GT used)", "true errors"]):
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    plt.show()


show_map("WL019", "017")

# %% [markdown]
# ## 7. What small regions change
#
# 1. **They do not improve the ranking overall.** With 16-voxel tiles, Spearman is 0.63 (WL011) and 0.30 (WL019),
#    against 0.58 and 0.52 for one mean per side. No tile size is better in both volumes: 8 voxels gives the highest
#    value in WL011 (0.83) but only 0.32 in WL019.
# 2. **They push the noise-blob masks down, which was the aim.** 035 goes from rank 3 to 7 (it should be 8) and 017
#    from 5 to 6 (it should be 9). Leaving out the band is part of the reason: the global contrast without the band
#    already ranks 035 8th and 017 5th.
# 3. **Other predictions move the wrong way.** 125 (WL019) rises from 9 to 3 (true rank 8), 128 (WL011) from 6 to 3
#    (true rank 7), and 106 (WL019) drops from 6 to 8 (true rank 3).
# 4. **The tile map is not an error map.** Tiles with a bad contrast hold about as many wrong voxels as tiles with a
#    good one. Only 010, 171, 037 and 053 show a gap, of 6 to 11 points.
#
# **Why.** A wrong boundary inside textured tissue has similar texture on both sides, so its contrast is close to
# zero and its sign is mostly chance. The average over many tiles still says something; a single tile does not.
# Tiles with one label only (57 to 89% of them, depending on the prediction) cannot be scored, so a whole missed
# villus is seen only at its border.
#
# **Also tried, not kept.** Calling each tile "textured" or "smooth" with an automatic (Otsu) threshold, to score
# one-label tiles too. It fails because the two classes overlap: about 45% (WL011) and 32% (WL019) of the GT tissue
# itself falls in "smooth" tiles.
#
# **Next.** Texture alone looks close to its limit here. The edge score asks a different question, whether the
# boundary sits on an image edge, and should be tested next against the same two volumes.

# %% [markdown]
# ## 8. Edge score: does the boundary sit on an image edge?
#
# A correct boundary should follow a change of grey level. We measure how fast the grey level changes (the gradient)
# on the predicted boundary, and divide it by the same measure after moving that boundary a few voxels:
#
# `edge score = mean gradient on the boundary / mean gradient on the moved boundary`
#
# Above 1, the boundary follows edges better than a copy of itself placed nearby. About 1 means its exact place does
# not matter, as for a random line. Dividing by the moved copy cancels most of the effect of blur and of edges inside
# textured tissue. The defaults (smoothing 2, shift 8) were set before looking at the scores; the other settings are
# shown only to see how stable the result is.

# %%
SMOOTH = 2   # smoothing of the image before taking the gradient, in voxels
SHIFT = 8    # how far the boundary is moved, in voxels


def gradient(image, smooth):
    """Strength of the grey-level change at each voxel, within each z slice."""
    return ndi.gaussian_gradient_magnitude(image, smooth, axes=(1, 2))


def boundary(mask):
    """True where the label differs from the voxel above or to the left, in the same slice."""
    edge = np.zeros_like(mask)
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    edge[:, :, 1:] |= mask[:, :, 1:] != mask[:, :, :-1]
    return edge


def edge_score(grad, mask, shift):
    """Mean gradient on the boundary divided by the mean on the boundary moved up, down, left and right."""
    edge = boundary(mask)
    moves = [(shift, 0), (-shift, 0), (0, shift), (0, -shift)]
    return grad[edge].mean() / np.mean([grad[np.roll(edge, move, axis=(1, 2))].mean() for move in moves])


def score_edges(vol):
    """One row per mask: the edge score for each smoothing and shift."""
    image = read_slices(ROOT / "image" / f"{vol}.tif", np.float32)
    masks = load_volume(vol)[1]
    settings = [(SMOOTH, SHIFT), (1, SHIFT), (4, SHIFT), (SMOOTH, 4), (SMOOTH, 16)]
    grads = {s: gradient(image, s) for s in (1, 2, 4)}
    return pd.DataFrame([{"volume": vol, "pred": name,
                          **{f"edge {s}/{d}": edge_score(grads[s], mask, d) for s, d in settings}}
                         for name, mask in masks.items()])


# %% [markdown]
# Columns are named `edge smoothing/shift`. `both` is the average of two ranks, edge score and texture contrast
# (section 2), to see whether they complete each other.

# %%
EDGE = f"edge {SMOOTH}/{SHIFT}"
edges = scores[["volume", "pred", "Dice bg", "contrast", "tissue fraction"]].merge(
    pd.concat([score_edges(v) for v in VOLUMES]), on=["volume", "pred"])
preds = edges[edges.pred != "GT"].copy()
preds["both"] = preds.groupby("volume")[["contrast", EDGE]].rank().mean(axis=1)

for vol, t in edges.groupby("volume"):
    print(vol)
    display(t.set_index("pred").sort_values("Dice bg", ascending=False)[["Dice bg", "contrast", EDGE]].round(4))
    print("Ranks, 1 = best")
    display(preds[preds.volume == vol].set_index("pred")[["Dice bg", "contrast", EDGE, "both"]]
            .rank(ascending=False).sort_values("Dice bg"))

print("Spearman with the true background Dice")
columns = [c for c in edges if c.startswith("edge")] + ["contrast", "both", "tissue fraction"]
display(pd.DataFrame({vol: t[columns].corrwith(t["Dice bg"], method="spearman")
                      for vol, t in preds.groupby("volume")}).round(2))


# %%
def show_boundaries(vol, names, z=256):
    """The image with the boundary of each named mask, one panel per mask, for one slice."""
    image = np.array(io.read_tiff(ROOT / "image" / f"{vol}.tif")[z], dtype=np.float32)
    masks = load_volume(vol)[1]
    low, high = np.percentile(image, [0.5, 99.5])
    fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 4.8))
    for ax, name in zip(axes, names):
        ax.imshow(image, cmap="gray", vmin=low, vmax=high)
        ax.contour(masks[name][z // STEP], [0.5], colors="#00b894", linewidths=0.8)
        score = edges[(edges.volume == vol) & (edges.pred == name)][EDGE].item()
        ax.set_title(f"{vol} {name}, edge score {score:.2f}")
        ax.axis("off")
    fig.tight_layout()
    plt.show()


show_boundaries("WL011", ["GT", "039", "190"])
show_boundaries("WL019", ["GT", "020", "017"])

# %% [markdown]
# ## 9. What the edge score tells us
#
# 1. **It works in WL019, the sharp volume.** Spearman is 0.67, with the two best predictions first and the worst
#    last. The GT has the highest score of all (1.40).
# 2. **It fails in WL011, the blurry one.** Spearman is -0.20 and the true worst prediction, 190, comes first. The
#    other settings give the same picture, so this is not a matter of tuning.
# 3. **In WL011 the GT is part of the problem.** The GT itself scores 1.02, no better than a moved copy. On the slice
#    above, its boundary has blocky bars that match nothing in the image, while 190 follows visible edges, including
#    the dark crack. We cannot say from this that 190 is right: it calls only 49% of the volume tissue, against 85%
#    for the GT. But an image-based score cannot agree with a GT that does not follow the image.
# 4. **It finds the noise blobs, which texture missed.** 035 and 017 score 1.00 and come last in both volumes.
# 5. **Averaging the two ranks is not a clear gain.** It gives 0.28 and 0.67, against 0.58 and 0.52 for texture alone.
#
# **Limits.** Two volumes with 9 predictions each. The moved boundary wraps around at the image border, which affects
# few voxels. A strong edge is not always the tissue border: cracks and bright rims count too.
#
# **Next.** A safer use of the edge score is as a warning: a value of about 1.00 marks a boundary unrelated to the
# image. In a blurry volume good predictions are also close to 1 (147 scores 1.002), so first look at the spread of
# the score in the 18 volumes without GT.

# %% [markdown]
# ## 10. Both scores on all 20 volumes
#
# 18 volumes have no GT, so here we cannot say whether a ranking is right. We can ask whether these volumes behave
# like WL019 (edges useful) or like WL011 (edges useless), and whether the two scores agree. WL011 and WL019 are kept
# as reference points. Settings are unchanged.

# %%
def score_all(vol):
    """One row per prediction file of a volume: both scores, tissue fraction and boundary share. No GT used.

    Identical files are all kept, because the final ranking needs every file, and marked in `copy`.
    """
    image = read_slices(ROOT / "image" / f"{vol}.tif", np.float32)
    tex, grad = texture(image), gradient(image, SMOOTH)
    unique = unique_predictions(vol)
    rows = []
    for path in io.group_predictions(ROOT / "segmentations")[vol]:
        mask = read_slices(path, bool)
        rows.append({"volume": vol, "pred_id": io.pred_id(path), "copy": path not in unique,
                     "contrast": texture_contrast(tex, mask, BAND)["contrast"],
                     "edge": edge_score(grad, mask, SHIFT),
                     "tissue fraction": mask.mean(), "boundary share": boundary(mask).mean()})
    return pd.DataFrame(rows)


everything = pd.concat([score_all(v) for v in io.group_predictions(ROOT / "segmentations")], ignore_index=True)

# %% [markdown]
# **Saved scores.** One row per file and method, with the columns of `CONTRACTS.md`.

# %%
table = everything.melt(["volume", "pred_id"], ["contrast", "edge"], "method", "score")
table["method"] = table["method"].map({"contrast": "texture_contrast", "edge": "edge_score"})
table.insert(0, "dataset", "placenta")
table["rank"] = table.groupby(["volume", "method"])["score"].rank(ascending=False, method="min").astype(int)
out = paths.results("placenta_image_scores", "scores.parquet", user="sam")
table.to_parquet(out, index=False)
print(len(table), "rows saved to", out.relative_to(paths.REPO_ROOT))

# %% [markdown]
# **Summary per volume**, sorted by the middle edge score. `agree` is the Spearman correlation between the two scores.
# `contrast ~ size` is the correlation between texture contrast and tissue fraction: close to 1 means the contrast
# mostly prefers the largest mask.

# %%
def summary(t):
    """Spread of the edge score, and rank correlations between the scores, for one volume."""
    return pd.Series({"edge min": t["edge"].min(), "edge median": t["edge"].median(), "edge max": t["edge"].max(),
                      "agree": t["contrast"].corr(t["edge"], method="spearman"),
                      "contrast ~ size": t["contrast"].corr(t["tissue fraction"], method="spearman"),
                      "edge ~ size": t["edge"].corr(t["tissue fraction"], method="spearman"),
                      "median tissue fraction": t["tissue fraction"].median()})


single = everything[~everything["copy"]].copy()
single[["contrast rank", "edge rank"]] = single.groupby("volume")[["contrast", "edge"]].rank(ascending=False)
single["n"] = single.groupby("volume")["edge"].transform("size")
by_volume = pd.DataFrame({v: summary(t) for v, t in single.groupby("volume")}).T.sort_values("edge median")
display(by_volume.round(2))

no_gt = single[~single["volume"].isin(VOLUMES)]
best = no_gt[no_gt["edge rank"] == 1]
speckled = no_gt.loc[no_gt.groupby("volume")["boundary share"].idxmax()]
print("Over the 18 volumes without GT:")
print("  best by edge is in the top 3 by contrast:", (best["contrast rank"] <= 3).sum())
print("  mask with the most boundary is last or second to last by edge:", (speckled["edge rank"] >= speckled["n"] - 1).sum())
print("  the same mask is in the top half by contrast:", (speckled["contrast rank"] <= speckled["n"] / 2).sum())
print("  contrast ~ size above 0.8:", (by_volume.drop(VOLUMES)["contrast ~ size"] > 0.8).sum())

# %%
fig, ax = plt.subplots(figsize=(11, 4))
for x, vol in enumerate(by_volume.index):
    values = single[single["volume"] == vol]["edge"]
    ax.scatter([x] * len(values), values, color="#f47230" if vol in VOLUMES else "#257de0", alpha=0.7)
ax.axhline(1, color="#777777", linewidth=0.8)
ax.set_xticks(range(len(by_volume)), by_volume.index, rotation=60)
ax.set(ylabel="edge score", title="Edge score of each prediction (orange: the two volumes with GT)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
plt.show()


# %% [markdown]
# **Three volumes by eye**, tissue in yellow. WL014 is a typical sharp volume: its two best and two of its worst by edge
# score. WL006 and WL007 are the odd ones: two predictions with little tissue and the two that fill the volume.

# %%
def show_masks(choices, z=256):
    """One row per volume: the image, then the image with each chosen prediction in yellow."""
    fig, axes = plt.subplots(len(choices), 5, figsize=(14, 3 * len(choices)))
    for row, (vol, ids) in zip(axes, choices.items()):
        image = np.array(io.read_tiff(ROOT / "image" / f"{vol}.tif")[z])
        low, high = np.percentile(image, [0.5, 99.5])
        for ax, i in zip(row, [None, *ids]):
            ax.imshow(image, cmap="gray", vmin=low, vmax=high)
            if i is not None:
                mask = np.array(io.read_tiff(ROOT / "segmentations" / f"{vol}_pred_{i:03d}.tif")[z]) > 0
                ax.imshow(np.ma.masked_where(~mask, mask), cmap="autumn", alpha=0.4, vmin=0, vmax=1)
                score = single[(single["volume"] == vol) & (single["pred_id"] == i)]["edge"].item()
            ax.set_title(vol if i is None else f"{i:03d}, edge {score:.2f}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    plt.show()


show_masks({"WL014": [160, 49, 7, 68], "WL006": [43, 117, 74, 194], "WL007": [60, 113, 48, 138]})

# %% [markdown]
# ## 11. What the 18 volumes without GT tell us
#
# 1. **WL011 is the exception, not the rule.** WL011 and WL019 have the two lowest middle edge scores of all 20
#    volumes (1.04 and 1.06; the others go from 1.09 to 1.38). Boundaries follow the image better almost everywhere
#    else, so the edge score deserves more weight than the WL011 check suggested.
# 2. **By eye, the edge ranking makes sense in WL014.** The two best follow the villi; the two worst are a noise blob
#    (007) and an eroded mask that misses the bright rims (068). This is one slice of one volume, not a proof.
# 3. **The edge score keeps finding speckled masks.** The mask with the most boundary is last or second to last by
#    edge in 15 of 18 volumes. Texture contrast puts the same mask in its top half in 11 of 18.
# 4. **Texture contrast often just prefers the largest mask.** Its correlation with tissue fraction is above 0.8 in
#    10 of 18 volumes. This is the "bigger is better" trap of `docs/HANDOFF_3D.md`. The edge score does not have it:
#    its correlation with size stays between -0.49 and 0.50.
# 5. **The scores agree on the top more than on the order.** The best by edge is in the top 3 by contrast in 13 of 18
#    volumes, but over the full list they often disagree (`agree` is below 0.4 in 12 of 18).
# 6. **WL006 and WL007 need a human look.** In each, two predictions call 67 to 89% of the volume tissue and the other
#    eight call 1 to 5%. Both scores rank by details and cannot tell which reading is right. If the dense grainy
#    material is tissue, both scores put the wrong group on top.
#
# **Limits.** Without GT, points 1 to 5 show that the edge score behaves sensibly, not that its ranking is correct.
#
# **Next.** Use the edge score as the main placenta score and texture contrast as support, and decide WL006 and WL007
# by looking at the image. This reverses the choice made after section 9, which rested on WL011.
