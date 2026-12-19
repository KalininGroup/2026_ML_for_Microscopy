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
# # FIB-SEM figures for the video (results part)
#
# One plain figure per sentence of the FIB-SEM results line: the image with the label drawn over it, no text, no
# outlines. Colours: blue vacuum, teal lamella, orange protective top layer (GIS).
#
# 1. Each image has 4 labels; the key says which one an expert proofread.
# 2. Our chosen score (d2_v1) picks the proofread label in 48 of 169 images (28%, chance 25%), but scores a broken
#    copy lower than its original 90% of the time (63% for damage kinds it never saw, chance 50%).
# 3. What breaking a mask looks like: one damage it trained on, one it never saw.
# 4. Where it misses, it usually picks model_1, which is very close to the expert's label.
#
# Sources: the data, `key.csv` (which slot is proofread), T033's key-check picks
# (`$RESULTS_DIR/max/combiner/key_check/fibsem_key_check_picks.csv`), and `hack.common.damage` for the broken copies.

# %%
import zlib
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from hack.common import paths
from hack.common.damage import damage
from hack.features import fibsem as F

BG = "white"            # set to "#10151c" for sam's dark video background
TEAL, GREY, BROKE = "#00a888", "#a9b1bc", "#c17a56"
CM = ListedColormap([(0, 0, 0, 0), matplotlib.colors.to_rgba("#c87a4c", 0.6), matplotlib.colors.to_rgba("#3cbfa0", 0.45),
                     (0, 0, 0, 0), matplotlib.colors.to_rgba("#27588d", 0.6)])
KEY = pd.read_csv(paths.DATA_DIR / "s1_fibsem" / "key.csv").set_index("image_id")
PICKS = pd.read_csv(paths.results("combiner", "key_check", "fibsem_key_check_picks.csv")).set_index("volume")


def crop(*labels):
    """Rows and columns around the lamella and top layer of all given labels, plus a margin."""
    m = np.zeros(labels[0].shape, bool)
    for L in labels:
        m |= (L == F.LAMELLA) | (L == F.GIS)
    ys, xs = np.nonzero(m); p = 70
    return slice(max(ys.min() - p, 0), ys.max() + p), slice(max(xs.min() - p, 0), xs.max() + p)


def show(img, labels, size=(16, 9)):
    """Panels side by side: the image, with each label drawn over it (None = image only)."""
    fig, axes = plt.subplots(1, len(labels), figsize=size, facecolor=BG)
    for ax, L in zip(np.atleast_1d(axes), labels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        if L is not None:
            ax.imshow(L, cmap=CM, vmin=0, vmax=4, interpolation="nearest")
        ax.axis("off")
    fig.tight_layout()
    return fig

# %% [markdown]
# ## 1. Four labels per image, one proofread by an expert
# Lamella `img_0027`, its labels A to D in order. The printed line says which one is the expert's.

# %%
IID = "img_0027"
im = F.load_fibsem(IID)
sy, sx = crop(*im.labels.values())
img = im.image[sy, sx]
proof = next(s for s in "ABCD" if KEY.loc[IID, s] == "proofread")
print("proofread label:", proof, "| others:", {s: KEY.loc[IID, s] for s in "ABCD" if s != proof})
show(img, [im.labels[s][sy, sx] for s in "ABCD"], size=(16, 5));

# %% [markdown]
# ## 2. How often our score picks the proofread label, and how often it notices a broken mask
# Left: share of the 169 images where our chosen score (d2_v1) picks the proofread label, with its 95% interval over
# look-alike groups (T033's key check); dashed line: a 1-in-4 guess. Right: share of broken copies that score lower than
# their original, for damage kinds seen in training and for kinds held out of it (mean and SE over 5 folds, T013);
# dashed line: a coin flip.

# %%
k = pd.read_csv(paths.results("combiner", "key_check", "fibsem_key_check.csv")).set_index("method").loc["d2_v1"]
c = pd.read_csv(paths.results("combiner", "fibsem", "check_leave_copy_kind_out.csv"))
c = c[c.copy_kind == "label_damage"].groupby("setting").pair_acc.agg(["mean", "sem"])
print(f"proofread picked: {k.correct}/{k.n_images} = {k.accuracy:.1%} (95% {k.boot_lo:.1%}-{k.boot_hi:.1%})")
print(c.round(3))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG)
a1.bar([0], [k.accuracy * 100], yerr=[[(k.accuracy - k.boot_lo) * 100], [(k.boot_hi - k.accuracy) * 100]],
       color=TEAL, width=0.5, capsize=8)
a1.axhline(25, ls="--", color=GREY); a1.set_xticks([0], ["proofread label picked"]); a1.set_xlim(-0.8, 0.8)
a2.bar([0, 1], c.loc[["seen", "unseen"], "mean"] * 100, yerr=c.loc[["seen", "unseen"], "sem"] * 100,
       color=TEAL, width=0.5, capsize=8)
a2.axhline(50, ls="--", color=GREY); a2.set_xticks([0, 1], ["damage seen in training", "damage never seen"])
for ax in (a1, a2):
    ax.set_ylim(0, 100); ax.set_ylabel("%"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout();

# %% [markdown]
# ## 3. Breaking a mask on purpose
# The proofread label of `img_0027`, then the same label broken two ways: the lamella eats into the vacuum above it (a
# damage the score was trained on), and every border roughened (`boundary_jitter`, an exam damage it never saw).
# Change `SEEN` or `NEW` to try other kinds: `bg_in_lamella`, `crack_in_bulk`, `gis_over_lamella`, `speckle`,
# `class_dropped_gis`.

# %%
SEEN, NEW = ("vacuum_eats_lamella", 150), ("boundary_jitter", 60)
lab = im.labels[proof]


def broken(kind, level):
    for s in range(20):  # some draws change nothing (e.g. no crack to delete): take the first that does
        b = damage(lab, kind, level, np.random.default_rng([s, zlib.crc32((IID + kind).encode())]), pixel_nm=im.pixel_nm)
        if (b != lab).any():
            return b
    raise RuntimeError(kind)


show(img, [lab[sy, sx], broken(*SEEN)[sy, sx], broken(*NEW)[sy, sx]], size=(16, 6));

# %% [markdown]
# ## 4. The expert's label against the best model's
# An image where our score picked `model_1` instead of the proofread label: the expert's label, model_1's label, and the
# image alone with only the pixels where they disagree. Set `IID2` to look at another one; the cell lists candidates.

# %%
miss = [i for i, r in PICKS.iterrows() if r["d2_v1"] != r["proofread"] and KEY.loc[i, r["d2_v1"]] == "model_1"]
print(len(miss), "images where we picked model_1; first few:", miss[:10])
IID2 = "img_0003"
e = F.load_fibsem(IID2)
a, b = e.labels[PICKS.loc[IID2, "proofread"]], e.labels[PICKS.loc[IID2, "d2_v1"]]
sy2, sx2 = crop(a, b)
a, b, img2 = a[sy2, sx2], b[sy2, sx2], e.image[sy2, sx2]
diff = a != b
print(f"{IID2}: labels differ on {diff.mean():.1%} of the pixels")
fig = show(img2, [a, b, None], size=(16, 7))
fig.axes[2].imshow(diff, cmap=ListedColormap([(0, 0, 0, 0), matplotlib.colors.to_rgba(BROKE, 0.95)]), vmin=0, vmax=1,
                   interpolation="nearest");
