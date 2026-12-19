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
# # Does the tissue-fraction map get better with more predictions?
#
# **The map.** For each voxel of a placenta volume, take a set of `n` predictions and compute the fraction
# of them that call the voxel tissue. This is the map from section 7 of
# `notebooks/max/03_first_look_placenta`, which used all 9 unique predictions.
#
# **The question.** If we only had 2, 4 or 8 predictions instead of all of them (max), how good would the
# map be? Is there a correlation between the number of predictions and the quality of the map?
#
# **How we answer it.** We build the map for *every possible combination* of 2, 4, 8 and max predictions
# and compare each map with the ground truth (GT). There are few enough combinations to do them all, so
# nothing depends on a random draw. Only WL011 and WL019 have GT, so only these two volumes can be used.
#
# **Duplicates.** Each of the two volumes has 10 prediction files, but two of them are byte-identical.
# We keep one copy, otherwise it would vote twice. So max = 9, not 10.

# %%
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from hack.common import io, paths

ROOT = paths.placenta_root()
OUT = paths.results("tissue_fraction_vs_n", user="sam")
VOLUMES = ["WL011", "WL019"]        # the only volumes with GT
Z = 256                             # slice used for the pictures
COLOR = {"WL011": "#257de0", "WL019": "#f47230"}
INK, MUTED, GRID = "#333333", "#777777", "#e6e6e6"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 10})
pd.set_option("display.precision", 3)
print("outputs:", OUT)

# %% [markdown]
# ## 1. Load the predictions as vote patterns
#
# With 9 predictions, a voxel can only have 2^9 = 512 different vote patterns (who says tissue, who does
# not). We count how many GT-tissue and GT-background voxels have each pattern. Every score below can be
# computed exactly from this small table, on all 134 million voxels, without reading the volumes again.

# %%
def load_patterns(vol):
    """Count voxels per (GT label, vote pattern). Bit i of the pattern is the vote of prediction i."""
    files = io.group_predictions(ROOT / "segmentations")[vol]
    copies = {p for g in io.find_duplicates(files) for p in g[1:]}
    kept = [p for p in files if p not in copies]
    gt = np.asarray(io.read_tiff(ROOT / "sample_groundtruth" / f"{vol}_gt.tif")) > 0
    code = np.zeros(gt.shape, np.uint16)
    for i, p in enumerate(kept):        # one prediction in memory at a time
        code |= (np.asarray(io.read_tiff(p)) > 0).astype(np.uint16) << i
    size = 1 << len(kept)
    hist = np.stack([np.bincount(code[~gt], minlength=size), np.bincount(code[gt], minlength=size)])
    image = np.asarray(io.read_tiff(ROOT / "image" / f"{vol}.tif")[Z])
    return {"ids": [f"{io.pred_id(p):03d}" for p in kept], "hist": hist,
            "code_xy": code[Z].copy(), "gt_xy": gt[Z].copy(), "image_xy": image}

data = {vol: load_patterns(vol) for vol in VOLUMES}
N_MAX = len(data["WL011"]["ids"])
assert all(len(d["ids"]) == N_MAX for d in data.values())
SIZES = [2, 4, 8, N_MAX]
for vol, d in data.items():
    print(f"{vol}: {N_MAX} unique predictions {d['ids']}, GT tissue {100 * d['hist'][1].sum() / d['hist'].sum():.1f}%")

# %% [markdown]
# ## 2. Score every combination
#
# "Quality of the map" can mean different things, so we use several scores:
#
# | score | what it asks | better |
# |---|---|---|
# | `AUC` | take one tissue and one background voxel at random: how often does the tissue voxel have the higher fraction? (0.5 = chance; ties count half) | higher |
# | `Brier` | mean squared difference between the fraction and the GT (0 or 1): is the fraction itself right? | lower |
# | `Dice bg, half` | call tissue where at least half of the predictions say tissue, then Dice with GT on the background class | higher |
# | `Dice tissue, half` | same mask, Dice on the tissue class | higher |
# | `Dice bg, best cut` | same, with the vote threshold that fits the GT best | higher |
#
# Background Dice is more telling than tissue Dice here because tissue fills about 85% of the volume, so
# tissue Dice is high for almost any mask. `best cut` uses the GT to choose its threshold: it shows what
# the map *contains*, not what we could reach without GT. It also has a small built-in advantage at larger
# `n`, because there are more thresholds to choose from.
#
# **Ties.** With an even `n`, half of the predictions can say tissue and half not. "At least half" calls
# this tissue; a strict majority (`Dice bg, strict`) calls it background. We keep both to see how much it
# matters.

# %%
def score_subset(hist, subset):
    """Scores of the tissue-fraction map built from the predictions in `subset` (indices)."""
    n = len(subset)
    patterns = np.arange(hist.shape[1])
    votes = sum((patterns >> i) & 1 for i in subset)
    bg, ti = (np.bincount(votes, weights=h, minlength=n + 1) for h in hist)   # voxels per vote count
    n_bg, n_ti = bg.sum(), ti.sum()
    frac = np.arange(n + 1) / n
    # masks "at least k votes", for k = 1..n
    tp = np.array([ti[k:].sum() for k in range(1, n + 1)])
    fp = np.array([bg[k:].sum() for k in range(1, n + 1)])
    fn, tn = n_ti - tp, n_bg - fp
    dice_ti, dice_bg = 2 * tp / (2 * tp + fp + fn), 2 * tn / (2 * tn + fp + fn)
    half, strict = (n + 1) // 2 - 1, n // 2     # positions of "at least half" and "more than half"
    return {
        "AUC": (ti * (np.cumsum(bg) - bg / 2)).sum() / (n_ti * n_bg),
        "Brier": (ti * (1 - frac) ** 2 + bg * frac ** 2).sum() / (n_ti + n_bg),
        "Dice bg, half": dice_bg[half],
        "Dice tissue, half": dice_ti[half],
        "Dice bg, strict": dice_bg[strict],
        "Dice bg, best cut": dice_bg.max(),
        "best cut (votes)": int(dice_bg.argmax()) + 1,
    }

rows = []
for vol, d in data.items():
    for n in range(1, N_MAX + 1):
        for s in combinations(range(N_MAX), n):
            rows.append({"volume": vol, "n": n, "subset": s, "preds": " ".join(d["ids"][i] for i in s),
                         **score_subset(d["hist"], s)})
scores = pd.DataFrame(rows)                       # all sizes 1..max, used in section 5
asked = scores[scores["n"].isin(SIZES)]           # the sizes of the question
scores.drop(columns="subset").to_csv(OUT / "scores_all_combinations.csv", index=False)

METRICS = ["AUC", "Brier", "Dice bg, half", "Dice tissue, half", "Dice bg, strict", "Dice bg, best cut"]
display(asked.groupby(["volume", "n"]).size().unstack().rename_axis(columns="combinations per n"))
display(asked.groupby(["volume", "n"])[METRICS].mean().rename_axis(columns="mean over combinations"))
display(asked.groupby(["volume", "n"])[METRICS].std().rename_axis(columns="standard deviation over combinations"))

# %% [markdown]
# Max has a single combination, so it has no spread. The spread at 8 is also small by construction: any
# two sets of 8 out of 9 share at least 7 predictions.

# %% [markdown]
# ## 3. What the maps look like
#
# WL011, slice z = 256. First the image and the GT, then one typical map per size (the combination with the median
# AUC for that size). Pale = few predictions say tissue, dark = all do. With 2 predictions the map has only
# three levels (0, half, 1); with more predictions it becomes graded.

# %%
d = data["WL011"]
fig, axes = plt.subplots(2, 3, figsize=(13, 8.6))
axes = axes.ravel()
axes[0].imshow(d["image_xy"], cmap="gray", vmin=np.percentile(d["image_xy"], 0.5), vmax=np.percentile(d["image_xy"], 99.5))
axes[0].set_title("WL011 image")
axes[1].imshow(d["gt_xy"], cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
axes[1].set_title("ground truth (dark = tissue)")
for ax, n in zip(axes[2:], SIZES):
    t = asked[(asked["volume"] == "WL011") & (asked["n"] == n)].sort_values("AUC")
    row = t.iloc[len(t) // 2]
    frac = np.mean([(d["code_xy"] >> i) & 1 for i in row["subset"]], axis=0)
    im = ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"n = {n}{' (max)' if n == N_MAX else ''}, AUC {row['AUC']:.3f}")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="fraction of predictions calling tissue")
fig.savefig(OUT / "example_maps.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Number of predictions against quality
#
# One dot per combination; the black bar is the mean for that size. The y-axes are zoomed in and differ
# between columns, so compare dots within a panel, not heights between columns.

# %%
def strip(metrics, name):
    fig, axes = plt.subplots(len(VOLUMES), len(metrics), figsize=(4 * len(metrics), 6.8), sharex=True, sharey="col")
    rng = np.random.default_rng(0)      # horizontal jitter only, to separate the dots
    for r, vol in enumerate(VOLUMES):
        for c, m in enumerate(metrics):
            ax = axes[r, c]
            for x, n in enumerate(SIZES):
                y = asked.loc[(asked["volume"] == vol) & (asked["n"] == n), m]
                jit = rng.uniform(-0.2, 0.2, len(y)) if len(y) > 1 else 0
                ax.scatter(x + jit, y, s=26, color=COLOR[vol], alpha=0.55, linewidth=0, zorder=2)
                ax.hlines(y.mean(), x - 0.3, x + 0.3, color="black", linewidth=2, zorder=3)
            ax.set_xticks(range(len(SIZES)), [str(n) for n in SIZES[:-1]] + [f"max ({N_MAX})"])
            ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(f"{m} ({'lower' if m == 'Brier' else 'higher'} is better)")
            if r == len(VOLUMES) - 1:
                ax.set_xlabel("number of predictions")
            if c == 0:
                ax.set_ylabel(vol, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=110)
    plt.show()

strip(["AUC", "Brier", "Dice bg, half", "Dice bg, best cut"], "quality_vs_n")

# %% [markdown]
# The same in numbers: Spearman rank correlation between `n` and each score, over all combinations.
# We give no p-values on purpose: the combinations reuse the same 9 predictions, so they are not
# independent and a p-value would look far too good. To see if the result hangs on one particular
# prediction, we also leave out each prediction in turn, redo the correlation with the remaining 8
# (sizes 2, 4, 8), and show the lowest and highest value.

# %%
def rho(t, m):
    return t["n"].corr(t[m], method="spearman")

rows = []
for vol in VOLUMES:
    t = asked[asked["volume"] == vol]
    loo = [t[[i not in s for s in t["subset"]]] for i in range(N_MAX)]
    for m in METRICS:
        r = [rho(u, m) for u in loo]
        rows.append({"volume": vol, "score": m, "Spearman with n": rho(t, m),
                     "lowest, one left out": min(r), "highest, one left out": max(r)})
corr = pd.DataFrame(rows).set_index(["score", "volume"]).unstack()
display(corr.reindex(METRICS).round(2))

# %% [markdown]
# **What to take from this.**
#
# - **The map itself gets better with more predictions.** AUC rises and Brier falls in both volumes. The
#   correlation is moderate, not close to 1, because combinations of the same size differ a lot,
#   especially at 2.
# - **The mask at "at least half" does not get better.** Its correlation with `n` is about zero, and the
#   mean at max is below the mean at 2.
# - **Do not be misled by the strict majority.** It shows a clear positive correlation, but mostly because
#   ties are common with 2 predictions and the strict rule turns all of them into background. These
#   predictions already miss tissue, so that rule does the most damage at small `n`.
#
# The two results fit together. Most errors are missed tissue, so the right cut is a low one. With 2
# predictions "at least half" means 1 vote, with 8 it means 4 votes, and with 9 it means 5: the rule gets
# stricter as `n` grows, which cancels the gain from the better map. The drop from 8 to max comes from this
# step from an even to an odd number, not from the ninth prediction being bad. With a suitable cut (`best cut`) the
# gain is there.

# %% [markdown]
# ## 5. Where does the gain level off?
#
# Same scores for every size from 1 to 9, averaged over all combinations. The band goes from the 10th to
# the 90th percentile of the combinations. The vertical lines mark the sizes of the question.

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
for ax, m in zip(axes, ["AUC", "Brier", "Dice bg, best cut"]):
    for n in SIZES:
        ax.axvline(n, color=GRID, linewidth=1, zorder=0)
    for vol in VOLUMES:
        g = scores[scores["volume"] == vol].groupby("n")[m]
        ax.fill_between(range(1, N_MAX + 1), g.quantile(0.1), g.quantile(0.9), color=COLOR[vol], alpha=0.13, linewidth=0)
        ax.plot(range(1, N_MAX + 1), g.mean(), color=COLOR[vol], linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", label=vol)
    ax.set_xticks(range(1, N_MAX + 1)); ax.set_xlabel("number of predictions")
    ax.set_title(f"{m} ({'lower' if m == 'Brier' else 'higher'} is better)")
axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "levelling_off.png", dpi=110)
plt.show()

mean_n = scores.groupby(["volume", "n"])[["AUC", "Brier", "Dice bg, best cut"]].mean()
gain = []
for vol in VOLUMES:
    for m in mean_n.columns:
        v = mean_n.loc[vol, m]
        gain.append({"volume": vol, "score": m,
                     **{f"share of gain reached at {n} (%)": 100 * (v[n] - v[1]) / (v[N_MAX] - v[1]) for n in SIZES[:-1]}})
print("Share of the total gain from 1 prediction to max that is already reached at 2, 4 and 8:")
display(pd.DataFrame(gain).set_index(["score", "volume"]).sort_index().round(0))

b1, b2 = (mean_n["Brier"].xs(k, level="n") for k in (1, 2))
B = 2 * (b1 - b2)
fit_error = max(abs(mean_n.loc[(v, n), "Brier"] - (b1[v] - B[v] + B[v] / n)) for v in VOLUMES for n in range(1, N_MAX + 1))
print(f"Mean Brier = floor + B/n, largest deviation {fit_error:.1e}")
display(pd.DataFrame({"Brier at max": mean_n["Brier"].xs(N_MAX, level="n"), "floor (n to infinity)": b1 - B}))

# %% [markdown]
# **A caution about Brier.** Averaged over all combinations, Brier *has* to fall as a floor plus B/n: this
# is a mathematical property of averaging votes, and the check above confirms it to rounding error. So the
# fact that it falls is not a discovery. What the data tells us is the size of the gain and the floor: the
# part of the error shared by the predictions, which more predictions *of the same kind* would not remove.
# AUC and Dice have no such guarantee, so they are the more informative scores for the question.

# %% [markdown]
# ## 6. How many, or which ones?
#
# At a fixed size, is a map good because its predictions are good? For each combination we take the mean
# quality of its members, scored one by one (AUC of each single prediction), and correlate it with the
# AUC of the map. Below, the same for sizes 2 and 4 in a figure. The size 8 values are in the table, but
# with only 9 points they say little.

# %%
single = {vol: scores[(scores["volume"] == vol) & (scores["n"] == 1)]["AUC"].to_numpy() for vol in VOLUMES}
asked = asked.assign(**{"mean member AUC": [single[v][list(s)].mean() for v, s in zip(asked["volume"], asked["subset"])]})

rows = []
for (vol, n), t in asked[asked["n"] < N_MAX].groupby(["volume", "n"]):
    rows.append({"volume": vol, "n": n, "Spearman(member AUC, map AUC)": t["mean member AUC"].corr(t["AUC"], method="spearman"),
                 "worst map AUC": t["AUC"].min(), "best map AUC": t["AUC"].max(),
                 "worst combination": t.loc[t["AUC"].idxmin(), "preds"], "best combination": t.loc[t["AUC"].idxmax(), "preds"]})
which = pd.DataFrame(rows).set_index(["volume", "n"])
display(which)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
for ax, n in zip(axes, [2, 4]):
    for vol in VOLUMES:
        t = asked[(asked["volume"] == vol) & (asked["n"] == n)]
        ax.scatter(t["mean member AUC"], t["AUC"], s=36, color=COLOR[vol], alpha=0.75, edgecolor="white", linewidth=0.6, label=vol)
    ax.set_title(f"combinations of {n}"); ax.set_xlabel("mean AUC of the members, one by one")
    ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True)
axes[0].set_ylabel("AUC of the map"); axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "members_vs_map.png", dpi=110)
plt.show()

for vol in VOLUMES:
    t = asked[asked["volume"] == vol]
    best2, med4 = t.loc[t["n"] == 2, "AUC"].max(), t.loc[t["n"] == 4, "AUC"].median()
    share = 100 * (t.loc[t["n"] == 4, "AUC"] < best2).mean()
    print(f"{vol}: the best pair (AUC {best2:.3f}) beats {share:.0f}% of the combinations of 4 (median {med4:.3f})")

# %% [markdown]
# **Reading this.** Better members give better maps, but only in part: at similar member quality, the map
# AUC still varies, so how well the predictions complement each other matters too. At size 2 the choice of
# predictions matters a lot; the best pair does as well as many combinations of 4. At size 8 it hardly
# matters.
#
# ## 7. Conclusions
#
# 1. **Yes, the tissue-fraction map improves with the number of predictions**, in both volumes. Spearman
#    with `n` is about 0.67 for AUC and -0.49 for Brier, and it does not hang on any single prediction.
# 2. **The gain levels off quickly.** 4 predictions reach 88-90% of the AUC gain from 1 to max; going from 8
#    to max adds almost nothing.
# 3. **More predictions do not help if the map is cut at one half.** That mask has no correlation with `n`.
#    The cut has to be low because the predictions mostly miss tissue.
# 4. **More predictions also make the result safer**: the spread between combinations shrinks strongly from
#    2 to 4. From 8 on it is small partly because the combinations share most of their members.
#
# **Limits.** There are only two volumes with GT and they look different from some of the other 18 (see
# Max's notebook), so this may not carry over to all of them. The combinations share the same 9 predictions and are
# not independent. Many predictions are strict subsets of the GT, which suggests they were derived from it;
# AUC near 1 may therefore be optimistic compared with real model outputs. The GT itself has visible
# artefacts.
#
# **Files written** to `results/sam/tissue_fraction_vs_n/` (not in git): the figures above and
# `scores_all_combinations.csv`, with one row per combination for every size from 1 to 9.
