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
# # What a vesicle looks like in its own tomogram (T019)
#
# The cryo-ET scores so far (T010) use constants fixed for every tomogram: an accepted radius range, a ring
# strength cutoff. T019 asks the tomogram itself. Each tomogram holds dozens of vesicles whose dark wall the image
# shows clearly, and these set what a vesicle wall looks like *there*. A predicted object unlike them is flagged.
#
# Two anchors, both from one tomogram, never from the other predictions and never from the ground truth (GT):
# - **the image**: the strong dark rings found by the ring search of `cryoet_wall` (strength 1.2 or more). Their
#   profile across the wall is the typical wall of the tomogram. No label is involved.
# - **the prediction's own objects**, for what the image cannot set: how thick and how round this label draws a
#   vesicle.
#
# Each predicted object then gets two distances (details in `src/hack/features/cryoet_population.py`):
# - `d_image`: is there a typical vesicle wall near this object? The best match within 4 voxels and 2 voxels of
#   radius of the object's circles. High means the image shows no clear typical wall there.
# - `d_label`: does the label sit like a typical label on that wall? The largest of five robust z-scores: offset
#   from the best image circle, radius, circle-fit residual, share of slices that fit a circle, and label profile
#   across the wall.
#
# and one of three classes, which is what a reviewer would read:
# - **wrong**: no slice fits a circle, or the label is off a wall the image shows clearly;
# - **hard to see**: the image shows no clear typical wall near the object; the label may well be right;
# - **typical**: neither.
#
# Before running it:
#
#     uv run python scripts/cryoet_population.py               # all 47 tomograms, about 3 min on 12 cores
#     uv run python scripts/cryoet_population_damage_test.py   # section 5, about 15 min
#     uv run python scripts/evaluate.py --features <RESULTS_DIR>/max/population/population_features.parquet   # section 6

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
from IPython.display import display
from scipy.stats import spearmanr

from hack.common import paths
from hack.common.roi import gt_rois, load_roi
from hack.features import cryoet_population as P
from hack.features.cryoet_wall import OFFSETS, normalise, objects

OUT = paths.results("population")
GT = set(gt_rois("cryoet"))
obj = pd.read_parquet(OUT / "objects.parquet")
summary = pd.read_csv(OUT / "population_summary.csv")
refs = pd.read_parquet(OUT / "references.parquet")
print(f"{len(obj)} objects, {len(summary)} predictions, {len(refs)} tomograms")
print(obj["class"].value_counts().to_string())

# %% [markdown]
# ## 1. The typical wall of each tomogram
#
# One line per tomogram: the normalised image along rays crossing the wall of its strong rings, averaged around the
# ring and over the rings (median). Offset 0 is the ring radius; negative values are inside the vesicle. Negative
# image values are darker than the surroundings. One tomogram (CryoET046) has only 9 strong rings, below the
# minimum of 10, so it has no typical wall and its features are NaN.

# %%
ok = refs.dropna(subset=["cut_image"])
prof = np.stack(ok["profile"].to_numpy())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(OFFSETS, prof.T, color="0.4", lw=0.6, alpha=0.6)
ax[0].plot(OFFSETS, np.median(prof, 0), color="k", lw=2, label="median over tomograms")
ax[0].axvline(0, color="r", lw=0.8, ls=":")
ax[0].set(xlabel="offset from the ring radius (voxels)", ylabel="normalised image", title="typical wall, 46 tomograms")
ax[0].legend()
ax[1].hist(ok["n_ref_rings"], bins=20, color="0.5")
ax[1].set(xlabel="strong rings per tomogram", ylabel="tomograms", title="size of the image anchor")
plt.tight_layout()
plt.show()
print(f"image cut (median + 3 MAD of the rings' own distances): {ok['cut_image'].describe().round(2).to_dict()}")

# %% [markdown]
# The wall is the same dark dip at the ring radius in every tomogram, about 1.2 local standard deviations deep,
# with a lighter band just outside. What changes between tomograms is mainly the noise, so the cut on `d_image`
# changes too (1.2 to 2.5): a noisy tomogram accepts a wider range of walls as typical.

# %% [markdown]
# ## 2. Two distances per object
#
# Each dot is one predicted object of the tomograms without GT, coloured by class. The vertical line is the median
# image cut, the horizontal line the fixed label cut (3). Objects with no fitted circle are `wrong` whatever their
# distances; they are drawn at the top.

# %%
nogt = obj[~obj["volume"].isin(GT) & (obj["class"] != "unknown")]
colours = {"typical": "0.6", "wrong": "#d62728", "hard_to_see": "#1f77b4"}
fig, ax = plt.subplots(figsize=(6, 5))
for c, g in nogt.groupby("class"):
    y = g["d_label"].fillna(12).clip(upper=12)
    ax.scatter(g["d_image"], y, s=3, alpha=0.3, color=colours[c], label=f"{c} ({len(g)})")
ax.axvline(ok["cut_image"].median(), color="k", lw=0.8)
ax.axhline(P.CUT_LABEL, color="k", lw=0.8)
ax.set(xlabel="d_image (no clear wall near the object ->)", ylabel="d_label (label off its wall ->), clipped at 12")
ax.legend(markerscale=4)
plt.show()
display(nogt.groupby("class")["reason"].value_counts(normalize=True).round(2).unstack(0))

# %% [markdown]
# `wrong` comes mostly from objects that are not ring-shaped (no slice or few slices fit a circle), then from labels
# off the image circle. `hard_to_see` objects are often partial arcs: the caps of vesicles at the top and bottom of
# the volume, where the missing wedge blurs the wall.

# %% [markdown]
# ## 3. What the classes look like
#
# Eight random objects per class from the tomograms without GT, on the slice through their middle. Red: the object;
# cyan: the other objects of the same prediction. Title: tomogram, prediction, the part of `d_label` that is
# largest, and both distances.

# %%
def gallery(table: pd.DataFrame, n: int = 8, seed: int = 1, h: int = 40) -> None:
    classes = ["typical", "wrong", "hard_to_see"]
    fig, axes = plt.subplots(len(classes), n, figsize=(2.5 * n, 3.2 * len(classes)))
    cache: dict = {}
    for i, c in enumerate(classes):
        for j, r in enumerate(table[table["class"] == c].sample(n, random_state=seed).itertuples()):
            if r.volume not in cache:
                cache.clear()
                roi = load_roi("cryoet", r.volume)
                cache[r.volume] = (roi, normalise(roi.image()))
            roi, z = cache[r.volume]
            lab = objects(roi.prediction(r.pred_id))
            k, y, x = int(round(r.z)), int(r.y), int(r.x)
            ys, xs = slice(max(y - h, 0), y + h), slice(max(x - h, 0), x + h)
            a = axes[i, j]
            a.imshow(z[k, ys, xs], cmap="gray", vmin=-2.5, vmax=2.5)
            a.contour(lab[k, ys, xs] == r.object, levels=[0.5], colors="r", linewidths=0.8)
            a.contour((lab[k, ys, xs] > 0) & (lab[k, ys, xs] != r.object), levels=[0.5], colors="c", linewidths=0.5)
            a.set_title(f"{c}\n{r.volume[-3:]} p{r.pred_id} {r.reason}\nd_image {r.d_image:.1f}, d_label {r.d_label:.1f}",
                        fontsize=8)
            a.axis("off")
    plt.tight_layout()
    plt.show()


gallery(nogt)

# %% [markdown]
# By eye: `typical` objects are clean rings on a dark wall. `wrong` objects are blobs with no ring, curves along the
# edge of the volume, double rings and two touching vesicles drawn as one (a merge). `hard_to_see` objects are
# mostly partial arcs on a faint wall. One borderline case: a real but large vesicle with a thick label is flagged
# on `radius` right at the cut, so a large vesicle can look "wrong" (the same caveat as T027's `oversized_share`).

# %% [markdown]
# ## 4. Per prediction: is it just size?
#
# A prediction's feature is the share of its objects in each class (lower is better). The plan of 2026-12-16 asks
# that a feature is not just a measure of size. Here: Spearman rho, within each tomogram without GT, between each
# share and the size of the prediction, its number of objects, and the four wall features of T010 (higher is better
# for those). Median over the tomograms.

# %%
# sam's full run of scripts/cryoet_features.py, in the shared results folder next to the shared data
wall = pd.read_parquet(Path(os.environ["DATA_DIR"]).parent / "results" / "sam" / "global_score" / "cryoet_features.parquet")
d = summary.merge(wall, on=["dataset", "volume", "pred_id"])
d = d[~d["volume"].isin(GT)].dropna(subset=["atypical_share"])
others = ["size", "n_objects", "precision", "completeness", "thickness", "vesicle_recall"]
rho = pd.DataFrame({f: {c: d.groupby("volume").apply(lambda g: spearmanr(g[f], g[c]).statistic,
                                                     include_groups=False).median() for c in others}
                    for f in P.FEATURES})
display(rho.T.round(2))

# %% [markdown]
# This is the warning of T019. Within a tomogram, the bigger a prediction, the larger its share of atypical
# objects (rho about 0.8), and the share also rises with `vesicle_recall` and `completeness`. A prediction that
# labels more of the faint vesicles collects more objects the image does not show clearly, and some of them fail
# the label checks too. "Wrong" and "hard to see" are not fully separated: `wrong_share` still carries part of it.
# It agrees well with `precision` (rho about -0.8): both say the label lies off the dark wall.

# %% [markdown]
# ## 5. Damage test
#
# Two random predictions of each tomogram without GT, damaged with each cryo-ET damage of
# `hack.common.damage.KINDS` and a shift. The typical wall does not change (it comes from the image). Pass rule,
# fixed before the run: at the strong level, `atypical_share` rises in at least 80 % of the copies for `dilate`,
# `erode`, `merge_vesicles`, `add`, `speckle` and `shift`. `miss` and `remove_vesicle` are not expected to pass.

# %%
import sys  # noqa: E402

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
from cryoet_population_damage_test import summarise  # noqa: E402

dmg = pd.read_parquet(OUT / "damage_test.parquet")
display(summarise(dmg).round(2))

# %% [markdown]
# Three of the six expected damages pass, three fail:
# - **pass**: `add` (100 % of strong copies), `shift` (94 %), `dilate` (91 %). Added blobs are not rings; a shifted
#   label sits off the wall the image shows; a dilated label is thicker and its arcs merge.
# - **fail, `erode`** (5 %, the share even falls): eroded labels break into pieces under 500 voxels, which are no
#   longer objects (a third of the objects disappear), and the odd ones go first. The feature sees fewer, cleaner
#   objects. `thickness` of T010 is the feature for this.
# - **fail, `merge_vesicles`** (67 %): one to four merged pairs among about 70 objects move the share by about 0.01,
#   so a small change in the other objects hides it. A share is the wrong summary for a rare, local error; the
#   per-object flag is the useful part (in section 3, two touching rings drawn as one are flagged `wrong`).
# - **fail, `speckle`** (52 %): specks are under 500 voxels, so they never become objects. Seen by T009's fragment
#   counts instead.
# - `miss` and `remove_vesicle` are not caught, as stated before the run.

# %% [markdown]
# ## 6. Last check against the GT, run once
#
# `scripts/evaluate.py` on the five GT tomograms: Spearman rho and top-1 by Dice and by object F1. Nothing is tuned
# after this.

# %%
ev = pd.read_csv(paths.results("eval", "eval_population_features.csv"))
display(ev.pivot_table(index=["metric", "method"], columns="volume", values="rho").round(2))
display(ev.groupby(["metric", "method"]).agg(mean_rho=("rho", "mean"), top1=("top1", "sum")).round(2))

# %% [markdown]
# As a ranking, the shares are close to nothing: `wrong_share` has mean rho 0.06 by Dice and 0.21 by object F1,
# with the top pick right in 1 and 0 of 5 tomograms. The size link of section 4 probably explains part of it: the
# GT tomograms' predictions include subsets of the GT, and a prediction with fewer objects looks cleaner to this
# feature.
#
# ## 7. What T019 gives
#
# - **No-go as a term of the score.** It passes half the damage test and ranks no better than chance on the GT
#   tomograms. It does not go into the copies (T031) or the combiner (T033).
# - **Go as a review list.** The image anchor is stable (the same wall in all 46 tomograms), and the per-object
#   classes read right by eye. `objects.parquet` gives, per prediction, the objects to look at and why: `wrong`
#   first (not a ring, or off a clear wall, with the reason), `hard_to_see` after (no clear wall: the label may be
#   right). That is the "which region inside it" level of T037, and objects for the 3D error maps of T035.
# - **The lesson for the write-up.** A population of objects learned from the image tells which object is odd,
#   not which prediction is better: a prediction that finds more faint vesicles collects more odd objects. "Wrong"
#   and "hard to see" can be told apart only when the image shows a clear wall; where it does not, nothing in one
#   tomogram can decide.
