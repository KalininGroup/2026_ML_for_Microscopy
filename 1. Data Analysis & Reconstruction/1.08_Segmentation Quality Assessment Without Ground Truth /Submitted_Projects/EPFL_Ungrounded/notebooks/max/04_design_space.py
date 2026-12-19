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
# # Design space for subject 1.8: signals, measures, outputs and risks
#
# This notebook is a working document for the max/sam discussion before we choose tasks. It does not
# propose a method. It lays out:
#
# 1. **What we must deliver** and how each piece will be produced (a pipeline diagram).
# 2. **The three kinds of evidence** we can use without ground truth, and what the first-look notebooks
#    already tell us about each one on each dataset (a design-space grid).
# 3. **Two caveats checked on the data**: the 3D predictions look like synthetic damage of the ground
#    truth, and agreement between predictions separates good from bad but does not rank within the good
#    ones.
# 4. **How little ground truth we have**, which limits how we can validate anything.
# 5. **Reference tables**: candidate measures, outputs and how each is evaluated, and a risk register.
#
# The candidate tasks built on this are in `notebooks/max/candidate_tasks.md`.
#
# Sources for the numbers quoted here: `docs/SUBJECTS.md` ("First-look notebooks") and notebooks
# `01`-`03` in this folder. Section 3 recomputes its numbers from the data.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import spearmanr

from hack.common import io, paths

# Colours: one accent hue (blue) for data, greys for structure, dark text everywhere.
INK, INK2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold",
})

# %% [markdown]
# ## 1. What we must deliver, and how
#
# The brief asks for four things: an automated **quality assessment** without ground truth, a **ranking
# of all predictions for each tomogram**, **quality metrics and/or spatial maps** of likely errors, and a
# **strategy for prioritising expert review**. FIB-SEM adds a held-out set of 169 images on which the
# organisers will test whether we pick the proofread label.
#
# The diagram reads left to right. Everything in the top row runs without ground truth. The ground truth
# we have (bottom row) is used **only to evaluate** the outputs, never to produce them. The labels E1-E4
# refer to the evaluation measures in section 5.

# %%
def box(ax, x, y, w, h, text, fill="#f4f4f4", edge=GRID, dashed=False, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill,
                                ec=edge, lw=1.2, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b, dashed=False, color=INK2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.2, color=color,
                                 ls="--" if dashed else "-", shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(14, 6.2))
ax.set_xlim(0, 14)
ax.set_ylim(0, 6.2)
ax.axis("off")
ACC = "#dbe9fb"  # light step of the accent hue, for the signal boxes

# inputs
box(ax, 0.1, 4.3, 1.9, 0.8, "Image\n(2D or 3D)")
box(ax, 0.1, 3.1, 1.9, 0.8, "N predictions\n(4, 8 or 10)")
# signal families
fam = [("1. Agreement between\npredictions", 4.75), ("2. Does the label\nmatch the image?", 3.55),
       ("3. Shape and structure\nprior (label only)", 2.35)]
for t, y in fam:
    box(ax, 2.7, y, 2.4, 0.85, t, fill=ACC, bold=True)
for t, y in fam:
    for yi in (4.7, 3.5):
        arrow(ax, (2.0, yi), (2.7, y + 0.42))
# maps and scores
box(ax, 5.8, 3.3, 2.2, 1.5, "Error maps\nper voxel / per object\n(where is it wrong?)")
for _, y in fam:
    arrow(ax, (5.1, y + 0.42), (5.8, 4.05))
box(ax, 8.7, 4.3, 2.2, 0.9, "Score per prediction\n(one number)")
box(ax, 8.7, 2.9, 2.2, 0.9, "Ranking per volume\n(1 = best)")
arrow(ax, (8.0, 4.3), (8.7, 4.75))
arrow(ax, (9.8, 4.3), (9.8, 3.8))
box(ax, 11.6, 3.3, 2.3, 1.5, "Review priority\nwhich volumes first,\nthen which regions")
arrow(ax, (10.9, 4.75), (11.6, 4.3))
arrow(ax, (8.0, 3.6), (11.6, 3.6))
# FIB-SEM pick
box(ax, 8.7, 1.7, 2.2, 0.8, "FIB-SEM: pick the\nproofread label")
arrow(ax, (9.8, 2.9), (9.8, 2.5))
# evaluation row
box(ax, 0.1, 0.2, 4.0, 0.9, "Ground truth we have: 5 cryo-ET, 2 placenta,\nFIB-SEM key (169 images)", dashed=True)
box(ax, 5.8, 0.2, 8.1, 0.9, "Evaluation only (section 5.2)\nE1 score vs Dice per volume  |  E2 top-1 pick  |  "
    "E3 error-map precision  |  E4 review curve", dashed=True)
arrow(ax, (4.1, 0.65), (5.8, 0.65), dashed=True)
for x in (6.9, 9.8, 12.75):
    arrow(ax, (x, 1.1), (x, 1.65 if x == 9.8 else 3.3), dashed=True, color=GREY)
ax.text(0.1, 6.0, "Top: runs without ground truth.   Bottom (dashed): evaluation with the ground truth we have.",
        fontsize=10, color=INK2)
plt.show()

# %% [markdown]
# ## 2. The design space: three kinds of evidence on three datasets
#
# Each cell says what we already know about one kind of evidence on one dataset. The fill shows how far
# we got: **works** (a clear signal on the ground truth we have), **partial** (some signal, or it works only
# in part), **untested** (an idea, not yet measured). The word is written in each cell, so the colour is
# only a reminder.
#
# - **Agreement** compares the predictions with each other (consensus, vote, disagreement map).
# - **Label vs image** checks whether a label boundary sits on a real edge, and whether the regions it
#   separates look different (intensity, texture).
# - **Shape and structure prior** checks the label alone against what the object should look like: a
#   vesicle shell, a connected villous tree, the layer order of a lamella, the number of small fragments.

# %%
STATE_FILL = {"works": "#9cc4f2", "partial": "#d6e6fa", "untested": "#f2f2f2"}
grid = {
    ("FIB-SEM", "Agreement"): ("partial", "Slot closest to the pixel-wise\nmajority = proofread 36%\n(chance 25%)"),
    ("FIB-SEM", "Label vs image"): ("untested", "Edge alignment on class\nboundaries; class appearance"),
    ("FIB-SEM", "Shape / structure"): ("partial", "Small fragments rule out\nmodel_2/3, not model_1;\nlayer order untested"),
    ("Cryo-ET", "Agreement"): ("partial", "Top 4 by agreement = the 4 with\nDice > 0.85 (5/5 volumes);\nunreliable order within them"),
    ("Cryo-ET", "Label vs image"): ("untested", "Dark membrane under the ring?\nEdge evidence in XY"),
    ("Cryo-ET", "Shape / structure"): ("untested", "Shell model: rings ~29 px wide,\n16 slices, 4-5 vox thick;\nsearch image for missed rings"),
    ("Placenta", "Agreement"): ("works", "Vote of >= 2 of 9: Dice 0.989 /\n0.996; mean agreement\nrho 0.67 vs Dice"),
    ("Placenta", "Label vs image"): ("works", "Texture in predicted\nbackground: rho -0.83 / -0.55"),
    ("Placenta", "Shape / structure"): ("partial", "Tissue fraction rho 0.95 / 0.75;\nconnectivity and fragments\nuntested"),
}
rows, cols = ["FIB-SEM", "Cryo-ET", "Placenta"], ["Agreement", "Label vs image", "Shape / structure"]
fig, ax = plt.subplots(figsize=(13, 5.6))
ax.set_xlim(0, 3)
ax.set_ylim(0, 3)
ax.invert_yaxis()
ax.axis("off")
for i, r in enumerate(rows):
    for j, c in enumerate(cols):
        state, text = grid[(r, c)]
        ax.add_patch(FancyBboxPatch((j + 0.03, i + 0.04), 0.94, 0.92, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=STATE_FILL[state], ec=SURF, lw=2))
        ax.text(j + 0.08, i + 0.16, state.upper(), fontsize=9, fontweight="bold", color=INK, va="center")
        ax.text(j + 0.5, i + 0.56, text, fontsize=9.5, ha="center", va="center", color=INK)
for j, c in enumerate(cols):
    ax.text(j + 0.5, -0.08, c, ha="center", va="bottom", fontsize=11, fontweight="bold")
for i, r in enumerate(rows):
    ax.text(-0.04, i + 0.5, r, ha="right", va="center", fontsize=11, fontweight="bold")
plt.show()

# %% [markdown]
# **How to read it.** The empty cells are where the new work is. Agreement is the only family tested on all
# three datasets, and it is weakest exactly where the predictions come from real models (FIB-SEM).
# Placenta already has a working image signal (texture). Cryo-ET has nothing beyond agreement yet, which is
# where the shell model would go. The layer-order rule for FIB-SEM has not been tried.

# %% [markdown]
# ## 3. Two caveats, checked on the data
#
# For every 3D volume with ground truth (5 cryo-ET, 2 placenta) we compare each prediction with the ground
# truth. Exact duplicate prediction files are removed first (placenta has duplicate pairs).
#
# - **Precision**: share of the prediction's foreground that is also foreground in the ground truth.
#   Precision = 1 means the prediction only **misses** voxels: it is a subset of the ground truth.
# - **Recall**: share of the ground-truth foreground that the prediction covers. Recall = 1 means the
#   prediction only **adds** voxels: it is a superset.
# - **Dice**: overlap with the ground truth (foreground class), what we want to predict without ground truth.
# - **Agreement**: mean Dice of the prediction with the other predictions of the same volume. Needs no
#   ground truth.
#
# The first run reads every volume (a few minutes, placenta masks decompress to 134 MB each). The table is
# then cached under `results/<user>/design_space/`.

# %%
CACHE = paths.results("design_space", "pred_vs_gt.parquet")


def dedup(pred_paths):
    """Keep the first file of each group of byte-identical predictions."""
    drop = {p for group in io.find_duplicates(pred_paths) for p in group[1:]}
    return [p for p in pred_paths if p not in drop]


def compare(dataset, volume, gt_path, pred_paths):
    gt = np.asarray(io.read_tiff(gt_path)) > 0
    preds = {io.pred_id(p): np.asarray(io.read_tiff(p)) > 0 for p in pred_paths}
    names, n_gt = list(preds), int(gt.sum())
    size = {n: int(m.sum()) for n, m in preds.items()}
    pair = np.eye(len(names))
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            inter = int(np.count_nonzero(preds[a] & preds[b]))
            pair[i, j] = pair[j, i] = 2 * inter / max(size[a] + size[b], 1)
    rows = []
    for i, n in enumerate(names):
        tp = int(np.count_nonzero(preds[n] & gt))
        rows.append({"dataset": dataset, "volume": volume, "pred_id": n,
                     "precision": tp / max(size[n], 1), "recall": tp / max(n_gt, 1),
                     "dice": 2 * tp / max(size[n] + n_gt, 1),
                     "agreement": (pair[i].sum() - 1) / (len(names) - 1)})
    return rows


if CACHE.exists():
    tab = pd.read_parquet(CACHE)
else:
    rows = []
    c_root = paths.cryoet_root()
    c_preds = io.group_predictions(c_root / "segmentations")
    for gt_path in sorted((c_root / "sample_groundtruth").glob("*_gt.tif*")):
        vol = gt_path.name.split("_gt")[0]
        rows += compare("cryo-ET", vol, gt_path, dedup(c_preds[vol]))
    p_root = paths.placenta_root()
    p_preds = io.group_predictions(p_root / "segmentations")
    for gt_path in sorted((p_root / "sample_groundtruth").glob("*_gt.tif*")):
        vol = gt_path.name.split("_gt")[0]
        rows += compare("placenta", vol, gt_path, dedup(p_preds[vol]))
    tab = pd.DataFrame(rows)
    tab.to_parquet(CACHE)

EPS = 1e-3
tab["kind"] = np.select(
    [(tab.precision >= 1 - EPS) & (tab.recall >= 1 - EPS), tab.precision >= 1 - EPS, tab.recall >= 1 - EPS],
    ["equal to GT", "subset (only misses)", "superset (only adds)"], default="mixed errors")
print(tab.groupby(["dataset", "kind"]).size().unstack(fill_value=0))

# %% [markdown]
# ### Caveat A: most 3D predictions only miss or only add
#
# A real segmentation model makes both kinds of error at once: it misses some of the object and adds some
# false foreground. Points of such a prediction would sit inside the square, away from both edges. Below,
# most points sit **on the right edge** (precision = 1, only misses) or **on the top edge** (recall = 1,
# only adds): 30 of 40 on cryo-ET, 12 of 18 on placenta, and the 6 other placenta predictions are close
# to the right edge. The 10 "mixed" cryo-ET predictions are the speckled ones (two per tomogram). The axes
# start at 0.5 because no prediction is below it.

# %%
KIND_STYLE = {"subset (only misses)": (BLUE, "o"), "superset (only adds)": (ORANGE, "s"),
              "mixed errors": (AQUA, "D"), "equal to GT": (GREY, "^")}
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True)
for ax, ds in zip(axes, ["cryo-ET", "placenta"]):
    sub = tab[tab.dataset == ds]
    for kind, (col, mk) in KIND_STYLE.items():
        s = sub[sub.kind == kind]
        if len(s):
            ax.scatter(s.precision, s.recall, s=70, c=col, marker=mk, edgecolors=SURF, linewidths=1.5,
                       label=f"{kind}: {len(s)}", zorder=3)
    ax.axvline(1, color=INK2, lw=0.8, ls=":")
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    ax.set_title(f"{ds}: {len(sub)} unique predictions, {sub.volume.nunique()} GT volumes")
    ax.set_xlabel("precision (1 = only misses)")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
axes[0].set_ylabel("recall (1 = only adds)")
axes[0].set_xlim(0.5, 1.03)  # zoomed: every prediction has precision and recall above 0.5
axes[0].set_ylim(0.5, 1.03)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Why it matters.** If each prediction is the ground truth with one kind of damage, a vote between
# predictions cancels the damage and recovers the ground truth almost exactly. That is why agreement looks
# so good on placenta. Real models fail **together** where the image is hard; a vote cannot see an error
# that every prediction shares. So agreement should be our baseline, not our method, and the other two
# families are what should carry over to real model outputs. A stress test that damages the ground truth in
# realistic ways (one region missed by every prediction) would show whether our signals catch what
# agreement cannot. This is also question 1 for the organisers: how were the 3D predictions made?

# %% [markdown]
# ### Caveat B: agreement separates good from bad, but does not reliably rank the good ones
#
# One panel per ground-truth volume. Each point is one prediction. If agreement ranked predictions
# perfectly, the points would rise steadily from left to right. Spearman's rho is in each title.

# %%
vols = tab[["dataset", "volume"]].drop_duplicates().values.tolist()
fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
for ax, (ds, vol) in zip(axes.ravel(), vols):
    s = tab[(tab.dataset == ds) & (tab.volume == vol)]
    rho = spearmanr(s.agreement, s.dice).statistic
    ax.scatter(s.agreement, s.dice, s=60, c=BLUE, edgecolors=SURF, linewidths=1.5, zorder=3)
    ax.set_title(f"{ds} {vol}  (rho {rho:.2f}, n {len(s)})", fontsize=10)
    ax.set_xlabel("agreement (no GT needed)")
    ax.set_ylabel("Dice vs GT")
axes.ravel()[-1].axis("off")
plt.tight_layout()
plt.show()

good = tab[tab.dice > 0.85]
within = good.groupby(["dataset", "volume"]).apply(
    lambda s: pd.Series({"n": len(s), "rho": spearmanr(s.agreement, s.dice).statistic if len(s) > 2 else np.nan,
                         "top_pick_is_best": s.loc[s.agreement.idxmax(), "dice"] == s.dice.max()}),
    include_groups=False)
print("Only predictions with Dice > 0.85, per volume:")
print(within.round(2).to_string())

# %% [markdown]
# **What we see.** On cryo-ET, agreement splits each tomogram into two clouds (Dice about 0.80-0.83 and
# 0.86-0.90) and the overall rho is high (0.62 to 0.95). Inside the good cloud the order is unreliable:
# rho runs from -0.6 to 1.0 across the five tomograms, on only 4 points each, and the most-agreeing
# prediction is the best one in only 2 of the 5 (table above). On placenta there is no clean split, the
# overall rho is 0.67 in both volumes, and the most-agreeing prediction is not the best in either.
#
# **Why it matters.** A ranking "of all predictions" (the brief's wording) needs a signal that sees
# differences of a few hundredths of Dice: boundary placement against the image, or object-level shape
# errors. It also tells us how to report: per volume, and separately for "good vs bad" and "best among the
# good". With 4 points per volume, a single rho means little; we should report all volumes, not a mean.

# %% [markdown]
# ## 4. How much ground truth we have
#
# This bounds every validation we can run. FIB-SEM looks rich (169 images with the key), but 131 of them
# fall into 36 groups of repeat exposures of the same lamella, so there are only about 74 independent
# lamellae (36 groups plus 38 single images). Cross-validation on FIB-SEM must keep each group in one
# fold. On placenta, the ground truth is itself a deep-learning segmentation corrected by hand
# (BioImage Archive S-BIAD4303), so it is a reference, not truth.

# %%
budget = pd.DataFrame({
    "dataset": ["FIB-SEM", "Cryo-ET", "Placenta"],
    "total": [169, 47, 20],
    "with_gt": [169, 5, 2],
    "note": ["key for all 169 images, about 74 independent lamellae",
             "5 of 47 tomograms", "2 of 20 volumes (GT = corrected model output)"],
})
fig, ax = plt.subplots(figsize=(11, 2.8))
y = np.arange(len(budget))[::-1]
ax.barh(y, budget.total, color="#e6e6e6", height=0.55, label="total")
ax.barh(y, budget.with_gt, color=BLUE, height=0.55, label="with ground truth")
for yi, (_, r) in zip(y, budget.iterrows()):
    ax.text(r.total + 3, yi, r.note, va="center", fontsize=9.5, color=INK)
ax.set_yticks(y, budget.dataset)
ax.set_xlabel("number of images or volumes")
ax.set_xlim(0, 260)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", frameon=False, ncol=2)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Reference tables
#
# ### 5.1 Candidate measures (no ground truth needed)
# Level: where the measure lives. A voxel- or object-level measure gives an error map directly; a
# prediction-level measure gives a score.
#
# | id | measure | family | datasets | level | uses image | status |
# |---|---|---|---|---|---|---|
# | M1 | Agreement: mean Dice with the other predictions | agreement | all | prediction | no | tested |
# | M2 | Dice to a consensus reference (majority vote, low-threshold vote, STAPLE) | agreement | all | prediction | no | tested (vote) |
# | M3 | Voxel disagreement between predictions (vote fraction or entropy) | agreement | all | voxel | no | idea |
# | M4 | Edge evidence: image gradient on the label boundary vs a few voxels either side | label vs image | all | boundary voxel | yes | idea |
# | M5 | Region contrast: intensity and texture inside vs outside the label | label vs image | placenta, FIB-SEM | prediction | yes | tested on placenta |
# | M6 | Class appearance: does each FIB-SEM class look like that class elsewhere in the image | label vs image | FIB-SEM | region | yes | idea |
# | M7 | Shell fit: fit an open spherical shell (centre, radius, thickness, missing wedge) to each object; residual and plausible parameters | prior | cryo-ET | object | no | idea |
# | M8 | Missed objects: search the image for vesicle-like rings with the same shell model, count those a prediction misses | prior + image | cryo-ET | object | yes | idea |
# | M9 | Fragments and connectivity: small components, number of components, holes | prior | all | object / prediction | no | tested on FIB-SEM |
# | M10 | Layer order: allowed neighbours between classes (GIS at the front of the lamella, cracks inside it, vacuum outside) | prior | FIB-SEM | region | no | idea |
# | M11 | Label statistics: foreground fraction | prior | placenta | prediction | no | tested, may be a dataset artefact |
# | M12 | Combined score: rank average or hand-set weights of the above; a small classifier for FIB-SEM | all | all | prediction | - | idea |
#
# ### 5.2 Outputs and how each is evaluated
# Evaluation uses the ground truth we have, always reported **per volume** (pooling volumes mixes very
# different Dice ranges).
#
# | brief asks for | our output | file (CONTRACTS.md) | evaluated by |
# |---|---|---|---|
# | quality assessment without GT | score per prediction | `scores.parquet` | **E1**: Spearman rho between score and Dice to GT, per volume |
# | ranking per tomogram | `rank` column | `scores.parquet` | **E1**, and **E2**: is the top-ranked prediction the best one; Dice lost if not |
# | quality metrics / spatial maps | error map per prediction, float, 0 = confident | `results/<user>/errormaps/*.tif` | **E3**: average precision of the map against true error voxels (prediction XOR GT) |
# | strategy for prioritising review | volumes ranked by expected error, then regions within each | new file, needs a CONTRACTS.md entry | **E4**: share of true error voxels found against share of voxels reviewed |
# | FIB-SEM held-out test | one picked slot per image | to agree | **E2** on our 169 images, folds grouped by lamella |
#
# On placenta, tissue Dice is a weak target (a noise-blob prediction scores 0.89). Report the mean of the
# tissue and background Dice as well.
#
# ### 5.3 Risk register
#
# | id | risk | evidence | effect | mitigation |
# |---|---|---|---|---|
# | R1 | 3D predictions are synthetic damage of the GT | section 3, caveat A | agreement looks better than it would on real models | treat agreement as the baseline; stress test with realistic damage; ask the organisers |
# | R2 | Very little GT (5 + 2 volumes, about 74 lamellae) | section 4 | noisy validation, easy to overfit weights | set weights by hand; leave one volume out; report per volume |
# | R3 | Placenta GT is corrected model output with visible errors | S-BIAD4303; first look | we partly measure agreement with another model | inspect where GT and consensus disagree; report background Dice too |
# | R4 | FIB-SEM repeat exposures of the same lamella | 131 images in 36 groups | leakage in validation | group-wise folds; never match slots across exposures |
# | R5 | Volumes differ a lot (WL006/7/16; cryo-ET 25 to 135 slices) | first look | a method tuned on GT volumes may not transfer | show every method on volumes without GT; flag failures |
# | R6 | Missing wedge in cryo-ET | open rings, faint top and bottom | sphere models and Z edges mislead | open-shell model; edge evidence in XY first |
# | R7 | No cryo-ET voxel size | TIFF metadata | shape parameters only in voxels | keep everything in voxels; relative sizes |
# | R8 | Within-group ranking is hard | section 3, caveat B | ranking looks random among good predictions | report good-vs-bad and best-among-good separately |
# | R9 | Duplicate predictions | placenta duplicate pairs | inflated agreement | deduplicate before agreement (done here) |
# | R10 | Spreading over three datasets | 2 people, a short hackathon | nothing finished well | agree a focus and a minimum per dataset at the sync |
