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
# # Cryo-ET: wall profile of the vesicles (subject 1.8, prototype on CryoET024)
#
# **Question.** A vesicle wall is a dark ring with a lighter inside (lumen) and outside. Can the image tell us
# whether a prediction follows the wall, without ground truth (GT) and without the other predictions?
#
# **Method.** In each XY slice we fit a circle to each predicted vesicle and read the image along rays, from
# the lumen to the outside. This gives three numbers:
# - **precision**: how much of the label lies on dark wall;
# - **completeness**: how much of the dark wall along the fitted circles is labelled;
# - **thickness**: how much of the width of the dark line the label fills (section 4).
#
# The **score** is the harmonic mean of precision and completeness (the form of a Dice estimated from the image),
# multiplied by thickness. `score, no rule` leaves thickness out.
#
# **How we judge.** GT is used only to check the result. The method was designed on CryoET024; the other four
# GT tomograms are a check with nothing changed (section 5). The thickness rule was added later, after seeing all
# five tomograms, so for that rule none of them is a fresh test. It has no constant fitted to the GT.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import ndimage as ndi
from scipy.stats import spearmanr

from hack.common import io, paths

ROOT = paths.cryoet_root()
OUT = paths.results("wall_profile")
VOL = "CryoET024"
OTHERS = ["CryoET008", "CryoET020", "CryoET030", "CryoET042"]
MIN_SIZE = 500          # voxels; smaller objects are not treated as vesicles (same as max, 04d)
RADIUS = (7, 22)        # accepted circle radius in voxels (11 to 35 nm)
MAX_RESIDUAL = 2.5      # accepted spread of the label around its circle, in voxels
HALF_WALL = 2           # the wall is taken as the fitted radius +/- 2 voxels (5 voxels thick)
OFFSETS = np.arange(-10, 11)                            # positions along a ray, relative to the fitted radius
ANGLES = np.linspace(0, 2 * np.pi, 72, endpoint=False)  # one ray every 5 degrees
FINE = np.arange(-8, 8.01, 0.25)                        # finer steps, to measure thickness
INK, MUTED = "#191919", "#666666"
KINDS = {"cut arcs": ("#257de0", "o"), "extra voxels": ("#f47230", "s"),
         "ragged": ("#00b894", "^"), "thinned or lost": (MUTED, "X")}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10})


# %% [markdown]
# ## 1. Functions

# %%
def normalise(image, sigma=20):
    """Subtract the local mean and divide by the local spread, slice by slice. Negative = darker than around."""
    s = (0, sigma, sigma)
    mean = ndi.gaussian_filter(image, s)
    var = ndi.gaussian_filter(image ** 2, s) - mean ** 2
    return (image - mean) / np.sqrt(np.maximum(var, 1e-12))


def objects(mask):
    """Label the 26-connected components of MIN_SIZE voxels or more."""
    lab, n = ndi.label(mask, np.ones((3, 3, 3), bool))
    keep = np.bincount(lab.ravel(), minlength=n + 1) >= MIN_SIZE
    keep[0] = False
    new = np.zeros(n + 1, np.int32)
    new[keep] = np.arange(1, keep.sum() + 1)
    return new[lab]


def fit_circle(x, y):
    """Least-squares circle: centre x, centre y, radius, and the spread of the points around it."""
    cx, cy, c = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x ** 2 + y ** 2, rcond=None)[0]
    r = np.sqrt(max(c + cx ** 2 + cy ** 2, 0))
    return cx, cy, r, np.std(np.hypot(x - cx, y - cy) - r)


def fit_rings(lab):
    """One circle per object and slice. Returns the accepted ones and the share accepted."""
    rings, tried = [], 0
    for i, box in enumerate(ndi.find_objects(lab), 1):
        for k, plane in enumerate(lab[box] == i):
            y, x = np.nonzero(plane)
            if len(y) < 40:
                continue
            tried += 1
            cx, cy, r, residual = fit_circle(x + box[2].start, y + box[1].start)
            if RADIUS[0] < r < RADIUS[1] and residual < MAX_RESIDUAL:
                rings.append((i, box[0].start + k, cx, cy, r))
    return rings, len(rings) / max(tried, 1)


def label_thickness(z, lab, rings):
    """How much of the width of the dark line the label fills (0 to 1), and that width in voxels.

    The target width comes from the image: the width of the average wall profile at half its depth. A ray where the
    label is thinner than this lowers the result. A thicker label gains nothing: added voxels are for precision.
    """
    thickness, values = [], []
    for i, k, cx, cy, r in rings:
        rr = r + FINE[None]
        at = [cy + rr * np.sin(ANGLES)[:, None], cx + rr * np.cos(ANGLES)[:, None]]
        t = (ndi.map_coordinates(lab[k], at, order=0) == i).sum(1) * 0.25
        thickness.append(t[t > 0])
        values.append(ndi.map_coordinates(z[k], at, order=1, cval=np.nan)[t > 0])
    profile = np.nanmean(np.concatenate(values), axis=0)
    centre = profile.argmin()
    light = (profile[:centre].max() + profile[centre:].max()) / 2
    width = (profile[np.abs(FINE) < 6] < (profile[centre] + light) / 2).sum() * 0.25
    return np.minimum(np.concatenate(thickness), width).mean() / width, width


def analyse(z, mask):
    """Profiles and scores of one prediction. `z` is the normalised image; no GT, no other prediction."""
    lab = objects(mask)
    rings, fitted = fit_rings(lab)
    wall = np.zeros(mask.shape, bool)
    on_label, in_gap = [], []
    for i, k, cx, cy, r in rings:
        rr = r + OFFSETS[None]
        at = [cy + rr * np.sin(ANGLES)[:, None], cx + rr * np.cos(ANGLES)[:, None]]
        who = ndi.map_coordinates(lab[k], at, order=0)
        value = ndi.map_coordinates(z[k], at, order=1, cval=np.nan)
        other = (who > 0) & (who != i)
        value[other] = np.nan                           # ignore the walls of neighbouring vesicles
        labelled = (who[:, 6:15] == i).any(1)           # this ray crosses the label within 4 voxels of the circle
        on_label.append(value[labelled])
        in_gap.append(value[~labelled & ~other.any(1)])
        y0, x0 = max(int(cy - r - 4), 0), max(int(cx - r - 4), 0)
        yy, xx = np.ogrid[y0:min(int(cy + r + 5), z.shape[1]), x0:min(int(cx + r + 5), z.shape[2])]
        wall[k, y0:y0 + yy.shape[0], x0:x0 + xx.shape[1]] |= np.abs(np.hypot(yy - cy, xx - cx) - r) <= HALF_WALL
    profile = np.nanmean(np.concatenate(on_label), axis=0)
    gap = np.nanmean(np.concatenate(in_gap), axis=0)

    # Rescale the image so that the average wall centre is 1 and the average surroundings are 0. The values are not
    # clipped, so noise cancels in the sums (and a thin label on the darkest part can slightly exceed 1).
    dark = profile[9:12].mean()
    light = (profile[2:5].mean() + profile[16:19].mean()) / 2
    membrane = lambda where: float(((light - z[where]) / (light - dark)).sum())
    inside, missed = membrane(mask), max(membrane(wall & ~mask), 0)
    precision, complete = inside / mask.sum(), inside / (inside + missed)
    thickness, width = label_thickness(z, lab, rings)
    no_rule = 2 * precision * complete / (precision + complete)
    return {"contrast": light - dark, "fitted": fitted, "precision": precision, "completeness": complete,
            "thickness": thickness, "dark line width": width, "score, no rule": no_rule,
            "score": no_rule * thickness}, profile, gap


def where_missed(mask, gt, gt_objects, lost):
    """Share of the missed GT vesicle voxels by place: lost vesicles, rims next to the label, and the rest."""
    missed = (gt_objects > 0) & ~mask
    if not missed.any():
        return {}
    near = np.stack([ndi.distance_transform_edt(~s) <= 2.5 if s.any() else np.zeros(s.shape, bool) for s in mask])
    in_lost = lost[gt_objects]
    total = missed.sum()
    return {"missed: lost vesicles": (missed & in_lost).sum() / total,
            "missed: rims": (missed & ~in_lost & near).sum() / total,
            "missed: gaps": (missed & ~in_lost & ~near).sum() / total}


def object_f1(a, b):
    """Share of vesicles matched one to one with IoU > 0.5 (F1 over two labelled volumes)."""
    size_a, size_b = np.bincount(a.ravel()), np.bincount(b.ravel())
    both = (a > 0) & (b > 0)
    pair, count = np.unique(a[both].astype(np.int64) * len(size_b) + b[both], return_counts=True)
    union = size_a[pair // len(size_b)] + size_b[pair % len(size_b)] - count
    return 2 * (count / union > 0.5).sum() / (len(size_a) + len(size_b) - 2)


def load(path, dtype=bool):
    return np.array(io.read_tiff(path), dtype=dtype)


def run(vol):
    """Table with the GT and the predictions of one tomogram, plus the profiles and the normalised image."""
    z = normalise(load(ROOT / "image" / f"{vol}.tiff", np.float32))
    gt = load(ROOT / "sample_groundtruth" / f"{vol}_gt.tiff")
    gt_objects = objects(gt)
    gt_size = np.bincount(gt_objects.ravel())
    masks = {"GT": gt} | {f"{io.pred_id(p):03d}": load(p) for p in io.group_predictions(ROOT / "segmentations")[vol]}
    rows, profiles = [], {}
    for name, mask in masks.items():
        scores, *profiles[name] = analyse(z, mask)
        missed, extra = gt & ~mask, mask & ~gt
        row = {"volume": vol, "pred": name, **scores, "size": int(mask.sum()), "Dice": io.dice(mask, gt),
               "object F1": object_f1(objects(mask), gt_objects),
               "z missed": z[missed].mean() if missed.any() else np.nan,
               "z extra": z[extra].mean() if extra.any() else np.nan}
        # Kind of damage, from the GT. Used only to explain the results. Vesicles with less than 10 % of their
        # voxels left are lost. Predictions with cut arcs lose almost none; those with peeled rims lose several.
        covered = np.bincount(gt_objects[mask], minlength=len(gt_size)) / gt_size
        lost = covered < 0.1
        lost[0] = False
        row["lost vesicles"] = int(lost.sum())
        share_lost = gt_size[lost].sum() / max(missed.sum(), 1)
        row["kind"] = ("GT" if name == "GT" else "extra voxels" if not missed.any() else "ragged" if extra.any()
                       else "cut arcs" if share_lost < 0.03 else "thinned or lost")
        rows.append(row | where_missed(mask, gt, gt_objects, lost))
    return pd.DataFrame(rows).sort_values("Dice", ascending=False), profiles, z, masks


table, profiles, z, masks = run(VOL)
gt = masks["GT"]
kind = table.set_index("pred")["kind"]

# %% [markdown]
# ## 2. The wall profile exists and is clear
#
# Left: the circles (orange) fitted to the GT labels, on one slice. Right: the average image value along the rays,
# for the GT. Zero on the x axis is the fitted radius, negative is towards the lumen.
#
# Averaged over all vesicles the wall is a clean dark dip, about 5 voxels wide, with light on both sides. A
# single ray is too noisy to show this, which is why everything here is an average.

# %%
k = int(gt.sum((1, 2)).argmax())
density = ndi.uniform_filter(gt[k].astype(np.float32), 128)
cy, cx = np.unravel_index(density[64:-64, 64:-64].argmax(), (gt.shape[1] - 128, gt.shape[2] - 128))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
ax[0].imshow(ndi.gaussian_filter(z[k], 1), cmap="gray", vmin=-1.5, vmax=1.2)
for _, kk, x, y, r in fit_rings(objects(gt))[0]:
    if kk == k:
        ax[0].add_patch(plt.Circle((x, y), r, fill=False, color="#f47230", lw=1.5))
ax[0].set(xlim=(cx, cx + 128), ylim=(cy + 128, cy), title=f"{VOL}, slice {k}: circles fitted to the GT")
ax[0].axis("off")
ax[1].axhline(0, color="#dddddd", lw=1)
ax[1].axvspan(-HALF_WALL, HALF_WALL, color="#efefef")
ax[1].plot(OFFSETS, profiles["GT"][0], color="#257de0", lw=2)
ax[1].text(0, 0.62, "wall", ha="center", color=MUTED)
ax[1].text(-7, 0.62, "lumen", ha="center", color=MUTED)
ax[1].text(7, 0.62, "outside", ha="center", color=MUTED)
ax[1].set(xlabel="distance from the fitted radius (voxels)", ylabel="normalised image value (lower = darker)",
          ylim=(-1.2, 0.75), title="Average wall profile under the GT labels")
plt.tight_layout(); fig.savefig(OUT / f"{VOL}_gt_profile.png", dpi=90); plt.show()

# %% [markdown]
# ## 3. Where the label stops, does the dark wall continue?
#
# For each prediction: the profile on rays that cross the label (blue) and on rays in the gaps of the ring
# (orange). If the orange curve also dips, there is wall that the prediction left out.
#
# - **Blue is nearly the same for every prediction**, GT included. This is why plain contrast under the label
#   cannot rank them.
# - **Orange dips deepest for the cut arcs**, then for the ragged ones. The GT also has a small dip: it leaves out
#   some wall itself.
# - For the predictions with extra voxels, the orange dip is as shallow as for the GT, as expected.

# %%
fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True, sharey=True)
for ax, name in zip(axes.flat, ["GT"] + [p for kd in KINDS for p in kind.index[kind == kd]]):
    on_label, in_gap = profiles[name]
    ax.axhline(0, color="#dddddd", lw=1)
    ax.plot(OFFSETS, on_label, color="#257de0", lw=2, label="rays on the label")
    ax.plot(OFFSETS, in_gap, color="#f47230", lw=2, label="rays in the gaps")
    ax.set_title("GT" if name == "GT" else f"{name}: {kind[name]}")
axes[0, 0].legend(frameon=False, loc="lower left", fontsize=8)
fig.supxlabel("distance from the fitted radius (voxels)", color=MUTED)
fig.supylabel("normalised image value (lower = darker)", color=MUTED)
plt.tight_layout(); fig.savefig(OUT / f"{VOL}_gap_profiles.png", dpi=90); plt.show()

# %% [markdown]
# ## 4. Scores on CryoET024
#
# `z missed` and `z extra` use the GT: the mean image value under the voxels a prediction missed or added. The GT wall
# itself is at about -0.79.
# - **Extra voxels are not dark** (around 0), so the image can see them.
# - **Cut arcs are as dark as the wall** (about -0.78), so the image can see those too.
# - **Peeled rims are in between** (about -0.5): the label is wider than the dark line, and its edge is half
#   background. Losing it costs little precision or completeness, but as much Dice as losing a whole arc.
# - **A vesicle that is lost entirely costs nothing at all**: we only look along the rings a prediction has.

#
# **The thickness rule** is for those peeled rims. The target width is read from the image: the dark line at half
# depth, 4.5 to 5.25 voxels in every tomogram, which agrees with the 4 to 5 voxels of the labels. On each ray we ask how
# much of that width the label fills. The GT does not reach 1 either, because its width varies along the ring.

# %%
COLUMNS = ["pred", "kind", "Dice", "object F1", "score", "score, no rule", "precision", "completeness", "thickness",
           "dark line width", "contrast", "fitted", "lost vesicles", "z missed", "z extra", "size"]
display(table[COLUMNS].round(3).style.hide(axis="index").format(precision=3, na_rep="-"))

# %% [markdown]
# **Where are the missed voxels?** Places are read from the GT: in vesicles that are lost entirely, in rims (within
# 2.5 voxels of what is left of the label, in the same slice), or in gaps (further away). Rims are only about half of
# what the "thinned or lost" predictions miss. The rest is gaps and lost vesicles, so a thickness rule can only solve
# part of the problem.

# %%
PLACES = ["missed: rims", "missed: gaps", "missed: lost vesicles"]
display(table.dropna(subset=PLACES)[["pred", "kind"] + PLACES].sort_values("kind").style.hide(axis="index")
        .format("{:.0%}", subset=PLACES))

# %% [markdown]
# ## 5. The same method, unchanged, on the other four tomograms
#
# Each column is one tomogram, each point one prediction. A good score gives a rising cloud. Top: without the
# thickness rule. Bottom: with it. The dashed line is the score of the GT itself. With the rule, the gray crosses
# come down towards the others.

# %%
tables = [table]
del z, masks
for vol in OTHERS:
    tables.append(run(vol)[0])
everything = pd.concat(tables, ignore_index=True)
everything.to_csv(OUT / "wall_profile_scores.csv", index=False)
preds = everything[everything.pred != "GT"]

fig, axes = plt.subplots(2, 5, figsize=(16, 7), sharex=True, sharey="row")
for line, column in zip(axes, ["score, no rule", "score"]):
    for ax, vol in zip(line, [VOL] + OTHERS):
        for name, (color, marker) in KINDS.items():
            d = preds[(preds.volume == vol) & (preds.kind == name)]
            ax.scatter(d["Dice"], d[column], c=color, marker=marker, s=70, edgecolor="white", label=name)
        ax.axhline(everything.query("volume == @vol and pred == 'GT'")[column].item(), color=MUTED, lw=1, ls="--")
for ax, vol in zip(axes[0], [VOL] + OTHERS):
    ax.set_title(vol)
for ax in axes[1]:
    ax.set_xlabel("Dice with the GT")
axes[0, 0].set_ylabel("score without the rule")
axes[1, 0].set_ylabel("score with the rule")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
plt.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "score_vs_dice.png", dpi=90); plt.show()


# %%
def rho(d, a, b):
    return spearmanr(d[a], d[b])[0]


summary = []
for vol, d in preds.groupby("volume", sort=False):
    gt_row = everything.query("volume == @vol and pred == 'GT'").iloc[0]
    for column in ["score, no rule", "score", "size", "contrast"]:
        pairs = [g.sort_values("Dice") for _, g in d.groupby("kind") if len(g) == 2]
        best = d.loc[d[column].idxmax()]
        summary.append({"measure": column, "volume": vol, "rho Dice": rho(d, column, "Dice"),
                        "rho F1": rho(d, column, "object F1"), "rho size": rho(d, column, "size"),
                        "pairs in order": sum(g[column].is_monotonic_increasing for g in pairs), "pairs": len(pairs),
                        "best by Dice": best["Dice"] == d["Dice"].max(),
                        "best by F1": best["object F1"] == d["object F1"].max(),
                        "GT highest": gt_row[column] > d[column].max()})
summary = pd.DataFrame(summary)
print("Spearman with Dice")
print(summary.pivot(index="volume", columns="measure", values="rho Dice").round(2).to_string())
print("\nSpearman with object F1")
print(summary.pivot(index="volume", columns="measure", values="rho F1").round(2).to_string())
print("\nover the five tomograms: mean of the correlations, sum of the counts")
print(summary.groupby("measure").agg({c: "mean" if c.startswith("rho") else "sum" for c in summary.columns[2:]})
      .round(2).to_string())

# %% [markdown]
# ## 6. What we learn
#
# **The image signal is real.** The GT scores above its damaged versions in 4 of 5 tomograms, and two predictions with
# the same kind of damage are always in the right order (20 of 20 pairs), with or without the thickness rule.
#
# **The thickness rule helps against Dice, not clearly against object F1.** The mean correlation with Dice goes from
# 0.25 to 0.54, better in 4 of 5 tomograms. With object F1 it stays about the same (0.37 to 0.40): better in
# CryoET008 and CryoET020, slightly worse in CryoET024 and CryoET042, and much worse in CryoET030 (0.19 to -0.50).
#
# **It is not "bigger is better".** Size alone reaches 0.15 with Dice, and the score hardly follows size (0.16). But
# the rule does move the balance towards the predictions with extra voxels, which are never too thin. That is what goes
# wrong in CryoET030.
#
# **What it cannot fix: lost vesicles.** In CryoET042, pred 296 misses nothing but four whole vesicles, and it still
# scores level with the GT. This needs a search of the image for rings that no label covers (C5).
#
# **Cautions.**
# - The thickness rule was added after seeing all five tomograms, so its gain is not tested on fresh data.
# - With 8 predictions per tomogram each correlation is noisy, and changes of 0.1 mean nothing.
# - The best prediction is picked in only 2 of 5 tomograms.
# - A circle is fitted to the label, so merged vesicles are often rejected (`fitted` is low for "extra voxels"). Their
#   missing wall is then not counted; only precision catches them.
