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
# # 3D error maps: where a cryo-ET or placenta prediction is likely wrong (T035)
#
# One of the four expected outputs is a map, for each prediction, of the regions that are likely wrong. FIB-SEM has had
# one since T011. This notebook shows the 3D maps made by `scripts/errormaps_3d.py` from the checks in
# `hack.features.errormaps_3d`, and the damage test of `scripts/errormaps_3d_damage_test.py`.
#
# Each check reads one image and one prediction, and flags voxels. A map counts how many checks flag each voxel
# (0 = confident), as in FIB-SEM: the checks are counted, not weighted, because their units differ.
# - **Cryo-ET**, six checks: the label is off the dark vesicle wall (`precision`, per object-slice); dark wall left
#   unlabelled along a circle fitted to the label (`completeness`); objects wider than one vesicle (`oversized`);
#   object-slices no circle fits (`fit_fail`); small fragments and small holes (`fragment`); strong dark rings of the
#   image with no label at all (`missed_ring`).
# - **Placenta**, two checks: boundary stretches where the grey-level edge is no stronger than 8 voxels away
#   (`weak_edge`); small fragments and small holes (`fragment`).
#
# Every threshold was written in `tasks/T035-3d-errormaps.md` before the first run. No ground truth, no key, and no
# other prediction is read. The examples below use volumes without ground truth.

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
import tifffile
from matplotlib.colors import ListedColormap

from hack.common import paths
from hack.common.roi import gt_rois, load_roi
from hack.features import errormaps_3d as E

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated on white)
COUNT = ListedColormap(["#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])  # 1, 2, 3, 4+ checks: blue ramp, light to dark
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
OUT = paths.results("errormaps_3d")

# %% [markdown]
# ## 1. How much each check flags, on all predictions
#
# Share of the label voxels each check flags, summed over every prediction of the dataset. `completeness` and
# `missed_ring` flag voxels outside the label, so their share can be read as "flagged voxels per label voxel".

# %%
summaries = {ds: pd.read_parquet(OUT / f"{ds}_summary.parquet") for ds in ["cryoet", "placenta"]}
for ds, s in summaries.items():
    checks = E.CHECKS[ds]
    share = (s[checks].sum() / s["label_voxels"].sum()).rename("flagged / label voxels")
    clean = (s[checks] == 0).mean().rename("predictions with no flag")
    print(f"{ds}: {len(s)} predictions, median {s['flagged'].median():.0f} flagged voxels per map")
    print(pd.concat([share, clean], axis=1).round(3).to_string(), "\n")

# %% [markdown]
# ## 2. What a map looks like
#
# One prediction per dataset (the median one by share of flagged voxels), from a volume without ground truth, at the
# slice with the most flagged voxels. Left: the image and the outline of the label. Right: the map, darker blue where more
# checks agree. The largest regions of the list follow, with the check that flags each.

# %%
def example(ds: str, rank: int = 0):
    s = summaries[ds]
    s = s[~s["volume"].isin(gt_rois(ds))]
    row = s.assign(frac=s["flagged"] / s["label_voxels"]).sort_values("frac").iloc[len(s) // 2 + rank]
    roi = load_roi(ds, row["volume"])
    pid = int(row["pred_id"])
    emap = tifffile.imread(OUT.parent / "errormaps" / f"{row['volume']}_pred_{pid:03d}.tif")
    k = int((emap > 0).sum((1, 2)).argmax())
    return roi, pid, k, np.asarray(roi.image()[k]), roi.prediction(pid)[k], emap[k]


def show(ax_img, ax_map, ds, roi, pid, k, img, lab, emap):
    lo, hi = np.percentile(img, [1, 99])
    for ax in (ax_img, ax_map):
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        ax.contour(lab, levels=[0.5], colors=[ORANGE], linewidths=0.6)
        ax.set_xticks([])
        ax.set_yticks([])
    ax_map.imshow(np.ma.masked_where(emap == 0, np.minimum(emap, 4)), cmap=COUNT, vmin=0.5, vmax=4.5,
                  interpolation="nearest")
    ax_img.set_title(f"{roi.volume} pred {pid:03d}, slice {k}: image, label outline", fontsize=9, color=INK, loc="left")
    ax_map.set_title("error map: checks flagging each voxel (1 light to 4+ dark)", fontsize=9, color=INK, loc="left")


examples = {ds: example(ds) for ds in ["cryoet", "placenta"]}
fig, axes = plt.subplots(2, 2, figsize=(11, 11))
for (ds, ex), (a, b) in zip(examples.items(), axes):
    show(a, b, ds, *ex)
plt.tight_layout()
plt.show()

regions = {ds: pd.read_parquet(OUT / f"{ds}_regions.parquet") for ds in ["cryoet", "placenta"]}
for ds, (roi, pid, *_) in examples.items():
    r = regions[ds]
    print(f"{ds} {roi.volume} pred {pid:03d}: largest regions")
    print(r[(r["volume"] == roi.volume) & (r["pred_id"] == pid)].head(8).to_string(index=False), "\n")

# %% [markdown]
# ## 3. Damage test: do the maps light up where a copy was damaged?
#
# Copies of sampled predictions (cryo-ET 12 tomograms x 2, placenta 8 volumes x 2) are damaged with every label damage
# and misregistration of `hack.common.damage`, at the mild and the strong level. The **damaged voxels** are those the
# damage changed. A **new flag** is a voxel flagged in the copy's map and not in the original's, widened by 2 voxels
# (cryo-ET) or 3 (placenta). **Enrichment** is how much more often a damaged voxel gets a new flag than an undamaged
# voxel near the label: 1 means the map does not point at the damage. The rule set before the run: at least 2 passes.
# Placenta copies use the 96 central slices, for time.
#
# Image nuisances (noise, blur, gamma, drift) change the image and not the label, so they should add almost no new
# flags: under 1 % of the voxels near the label passes.

# %%
summary = pd.read_csv(OUT / "damage_summary.csv")
damages = summary[summary["group"] != "image_nuisance"]
cols = ["dataset", "group", "kind", "strength", "copies", "caught", "false", "enrichment", "pass"]
print(damages[cols].to_string(index=False, float_format="%.3f"))
print()
print(summary.loc[summary["group"] == "image_nuisance", ["dataset", "kind", "strength", "copies", "new_share", "pass"]]
      .to_string(index=False, float_format="%.4f"))

# %% [markdown]
# Which check catches each damage: share of the damaged voxels that get a new flag from that check alone.

# %%
by = [c for c in damages if c.startswith("by_")]
print(damages[["dataset", "kind", "strength"] + by].to_string(index=False, float_format="%.2f", na_rep=""))


# %%
def damage_chart(ax, ds):
    d = damages[damages["dataset"] == ds]
    kinds = list(dict.fromkeys(d["kind"]))
    y = np.arange(len(kinds))
    for j, (strength, colour) in enumerate([("mild", BLUE), ("strong", ORANGE)]):
        g = d[d["strength"] == strength].set_index("kind").reindex(kinds)
        ax.scatter(g["enrichment"].clip(upper=1000), y + (j - 0.5) * 0.3, s=40, color=colour, zorder=3,
                   edgecolor="white", linewidth=1.5, label=strength)
    ax.axvline(2, color=INK2, lw=1, ls="--", zorder=1)
    ax.set_xscale("log")
    ticks = [t for t in [1, 2, 5, 10, 20, 50, 100, 200] if t == 2 or d["enrichment"].min() / 1.5 <= t <= d["enrichment"].max() * 1.5]
    ax.set_xticks(ticks, [f"{t}\n(pass)" if t == 2 else str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(y, kinds)
    ax.invert_yaxis()
    ax.set_xlabel("enrichment of new flags on damaged voxels (log)")
    ax.set_title(f"{ds}: damage test", fontsize=10, color=INK, loc="left")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1), ncol=2, borderaxespad=0)


fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, ds in zip(axes, ["cryoet", "placenta"]):
    damage_chart(ax, ds)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Figure for the write-up
#
# The two example maps and the damage test in one figure, saved to `$RESULTS_DIR/<user>/errormaps_3d/figure.png`.

# %%
fig, axes = plt.subplots(3, 2, figsize=(11, 14), gridspec_kw={"height_ratios": [1, 1, 0.55]})
for row, ds in enumerate(["cryoet", "placenta"]):
    show(axes[row, 0], axes[row, 1], ds, *examples[ds])
    damage_chart(axes[2, row], ds)
plt.tight_layout()
fig.savefig(OUT / "figure.png", dpi=150)
plt.show()
