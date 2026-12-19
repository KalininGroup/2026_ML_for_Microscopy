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
# # Cryo-ET object features: vesicles drawn as one, vesicles left out (T027)
#
# The training copies of T015 showed two errors that no cryo-ET feature sees: two vesicles **merged** into one object,
# and vesicles **removed** from the label. Both score like the original prediction. T027 adds four features
# (`hack.features.cryoet_objects`), each resting on a physical prior or on the image:
# - `oversized_share`: share of label voxels in objects wider than 44 voxels. A synaptic vesicle is about 29 voxels
#   wide (45.4 nm, Glynn 2025, at 1.584 nm per voxel); 44 is 1.5 times that, and also the widest circle the wall fit
#   accepts. Two vesicles drawn as one are about twice as wide.
# - `fit_fail_share`: share of object-slices where no circle fits. A slice through one vesicle is a ring.
# - `missed_ring_strength` and `missed_ring_mass`: the strongest dark ring of the image with no label on it, and the
#   summed strength of all such rings above the vesicle cutoff. They use the ring candidates already cached by
#   `scripts/cryoet_features.py`.
#
# All are negated, so higher is better, like every other feature. This notebook checks them **by eye** before the damage
# test (`scripts/cryoet_objects_damage_test.py`). The question is whether 44 voxels separates single vesicles from
# merged ones in our predictions. The task notes warn that real vesicles can be odd-shaped, and the GT leaves those out.
#
# Only the 42 tomograms **without** ground truth are used; no ground truth is read.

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
from joblib import Parallel, delayed

from hack.common import paths
from hack.common.damage import damage
from hack.common.roi import gt_rois, list_rois, load_roi
from hack.features.cryoet_objects import PRIOR, WIDE, object_features, object_table
from hack.features.cryoet_wall import covered, objects

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#bbbbbb"  # categorical slots 1 and 2 of the default palette
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})

VOLUMES = [v for v in list_rois("cryoet") if v not in gt_rois("cryoet")]


def rings(volume: str) -> pd.DataFrame:
    return pd.read_csv(paths.results("global_score", "rings", f"{volume}.csv"))


print(len(VOLUMES), "tomograms without ground truth")

# %% [markdown]
# ## 1. How wide are the objects of our predictions?
#
# For every prediction (byte-identical duplicates removed) we label the objects of 500 voxels or more, as the wall
# features do, and measure each object's width slice by slice: 2 sqrt(2) times the spread of its pixels along the main
# axis, which is exactly the diameter for a ring. An object's width is the largest over its slices (the slice through
# its equator). The ring candidates found in the image give an independent view of vesicle size: their diameter is
# twice the radius of the best ring template.
#
# The table is cached (`results/<user>/cryoet_objects/objects.parquet`, about a minute on 20 cores).

# %%
def tables(volume: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    roi = load_roi("cryoet", volume)
    dup = {p for g in roi.duplicates() for p in g[1:]}
    objs, slices = [], []
    for pid in roi.pred_ids:
        if pid in dup:
            continue
        mask = roi.prediction(pid)
        _, o, s = object_table(mask)
        objs.append(o.assign(volume=volume, pred_id=pid, label_voxels=int(mask.sum())))
        slices.append(s.assign(volume=volume, pred_id=pid))
    return pd.concat(objs), pd.concat(slices)


cache_o, cache_s = paths.results("cryoet_objects", "objects.parquet"), paths.results("cryoet_objects", "slices.parquet")
if not cache_o.exists():
    parts = Parallel(n_jobs=20)(delayed(tables)(v) for v in VOLUMES)
    pd.concat([p[0] for p in parts]).to_parquet(cache_o, index=False)
    pd.concat([p[1] for p in parts]).to_parquet(cache_s, index=False)
objs, slices = pd.read_parquet(cache_o), pd.read_parquet(cache_s)
diam = pd.concat([rings(v).assign(volume=v) for v in VOLUMES])
diam["diameter"] = 2 * diam["radius"]
print(f"{objs.groupby(['volume', 'pred_id']).ngroups} predictions, {len(objs)} objects, "
      f"{len(slices)} object-slices, {len(diam)} ring candidates")

# %%
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
bins = np.arange(0, 162, 3)
a.hist(objs["width"].dropna().clip(upper=bins[-1] - 1), bins, density=True, histtype="step", lw=2, color=BLUE,
       label="objects of the predictions")
a.hist(diam["diameter"], bins, density=True, histtype="step", lw=2, color=ORANGE, label="ring candidates of the image")
for x, name, dx, ha in [(PRIOR, "prior 29", -3, "right"), (WIDE, "cutoff 44", 3, "left")]:
    a.axvline(x, color=INK2, ls="--", lw=1)
    a.annotate(name, (x, 1), xycoords=("data", "axes fraction"), xytext=(dx, -12), textcoords="offset points",
               color=INK2, fontsize=9, ha=ha)
a.set(xlabel="width (voxels; last bin = 159 or more)", ylabel="density", title="Object widths and ring diameters")
a.legend(frameon=False, loc="center right")

# share of label voxels in objects wider than w, pooled over all predictions
w = np.arange(20, 121)
o = objs.dropna(subset=["width"])
total = objs.groupby(["volume", "pred_id"])["label_voxels"].first().sum()
b.plot(w, [o.loc[o["width"] > x, "voxels"].sum() / total for x in w], color=BLUE, lw=2)
b.axvline(WIDE, color=INK2, ls="--", lw=1)
b.set(xlabel="cutoff w (voxels)", ylabel="share of all label voxels", ylim=(0, 1),
      title="Label voxels in objects wider than w")
plt.tight_layout()
plt.show()

# %%
per_pred = (o.assign(big=o["voxels"] * (o["width"] > WIDE)).groupby(["volume", "pred_id"])
            .agg(big=("big", "sum"), label=("label_voxels", "first")))
rows = []
for x in [35, WIDE, 55, 70]:
    big = o["width"] > x
    share = o.loc[big].groupby(["volume", "pred_id"])["voxels"].sum().reindex(per_pred.index, fill_value=0)
    rows.append({"cutoff": x, "objects wider": f"{big.mean():.1%}",
                 "label voxels in them": f"{o.loc[big, 'voxels'].sum() / total:.1%}",
                 "predictions with none": f"{(share == 0).mean():.0%}",
                 "median share per prediction": f"{(share / per_pred['label']).median():.1%}"})
display(pd.DataFrame(rows).set_index("cutoff"))
print("ring candidate diameters: median", diam["diameter"].median(), " 95th percentile",
      diam["diameter"].quantile(0.95), " largest", diam["diameter"].max())
print("object widths (quantiles):", o["width"].quantile([0.25, 0.5, 0.75, 0.9, 0.95]).round(1).to_dict())

# %% [markdown]
# ## 2. What do the wide objects look like?
#
# Each panel is one object on the slice where it is widest: the image (dark = membrane) with the object's outline in
# blue, other objects in grey, and the fitted circle in orange (dashed when it fails the fit). Three rows:
# the widest objects of all, objects just above the cutoff (44 to 60 voxels, where a wrong cutoff would show), and
# objects below the cutoff whose fit fails on at least half of their slices.

# %%
_lab_cache: dict = {}


def lab_of(volume: str, pid: int) -> np.ndarray:
    if (volume, pid) not in _lab_cache:
        _lab_cache.clear()
        _lab_cache[(volume, pid)] = object_table(load_roi("cryoet", volume).prediction(pid))[0]
    return _lab_cache[(volume, pid)]


def show_object(ax, row, pad: int = 12) -> None:
    lab = lab_of(row.volume, row.pred_id)
    s = slices[(slices["volume"] == row.volume) & (slices["pred_id"] == row.pred_id) & (slices["object"] == row.object)]
    best = s.loc[s["width"].idxmax()]
    z = int(best["z"])
    plane = lab[z]
    yy, xx = np.nonzero(plane == row.object)
    y0, y1 = max(yy.min() - pad, 0), min(yy.max() + pad + 1, plane.shape[0])
    x0, x1 = max(xx.min() - pad, 0), min(xx.max() + pad + 1, plane.shape[1])
    img = np.asarray(load_roi("cryoet", row.volume).image()[z, y0:y1, x0:x1], dtype=np.float32)
    lo, hi = np.percentile(img, [1, 99])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    crop = plane[y0:y1, x0:x1]
    if ((crop > 0) & (crop != row.object)).any():
        ax.contour((crop > 0) & (crop != row.object), [0.5], colors=GREY, linewidths=0.8)
    ax.contour(crop == row.object, [0.5], colors=BLUE, linewidths=1.2)
    t = np.linspace(0, 2 * np.pi, 100)
    ax.plot(best["cx"] - x0 + best["r"] * np.cos(t), best["cy"] - y0 + best["r"] * np.sin(t), color=ORANGE, lw=1,
            ls="-" if best["fits"] else "--")
    ax.set_xlim(0, x1 - x0 - 1)
    ax.set_ylim(y1 - y0 - 1, 0)
    ax.set_title(f"{row.volume} p{row.pred_id} z{z}\nwidth {row.width:.0f}, failed {row.failed}/{row.slices}",
                 fontsize=8)
    ax.axis("off")


rng = np.random.default_rng(0)
widest = o.sort_values("width", ascending=False).drop_duplicates("volume").head(6)
border = o[(o["width"] > WIDE) & (o["width"] <= 60)].sample(12, random_state=1)
odd = o[(o["width"] <= WIDE) & (o["failed"] >= o["slices"] / 2) & (o["slices"] > 0)].sample(6, random_state=2)
for title, picks in [("Widest objects (one per tomogram)", widest), ("Just above the cutoff: 44-60 voxels", border),
                     ("Below the cutoff, fit fails on half the slices or more", odd)]:
    n = len(picks)
    fig, axes = plt.subplots(1 if n <= 6 else 2, min(n, 6), figsize=(2.4 * min(n, 6), 2.8 * (1 if n <= 6 else 2)))
    for ax, row in zip(np.ravel(axes), picks.itertuples()):
        show_object(ax, row)
    fig.suptitle(title, color=INK)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 3. The strongest missed rings
#
# For the six predictions with the strongest unlabelled ring: the ring candidate (orange circle) on its slice, with
# the label outlines in blue. If these are vesicles, `missed_ring_strength` reads the image correctly. If they are
# something else (a hole, a gold bead, an edge), the feature would penalise a correct label.

# %%
def missed(volume: str) -> list[dict]:
    roi, cands = load_roi("cryoet", volume), rings(volume)
    dup = {p for g in roi.duplicates() for p in g[1:]}
    out = []
    for pid in roi.pred_ids:
        if pid in dup:
            continue
        unc = cands[~covered(roi.prediction(pid), cands)]
        if len(unc):
            c = unc.loc[unc["strength"].idxmax()]
            out.append({"volume": volume, "pred_id": pid, **c.to_dict()})
    return out


miss = pd.DataFrame([r for p in Parallel(n_jobs=20)(delayed(missed)(v) for v in VOLUMES) for r in p])
top = miss.sort_values("strength", ascending=False).drop_duplicates("volume").head(6)
fig, axes = plt.subplots(1, 6, figsize=(14.4, 2.8))
for ax, c in zip(axes, top.itertuples()):
    z, y, x, r, pad = int(c.z), int(c.y), int(c.x), c.radius, 30
    roi = load_roi("cryoet", c.volume)
    img = np.asarray(roi.image()[z], dtype=np.float32)
    y0, x0 = max(y - pad, 0), max(x - pad, 0)
    crop = img[y0:y + pad, x0:x + pad]
    lo, hi = np.percentile(crop, [1, 99])
    ax.imshow(crop, cmap="gray", vmin=lo, vmax=hi)
    m = roi.prediction(int(c.pred_id))[z, y0:y + pad, x0:x + pad]
    if m.any():
        ax.contour(m, [0.5], colors=BLUE, linewidths=1)
    t = np.linspace(0, 2 * np.pi, 100)
    ax.plot(x - x0 + r * np.cos(t), y - y0 + r * np.sin(t), color=ORANGE, lw=1.2)
    ax.set_title(f"{c.volume} p{int(c.pred_id)} z{z}\nstrength {c.strength:.2f}", fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.show()
print("strongest missed ring per prediction (quantiles):", miss["strength"].quantile([0.1, 0.5, 0.9]).round(2).to_dict())

# %% [markdown]
# ## 4. One merge and one removal, before and after
#
# One prediction, damaged twice with `hack.common.damage.damage`: four pairs of vesicles bridged (`merge_vesicles`,
# strong level), and 30 % of the objects deleted (`remove_vesicle`, strong level). The panels show the label summed
# over z (blue) and what the damage added or removed (orange). The table gives the four features before and after;
# a drop (more negative) is what the damage test asks for.

# %%
vol = VOLUMES[0]
roi = load_roi("cryoet", vol)
pid = roi.pred_ids[0]
mask, cands = roi.prediction(pid), rings(vol)
rng = np.random.default_rng(27)
copies = {"original": mask, "merge_vesicles (4)": damage(mask, "merge_vesicles", 4, rng),
          "remove_vesicle (0.3)": damage(mask, "remove_vesicle", 0.3, rng)}
yy, xx = np.nonzero(objects(mask).any(0))  # objects of 500 voxels or more, so a stray speck does not widen the crop
box = (slice(max(yy.min() - 10, 0), yy.max() + 11), slice(max(xx.min() - 10, 0), xx.max() + 11))
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
for ax, (name, m) in zip(axes, copies.items()):
    ax.imshow(m.any(0)[box], cmap=plt.matplotlib.colors.ListedColormap(["white", BLUE]))
    diff = (m != mask).any(0)[box]
    if diff.any():
        ax.imshow(np.ma.masked_where(~diff, diff), cmap=plt.matplotlib.colors.ListedColormap([ORANGE]))
    ax.set_title(f"{vol} p{pid}: {name}", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()
display(pd.DataFrame({k: object_features(m, cands) for k, m in copies.items()}).round(3))

# %% [markdown]
# ## 5. What we see
#
# - **Widths.** Objects of our predictions are a median 26 voxels wide (quartiles 23 and 29), close to the 29-voxel
#   prior; the label sits on the membrane, slightly inside the outer edge. 95 % of objects are under 43 voxels. The
#   44-voxel cutoff flags 4.6 % of objects, which hold 14 % of all label voxels; 23 % of predictions have none. The
#   curve on the right has no clear knee, so the cutoff comes from the prior, not from the data.
# - **Ring diameters are smaller** (median 16, the smallest template is 16): the ring search scores the dark wall
#   centre with a narrow template and many weak candidates sit at the smallest radius. They are not a second size
#   measure, only a check that nothing in the image is a ring wider than 40.
# - **Widest objects** (115-175 voxels) are chains of several vesicles joined through other slices: real merges that
#   the predictions already contain.
# - **Just above the cutoff**, 9 of 12 objects are two vesicles drawn as one, or a vesicle with a fragment stuck to it.
#   3 of 12 look like single large round membranes (CryoET004 p240, CryoET003 p263, CryoET043 p129). These are the
#   odd-sized vesicles the GT leaves out; the feature counts them as errors. Known limit, not fixed.
# - **Failed fits below the cutoff** are partial arcs, labels that fill the vesicle like a disc, or labels much thicker
#   than the wall (the spread around the circle then exceeds 2.5 voxels). All are label problems.
# - **Strongest missed rings**: all six are clear vesicles with no label, one of them large (CryoET043, radius 20).
#   The median prediction's strongest missed ring has strength 1.45, above the vesicle cutoff of 1.2, so most
#   predictions miss at least one clear vesicle.
# - **The damage demo** moves the features the expected way: merging lowers `oversized_share` and `fit_fail_share`,
#   removing lowers `missed_ring_strength` and `missed_ring_mass`.
# - **The full damage test** (T027 task file): in the first run only `missed_ring_mass` passed (98 % of removals),
#   because most `merge_vesicles` copies bridged a vesicle to a speck. After fixing the damage (vesicles of 500
#   voxels or more, sharing a slice, centres at most 58 voxels apart), `oversized_share` (86 %), `fit_fail_share`
#   (98 %) and `missed_ring_mass` (99 %) pass; `missed_ring_strength` (71 %) does not. The demo above uses the
#   fixed damage.
