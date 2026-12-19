# %% [markdown]
# # 02 · Exploring the noise ladder before choosing a method
#
# **Purpose:** understand how the frozen baseline finder succeeds and fails on the synthetic noise ladder, so that the methods we pick target real failure modes.
#
# **Rule:** this notebook uses only the synthetic **validation** split. The ten experimental images are not opened here, because the challenge requires parameters to be chosen on synthetic data and frozen before experimental evaluation.
#
# Requirements: `data/prepared/ladder-30` and `outputs/ladder-validation` exist (README steps), and the kernel is `Python (atoms)`.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import match_coordinates

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "pyproject.toml").is_file() and (p / "src/atoms_challenge").is_dir())
DATA = ROOT / "data/prepared/ladder-30"
RESULTS = ROOT / "outputs/ladder-validation"
FIGS = ROOT / "outputs/explore"
FIGS.mkdir(parents=True, exist_ok=True)
SPLIT = "validation"

# Same defaults as the starter's run_baselines(); do not change them here.
SIGMA, MIN_DIST, THRESH, TOL = 1.0, 4, 0.25, 2.0
METHODS = {"raw": 0.0, "gaussian": SIGMA}

manifest = pd.DataFrame(read_manifest(DATA, SPLIT))
per_image = pd.read_csv(RESULTS / "per_image.csv")
levels = sorted(manifest.noise_level.unique())
print(f"{len(manifest)} images, {manifest.group_id.nunique()} base scenes, {len(levels)} noise levels")
print("Image shape:", read_sample(DATA, manifest.iloc[0])[0].shape)

# %% [markdown]
# ## 1. What one scene looks like across the ladder
#
# Level `noise-00` is the **highest-signal** variant, not a noise-free image. The ladder steps down in SSIM (about 0.05 per level), not in electron dose. Green circles are the reference columns.

# %%
scene = manifest.group_id.iloc[0]
rows = manifest[manifest.group_id == scene].sort_values("noise_level")
fig, axes = plt.subplots(3, 4, figsize=(13, 10), constrained_layout=True)
for ax, (_, row) in zip(axes.ravel(), rows.iterrows()):
    image, xy = read_sample(DATA, row)
    ax.imshow(image, cmap="gray")
    ax.scatter(xy[:, 0], xy[:, 1], s=14, facecolors="none", edgecolors="lime", linewidths=0.5)
    ax.set_title(row.noise_level, fontsize=9)
    ax.axis("off")
fig.suptitle(f"{scene}: {len(xy)} reference columns")
fig.savefig(FIGS / "ladder_one_scene.png", dpi=120)
plt.show()

# %% [markdown]
# ## 2. Detection and localisation versus noise level
#
# Counts are pooled within each noise level, the same way the scorer pools them. FP and FN are shown per 100 reference columns so levels are comparable.
#
# **Look for:** the level where raw collapses; whether Gaussian ever does worse than raw; whether Gaussian's lower position error comes with more missed columns (FN). That last pattern is the trap the organisers warn about.

# %%
g = per_image.groupby(["method", "noise_level"])[["tp", "fp", "fn", "matched_distance_sum_px"]].sum()
g["n_ref"] = g.tp + g.fn
g["f1"] = 2 * g.tp / (2 * g.tp + g.fp + g.fn)
g["fp_per100"] = 100 * g.fp / g.n_ref
g["fn_per100"] = 100 * g.fn / g.n_ref
g["mean_err_px"] = g.matched_distance_sum_px / g.tp
by_level = g.reset_index()

fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), constrained_layout=True)
x = np.arange(len(levels))
for method, colour in [("raw", "tab:blue"), ("gaussian", "tab:orange")]:
    d = by_level[by_level.method == method].set_index("noise_level").loc[levels]
    axes[0].plot(x, d.f1, "o-", c=colour, label=method)
    axes[1].plot(x, d.fp_per100, "o-", c=colour)
    axes[2].plot(x, d.fn_per100, "o-", c=colour)
    axes[3].plot(x, d.mean_err_px, "o-", c=colour)
for ax, title in zip(axes, ["F1 (pooled)", "Extra columns (FP) per 100 ref",
                            "Missed columns (FN) per 100 ref", "Mean matched error (px)"]):
    ax.set_title(title, fontsize=10)
    ax.set_xticks(x, [l.replace("noise-", "") for l in levels])
    ax.set_xlabel("noise level (higher = noisier)")
axes[0].axhline(0.8, ls=":", c="grey")
axes[0].legend()
fig.savefig(FIGS / "metrics_vs_noise.png", dpi=120)
plt.show()

by_level.pivot(index="noise_level", columns="method", values=["f1", "fp_per100", "fn_per100", "mean_err_px"]).round(3)

# %% [markdown]
# ### Scene-to-scene variation
#
# Pooled curves hide how much scenes differ. Each faint line is one base scene. If the spread between scenes is larger than the gap between methods, a method difference may not be meaningful; this is why any confidence interval must resample scenes, not images.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True, constrained_layout=True)
for ax, method in zip(axes, METHODS):
    d = per_image[per_image.method == method]
    for _, s in d.groupby("group_id"):
        s = s.set_index("noise_level").loc[levels]
        ax.plot(x, s.f1, c="grey", alpha=0.5, lw=1)
    ax.axhline(0.8, ls=":", c="red")
    ax.set_title(f"{method}: per-scene F1")
    ax.set_xticks(x, [l.replace("noise-", "") for l in levels])
    ax.set_xlabel("noise level")
fig.savefig(FIGS / "per_scene_f1.png", dpi=120)
plt.show()

# %% [markdown]
# ## 3. How close are neighbouring columns?
#
# The finder suppresses peaks closer than `min_distance = 4` px, and matching uses a 2 px tolerance. Any pair of real columns closer than 4 px cannot both be detected by this finder, whatever the denoiser does. Smoothing makes close pairs merge more easily.

# %%
nn = []
for scene, rows in manifest.groupby("group_id"):
    _, xy = read_sample(DATA, rows.iloc[0])          # all variants share the same reference columns
    if len(xy) > 1:
        d, _ = cKDTree(xy).query(xy, k=2)
        nn.append(d[:, 1])
nn = np.concatenate(nn)

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(nn, bins=np.arange(0, nn.max() + 0.5, 0.25), color="grey")
ax.axvline(TOL, c="tab:green", ls="--", label=f"match tolerance {TOL} px")
ax.axvline(MIN_DIST, c="tab:red", ls="--", label=f"min_distance {MIN_DIST} px")
ax.set_xlabel("nearest-neighbour distance between reference columns (px)")
ax.set_ylabel("columns")
ax.legend()
fig.savefig(FIGS / "nn_distance.png", dpi=120)
plt.show()
print(f"median NN distance {np.median(nn):.2f} px; "
      f"{100*np.mean(nn < MIN_DIST):.1f}% of columns have a neighbour closer than {MIN_DIST} px; "
      f"{100*np.mean(nn < 5):.1f}% closer than 5 px")

# %% [markdown]
# ## 4. Does the baseline confidence predict failure?
#
# A failure is image F1 < 0.8, the challenge's definition. AUROC asks: if you pick one successful and one failed image at random, how often does the successful one have higher confidence? 0.5 is chance, 1.0 is perfect ranking.
#
# **Look for:** whether confidence mostly tracks the noise level (colour), and whether it can still separate failures within a single noise level. A confidence that only knows "this image is noisy" will not catch denoiser-induced errors.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, constrained_layout=True)
for ax, method in zip(axes, METHODS):
    d = per_image[per_image.method == method]
    level_index = d.noise_level.map({l: i for i, l in enumerate(levels)})
    sc = ax.scatter(d.image_confidence, d.f1, c=level_index, cmap="viridis", s=18)
    ax.axhline(0.8, ls=":", c="red")
    ok = (d.f1 >= 0.8).astype(int)
    auroc = roc_auc_score(ok, d.image_confidence) if ok.nunique() == 2 else float("nan")
    ax.set_title(f"{method}: {int((1-ok).sum())}/{len(d)} failures, AUROC {auroc:.2f}")
    ax.set_xlabel("image confidence (baseline heuristic)")
axes[0].set_ylabel("image F1")
fig.colorbar(sc, ax=axes, label="noise level index")
fig.savefig(FIGS / "confidence_vs_f1.png", dpi=120)
plt.show()

pd.read_csv(RESULTS / "selective.csv")[["method", "coverage", "accepted_images",
                                         "accepted_failure_rate", "reliable_yield", "f1", "mean_error_px"]].round(3)

# %% [markdown]
# ## 5. Where enhancement changes the measurement
#
# For every reference column, run the same finder on raw and Gaussian and record whether each finds it. Columns found by both get a **shift**: how far smoothing moved the measured position.
#
# - **lost:** found in raw, missed after smoothing
# - **gained:** missed in raw, found after smoothing
# - **shift:** distance between the raw and smoothed positions of the same column
#
# This is a first look at the core question of the challenge.

# %%
def run(image, method):
    return predict(image, METHODS[method], MIN_DIST, THRESH)

records, cache = [], {}
for _, row in manifest.iterrows():
    image, ref = read_sample(DATA, row)
    found = {}
    for method in METHODS:
        out = run(image, method)
        cache[(row.image_id, method)] = out
        pairs, _ = match_coordinates(out["xy"], ref, TOL)
        found[method] = {r: out["xy"][p] for p, r in pairs}
    for r in range(len(ref)):
        in_raw, in_g = r in found["raw"], r in found["gaussian"]
        records.append(dict(
            noise_level=row.noise_level, group_id=row.group_id,
            status="both" if in_raw and in_g else "lost" if in_raw else "gained" if in_g else "neither",
            shift=float(np.linalg.norm(found["gaussian"][r] - found["raw"][r])) if in_raw and in_g else np.nan,
            err_raw=float(np.linalg.norm(found["raw"][r] - ref[r])) if in_raw else np.nan,
            err_gauss=float(np.linalg.norm(found["gaussian"][r] - ref[r])) if in_g else np.nan,
        ))
cols = pd.DataFrame(records)

summary = cols.groupby("noise_level").agg(
    n=("status", "size"),
    lost_pct=("status", lambda s: 100 * (s == "lost").mean()),
    gained_pct=("status", lambda s: 100 * (s == "gained").mean()),
    neither_pct=("status", lambda s: 100 * (s == "neither").mean()),
    median_shift_px=("shift", "median"),
    p95_shift_px=("shift", lambda s: s.quantile(0.95)),
)
# Error on the SAME columns (found by both): a fair raw-vs-Gaussian position comparison
both = cols[cols.status == "both"]
summary["err_raw_common_px"] = both.groupby("noise_level").err_raw.mean()
summary["err_gauss_common_px"] = both.groupby("noise_level").err_gauss.mean()
summary.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True)
s = summary.loc[levels]
axes[0].plot(x, s.lost_pct, "o-", c="tab:red", label="lost by smoothing")
axes[0].plot(x, s.gained_pct, "o-", c="tab:green", label="gained by smoothing")
axes[0].plot(x, s.neither_pct, "o-", c="grey", label="missed by both")
axes[0].set_ylabel("% of reference columns")
axes[0].legend()
axes[1].plot(x, s.err_raw_common_px, "o-", c="tab:blue", label="raw")
axes[1].plot(x, s.err_gauss_common_px, "o-", c="tab:orange", label="gaussian")
axes[1].plot(x, s.median_shift_px, "s--", c="k", label="median raw→gauss shift")
axes[1].set_ylabel("px")
axes[1].set_title("Error on columns found by BOTH methods", fontsize=10)
axes[1].legend()
for ax in axes:
    ax.set_xticks(x, [l.replace("noise-", "") for l in levels])
    ax.set_xlabel("noise level")
fig.savefig(FIGS / "enhancement_effect.png", dpi=120)
plt.show()

# %% [markdown]
# ## 6. Failure gallery
#
# The four worst images for each method. Green circle = correctly found, red × = extra column (FP), orange square = missed column (FN). Look at **where** failures happen: particle edge, interface, dim support, close pairs, or background texture.

# %%
def overlay(ax, image_id, method):
    row = manifest.set_index("image_id").loc[image_id]
    image, ref = read_sample(DATA, row)
    out = cache[(image_id, method)]
    pairs, _ = match_coordinates(out["xy"], ref, TOL)
    tp_p, tp_r = set(pairs[:, 0]), set(pairs[:, 1])
    fp = np.array([p for i, p in enumerate(out["xy"]) if i not in tp_p]).reshape(-1, 2)
    fn = np.array([r for i, r in enumerate(ref) if i not in tp_r]).reshape(-1, 2)
    ax.imshow(out["processed"], cmap="gray")
    ax.scatter(*out["xy"][list(tp_p)].T if tp_p else ([], []), s=16, facecolors="none", edgecolors="lime", lw=0.6)
    ax.scatter(fp[:, 0], fp[:, 1], marker="x", c="red", s=22, lw=1)
    ax.scatter(fn[:, 0], fn[:, 1], marker="s", facecolors="none", edgecolors="orange", s=26, lw=1)
    f1 = per_image.set_index(["image_id", "method"]).loc[(image_id, method), "f1"]
    ax.set_title(f"{method} | {row.noise_level} | F1 {f1:.2f}\nFP {len(fp)}  FN {len(fn)}", fontsize=8)
    ax.axis("off")

fig, axes = plt.subplots(2, 4, figsize=(15, 8), constrained_layout=True)
for axrow, method in zip(axes, METHODS):
    worst = per_image[per_image.method == method].nsmallest(4, "f1").image_id
    for ax, image_id in zip(axrow, worst):
        overlay(ax, image_id, method)
fig.savefig(FIGS / "failure_gallery.png", dpi=120)
plt.show()

# %% [markdown]
# ## 7. Notes to write down before choosing methods
#
# 1. At which noise level does raw fall below F1 0.8? Gaussian?
# 2. Are failures mostly missed columns (FN) or extra columns (FP)? Does that change with noise level?
# 3. What fraction of columns have a neighbour closer than 4 px? Is merging a significant failure mode?
# 4. On the columns both methods find, does smoothing actually improve position error, or only on the full matched set?
# 5. Does the baseline confidence predict failures beyond just tracking noise level (AUROC within a


# %%
print(by_level.pivot(index="noise_level", columns="method", values=["f1","fp_per100","fn_per100","mean_err_px"]).round(3).to_string())
print()
print(summary.round(3).to_string())
print()
print(f"median NN {np.median(nn):.2f} px | closer than 4 px: {100*np.mean(nn<4):.1f}% | closer than 5 px: {100*np.mean(nn<5):.1f}%")