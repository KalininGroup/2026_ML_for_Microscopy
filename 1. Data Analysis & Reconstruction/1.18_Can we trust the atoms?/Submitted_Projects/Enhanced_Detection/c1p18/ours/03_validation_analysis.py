# %% [markdown]
# # 03 · Validation analysis of enhancers, refinement and reliability signals
#
# Input: `outputs/ours/ladder500-val` from `ours/trustatoms.py` (synthetic validation split only).
#
# 1. Fair position comparison on the **common set** of reference columns found by every method.
# 2. Per-noise-level curves for the main methods.
# 3. The smoothing trade-off: extra vs missed columns as sigma grows.
# 4. Column level: which label-free signals separate real columns (TP) from extra ones (FP)?
# 5. Image level: which features predict image failure, including **within** a noise level?

# %%
from pathlib import Path

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import match_coordinates

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "pyproject.toml").is_file() and (p / "src/atoms_challenge").is_dir())
RUN = ROOT / "outputs/ours/ladder500-val"
DATA = ROOT / "data/prepared/ladder-500"
FIGS = RUN / "figs"
FIGS.mkdir(exist_ok=True)
TOL = 2.0

images = pd.read_csv(RUN / "images.csv")
columns = pd.read_csv(RUN / "columns.csv", low_memory=False)
for col in ["raw_support", "fit_ok", "matched"]:   # CSV can store booleans as mixed text: coerce
    columns[col] = columns[col].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])
for col in ["fit_snr", "pos_unc", "fit_sigma", "err_px", "base_conf"]:
    columns[col] = pd.to_numeric(columns[col], errors="coerce")
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
preds = pd.read_csv(RUN / "predictions.csv")
levels = sorted(images.noise_level.unique())
methods = sorted(images.method.unique())
MAIN = ["raw+centroid", "raw+rawfit", "gauss1+centroid", "gauss1+rawfit", "bm3d+centroid", "bm3d+rawfit"]
MAIN = [m for m in MAIN if m in methods]
print(images.image_id.nunique(), "images,", images.group_id.nunique(), "scenes,", len(methods), "methods")

# %% [markdown]
# ## 1. Position error on the common set
#
# Mean matched error compares different sets of columns: heavy smoothing loses hard columns and looks more precise. Here every method is scored on the **same** reference columns: those matched by *all* methods in the image.

# %%
manifest = pd.DataFrame(read_manifest(DATA, "validation")).set_index("image_id")
rows = []
for image_id, p in preds.groupby("image_id"):
    _, ref = read_sample(DATA, manifest.loc[image_id].to_dict() | {"image_id": image_id})
    per_method = {}
    for method, q in p.groupby("method"):
        xy = q[["x", "y"]].dropna().to_numpy(float)
        pairs, d = match_coordinates(xy, ref, TOL) if len(xy) and len(ref) else (np.empty((0, 2), int), np.empty(0))
        per_method[method] = dict(zip(pairs[:, 1], d))
    common = set.intersection(*(set(v) for v in per_method.values())) if per_method else set()
    for method, errs in per_method.items():
        for r in common:
            rows.append(dict(image_id=image_id, noise_level=manifest.loc[image_id, "noise_level"],
                             method=method, ref=r, err=errs[r]))
common = pd.DataFrame(rows)
print(f"common set: {common.groupby('image_id').ref.nunique().sum()} reference columns")

sums = images.groupby("method")[["tp", "fp", "fn", "matched_distance_sum_px"]].sum()
table = pd.DataFrame({
    "F1": 2 * sums.tp / (2 * sums.tp + sums.fp + sums.fn),
    "FP": sums.fp,
    "FN": sums.fn,
    "err_all_matched": sums.matched_distance_sum_px / sums.tp,
    "err_common_mean": common.groupby("method").err.mean(),
    "err_common_median": common.groupby("method").err.median(),
    "err_common_p95": common.groupby("method").err.quantile(0.95),
    "fail_rate": images.groupby("method").f1.apply(lambda s: (s < 0.8).mean()),
})
print("\n=== 1. Methods: detection and position error (common set = same columns for all) ===")
print(table.round(4).sort_values("F1", ascending=False).to_string())

# %% [markdown]
# ## 2. Main methods versus noise level

# %%
g = images.groupby(["method", "noise_level"])[["tp", "fp", "fn"]].sum()
g["f1"] = 2 * g.tp / (2 * g.tp + g.fp + g.fn)
g["fp100"] = 100 * g.fp / (g.tp + g.fn)
g["fn100"] = 100 * g.fn / (g.tp + g.fn)
g = g.reset_index()
ce = common.groupby(["method", "noise_level"]).err.mean().rename("err_common").reset_index()
g = g.merge(ce, on=["method", "noise_level"], how="left")

x = np.arange(len(levels))
fig, axes = plt.subplots(1, 4, figsize=(18, 4), constrained_layout=True)
for m in MAIN:
    d = g[g.method == m].set_index("noise_level").loc[levels]
    ls = "--" if m.endswith("rawfit") else "-"
    for ax, col in zip(axes, ["f1", "fp100", "fn100", "err_common"]):
        ax.plot(x, d[col], ls, marker="o", ms=3, label=m)
for ax, t in zip(axes, ["F1", "extra (FP) per 100 ref", "missed (FN) per 100 ref", "error on common set (px)"]):
    ax.set_title(t, fontsize=10)
    ax.set_xticks(x, [l[-2:] for l in levels])
    ax.set_xlabel("noise level")
axes[1].set_yscale("symlog", linthresh=1)
axes[0].legend(fontsize=7)
fig.savefig(FIGS / "main_methods_vs_noise.png", dpi=130)
plt.show()

# %% [markdown]
# ## 3. The smoothing trade-off
#
# More smoothing removes noise peaks (fewer FP) but suppresses dim columns (more FN). Positions on the common set improve, but by less than the full-matched error suggests.

# %%
sig = [m for m in methods if m.startswith("gauss") and m.endswith("+centroid")]
sig = sorted(sig, key=lambda m: float(m[5:].split("+")[0]))
sv = [float(m[5:].split("+")[0]) for m in sig]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
axes[0].plot(sv, table.loc[sig, "FP"], "o-", c="tab:red", label="extra (FP)")
axes[0].plot(sv, table.loc[sig, "FN"], "o-", c="tab:orange", label="missed (FN)")
axes[0].set_xlabel("Gaussian sigma (px)")
axes[0].set_ylabel("columns (validation total)")
axes[0].legend()
for ref, ls in [("centroid", "-"), ("rawfit", "--")]:
    ms = [m.replace("+centroid", f"+{ref}") for m in sig]
    axes[1].plot(sv, table.loc[ms, "err_common_mean"], ls, marker="o", label=f"common-set error, {ref}")
    axes[1].plot(sv, table.loc[ms, "err_all_matched"], ls, marker="x", alpha=0.5, label=f"all-matched error, {ref}")
for ref, ls in [("centroid", "-"), ("rawfit", "--")]:
    axes[1].axhline(table.loc[f"raw+{ref}", "err_common_mean"], ls=ls, c="grey", lw=0.8)
axes[1].set_xlabel("Gaussian sigma (px)")
axes[1].set_ylabel("px")
axes[1].legend(fontsize=7)
axes[1].set_title("grey lines: raw image, same refinements", fontsize=9)
fig.savefig(FIGS / "sigma_tradeoff.png", dpi=130)
plt.show()

# %% [markdown]
# ## 4. Column level: which signals separate real columns from extra ones?
#
# AUROC for "this detected column is a real column (matched)". 0.5 = useless, 1 = perfect.
# Width deviation = how far the fitted width is from the image's median fitted width.
# Also: does the fitted position uncertainty track the actual position error on real columns?

# %%
def col_signals(c):
    c = c.copy()
    c["fit_snr_f"] = c.fit_snr.where(c.fit_ok, 0).fillna(0)
    c["neg_pos_unc"] = -c.pos_unc.where(c.fit_ok, 99).fillna(99)
    med = c.groupby("image_id").fit_sigma.transform("median")
    c["neg_width_dev"] = -(c.fit_sigma - med).abs().fillna(99)
    c["raw_support_f"] = c.raw_support.astype(float)
    c["fit_ok_f"] = c.fit_ok.astype(float)
    return c

SIGNALS = ["base_conf", "raw_support_f", "fit_ok_f", "fit_snr_f", "neg_pos_unc", "neg_width_dev"]
out = []
for m in MAIN:
    c = col_signals(columns[columns.method == m])
    y = c.matched.astype(int)
    row = {"method": m, "n_cols": len(c), "frac_FP": 1 - y.mean()}
    for s in SIGNALS:
        row[s] = roc_auc_score(y, c[s]) if y.nunique() == 2 else np.nan
    tp = c[c.matched & c.fit_ok]
    row["spearman(pos_unc, err)"] = spearmanr(tp.pos_unc, tp.err_px).statistic if len(tp) > 10 else np.nan
    out.append(row)
print("\n=== 4. Column level: AUROC for 'detected column is real' + Spearman(pos_unc, error) ===")
print(pd.DataFrame(out).set_index("method").round(3).to_string())

# %% [markdown]
# ## 5. Image level: which features predict failure?
#
# Two failure definitions: the official **F1 < 0.8**, and a stricter **F1 < 0.95** (reported separately, as the rules allow), because the good methods rarely fail officially.
#
# "within-level" AUROC averages the AUROC computed inside each noise level, so a feature cannot score well just by recognising noisy images.

# %%
FEATS = ["base_image_conf", "agree_f1", "frac_raw_support", "frac_fit_ok", "median_snr", "p10_snr",
         "neg_median_pos_unc", "neg_zero_frac"]
images["neg_median_pos_unc"] = -images.median_pos_unc.fillna(99)
images["neg_zero_frac"] = -images.zero_frac


def auroc(y, s):
    return roc_auc_score(y, s) if y.nunique() == 2 else np.nan


rows = []
for m in MAIN:
    d = images[images.method == m]
    for thr in [0.8, 0.95]:
        ok = (d.f1 >= thr).astype(int)
        row = {"method": m, "fail_def": f"F1<{thr}", "n_fail": int((1 - ok).sum())}
        for f in FEATS:
            row[f] = auroc(ok, d[f].fillna(0))
            within = [auroc((q.f1 >= thr).astype(int), q[f].fillna(0)) for _, q in d.groupby("noise_level")]
            row[f + " (within)"] = np.nanmean(within) if np.isfinite(within).any() else np.nan
        rows.append(row)
img_auc = pd.DataFrame(rows).set_index(["method", "fail_def"])
print("\n=== 5a. Image level: AUROC for predicting success (pooled over noise levels) ===")
print(img_auc[["n_fail"] + FEATS].round(3).to_string())

# %%
print("\n=== 5b. Image level: AUROC WITHIN noise levels (averaged) ===")
print(img_auc[["n_fail"] + [f + " (within)" for f in FEATS]].round(3).to_string())
