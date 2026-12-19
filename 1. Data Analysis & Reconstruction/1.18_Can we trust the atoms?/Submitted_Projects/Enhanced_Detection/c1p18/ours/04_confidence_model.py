# %% [markdown]
# # 04 · Adaptive refinement and the image confidence model (validation only, then FREEZE)
#
# Input: `outputs/ours/ladder500-val` (from trustatoms.py). Synthetic validation split only.
#
# 1. **Adaptive refinement**: use the raw-image fit only where it is trustworthy (fit ok, small fitted
#    uncertainty, small displacement from the detection); otherwise keep the enhanced-image centroid.
#    Threshold chosen on validation.
# 2. **Image confidence**: logistic regression on label-free features, evaluated with scene-grouped
#    5-fold cross-validation (no scene in both train and test folds), compared with the starter's
#    confidence using the official selective-evaluation function.
# 3. **Freeze**: refit on all validation scenes and save the model + settings to `outputs/ours/frozen/`.

# %%
import json
import os
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, selective_curve

warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "pyproject.toml").is_file() and (p / "src/atoms_challenge").is_dir())
RUN = ROOT / os.environ.get("ATOMS_RUN", "outputs/ours/ladder500-val")
DATA = ROOT / os.environ.get("ATOMS_DATA", "data/prepared/ladder-500")
FROZEN = ROOT / os.environ.get("ATOMS_FROZEN", "outputs/ours/frozen")
FROZEN.mkdir(parents=True, exist_ok=True)
TOL = 2.0
ENHANCERS = os.environ.get("ATOMS_ENHANCERS", "raw,gauss1,bm3d").split(",")  # main enhancers carried forward
SUCCESS_F1 = 0.95                             # training target (stricter, more examples)
# Transferable features only: they make sense for any image, counts or not.
FEATURES = ["agree_f1", "frac_raw_support", "frac_fit_ok", "median_snr", "p10_snr", "median_pos_unc"]

images = pd.read_csv(RUN / "images.csv")
columns = pd.read_csv(RUN / "columns.csv", low_memory=False)
for col in ["raw_support", "fit_ok", "matched"]:
    columns[col] = columns[col].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])
for col in ["fit_snr", "pos_unc", "fit_sigma", "base_conf", "x_centroid", "y_centroid", "x_rawfit", "y_rawfit"]:
    columns[col] = pd.to_numeric(columns[col], errors="coerce")
manifest = pd.DataFrame(read_manifest(DATA, "validation")).set_index("image_id")
refs = {i: read_sample(DATA, manifest.loc[i].to_dict())[1] for i in manifest.index}
print(len(refs), "validation images loaded")

# %% [markdown]
# ## 1. Adaptive refinement: when should we trust the raw-image fit?

# %%
def adaptive_xy(c, max_unc, max_disp=1.5):
    disp = np.hypot(c.x_rawfit - c.x_centroid, c.y_rawfit - c.y_centroid)
    use_fit = c.fit_ok & (c.pos_unc <= max_unc) & (disp <= max_disp)
    x = np.where(use_fit, c.x_rawfit, c.x_centroid)
    y = np.where(use_fit, c.y_rawfit, c.y_centroid)
    return np.column_stack([x, y]), use_fit


def score_positions(enh, max_unc, max_disp):
    empty = columns.iloc[:0]
    tp = fp = fn = 0
    dsum = 0.0
    used = []
    for image_id, ref in refs.items():
        c = groups[enh].get(image_id, empty)
        xy, use = adaptive_xy(c, max_unc, max_disp) if len(c) else (np.empty((0, 2)), np.empty(0, bool))
        m = localization_metrics(xy, ref, TOL)
        tp, fp, fn, dsum = tp + m["tp"], fp + m["fp"], fn + m["fn"], dsum + m["matched_distance_sum_px"]
        used.append(use.mean() if len(use) else np.nan)
    return dict(enhancer=enh, max_unc=max_unc, max_disp=max_disp, f1=2 * tp / (2 * tp + fp + fn), fp=fp, fn=fn,
                mean_err=dsum / tp, frac_rawfit_used=np.nanmean(used))


groups = {e: dict(tuple(columns[columns.method == f"{e}+centroid"].groupby("image_id"))) for e in ENHANCERS}
grid = [0.0, 0.1, 0.15, 0.2, 0.3, 0.5, np.inf]   # 0 = always centroid, inf = rawfit whenever fit ok
# max_disp 2.5 = the fit's own bound (no extra guard); 1.5 = stricter guard
res = pd.DataFrame([score_positions(e, u, dd) for e in ENHANCERS for u in grid for dd in [1.5, 2.5]
                    if not (u == 0.0 and dd == 2.5)])
print("=== 1. Adaptive refinement grid (validation) ===")
print(res.round(4).to_string(index=False))

# Choose per enhancer: lowest mean error among settings whose F1 is within 0.001 of the best F1
best_unc, best_disp = {}, {}
for e, d in res.groupby("enhancer"):
    ok = d[d.f1 >= d.f1.max() - 0.001]
    pick = ok.loc[ok.mean_err.idxmin()]
    best_unc[e], best_disp[e] = float(pick.max_unc), float(pick.max_disp)
print("\nchosen per enhancer: max_unc", best_unc, "| max_disp", best_disp)

# %% [markdown]
# ## 2. Per-image metrics for the adaptive methods

# %%
rows = []
for e in ENHANCERS:
    feats = images[images.method == f"{e}+centroid"].set_index("image_id")
    for image_id, ref in refs.items():
        c = groups[e].get(image_id)
        xy = adaptive_xy(c, best_unc[e], best_disp[e])[0] if c is not None and len(c) else np.empty((0, 2))
        m = localization_metrics(xy, ref, TOL)
        f = feats.loc[image_id]
        rows.append(dict(image_id=image_id, group_id=f.group_id, noise_level=f.noise_level,
                         method=f"{e}+adaptive", **m, **{k: f[k] for k in FEATURES + ["base_image_conf"]}))
adapt = pd.DataFrame(rows)
adapt["median_pos_unc"] = adapt.median_pos_unc.fillna(adapt.median_pos_unc.max())
summary = adapt.groupby("method")[["tp", "fp", "fn", "matched_distance_sum_px"]].sum()
summary["f1"] = 2 * summary.tp / (2 * summary.tp + summary.fp + summary.fn)
summary["mean_err"] = summary.matched_distance_sum_px / summary.tp
summary["fail_F1<0.8"] = adapt.groupby("method").f1.apply(lambda s: (s < 0.8).mean())
print("=== 2. Adaptive methods, validation ===")
print(summary[["f1", "mean_err", "fp", "fn", "fail_F1<0.8"]].round(4).to_string())

# %% [markdown]
# ## 3. Image confidence: scene-grouped cross-validation
#
# Out-of-fold predictions only: each image is scored by a model that never saw its scene.

# %%
def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def safe_fit(X, y):
    """Logistic model, or a constant rate when the labels hold one class only (logged)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from trustatoms import ConstantModel
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        print(f"  note: only one class in these labels (success rate {y.mean():.2f}); using a constant confidence")
        return ConstantModel(y.mean())
    return make_model().fit(X, y)


def aurc(conf, fail):
    order = np.argsort(-np.asarray(conf), kind="stable")
    f = np.asarray(fail, float)[order]
    return float(np.mean(np.cumsum(f) / np.arange(1, len(f) + 1)))


def within_auroc(df, score, thr):
    vals = []
    for _, q in df.groupby("noise_level"):
        y = (q.f1 >= thr).astype(int)
        if y.nunique() == 2:
            vals.append(roc_auc_score(y, q[score]))
    return float(np.mean(vals)) if vals else np.nan


cv_rows, curves = [], []
for e in ENHANCERS:
    d = adapt[adapt.method == f"{e}+adaptive"].reset_index(drop=True)
    X, y, g = d[FEATURES].to_numpy(float), (d.f1 >= SUCCESS_F1).astype(int).to_numpy(), d.group_id.to_numpy()
    oof = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        model = safe_fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    d["ours"] = oof
    d["agree_only"] = d.agree_f1
    for score in ["base_image_conf", "agree_only", "ours"]:
        row = {"method": f"{e}+adaptive", "score": score}
        for thr in [0.8, 0.95]:
            yy = (d.f1 >= thr).astype(int)
            row[f"AUROC F1<{thr}"] = roc_auc_score(yy, d[score]) if yy.nunique() == 2 else np.nan
            row[f"within F1<{thr}"] = within_auroc(d, score, thr)
            row[f"AURC F1<{thr}"] = aurc(d[score], 1 - yy)
        sel = selective_curve([dict(r, image_confidence=r[score]) for r in d.to_dict("records")])
        for s in sel:
            row[f"fail@{int(s['requested_coverage']*100)}%"] = s["accepted_failure_rate"]
            row[f"yield@{int(s['requested_coverage']*100)}%"] = s["reliable_yield"]
        cv_rows.append(row)
    curves.append(d)
cv = pd.DataFrame(cv_rows).set_index(["method", "score"])
print("=== 3. Image confidence, out-of-fold (scene-grouped 5-fold CV) ===")
print(cv.round(3).to_string())

# %%
fig, axes = plt.subplots(1, len(ENHANCERS), figsize=(5 * len(ENHANCERS), 4), constrained_layout=True)
for ax, d in zip(np.atleast_1d(axes), curves):
    fail = (d.f1 < SUCCESS_F1).to_numpy(float)
    for score, c in [("base_image_conf", "grey"), ("agree_only", "tab:blue"), ("ours", "tab:red")]:
        order = np.argsort(-d[score].to_numpy(), kind="stable")
        risk = np.cumsum(fail[order]) / np.arange(1, len(d) + 1)
        ax.plot(np.arange(1, len(d) + 1) / len(d), risk, c=c, label=score)
    oracle = np.cumsum(np.sort(fail)) / np.arange(1, len(d) + 1)
    ax.plot(np.arange(1, len(d) + 1) / len(d), oracle, "k:", label="oracle")
    ax.set_title(d.method.iloc[0], fontsize=10)
    ax.set_xlabel("coverage (fraction of images accepted)")
    ax.set_ylabel(f"failure rate among accepted (F1<{SUCCESS_F1})")
    ax.legend(fontsize=8)
fig.savefig(FROZEN / "risk_coverage_validation_oof.png", dpi=130)
plt.show()

# %% [markdown]
# ## 4. Freeze: refit on all validation scenes and save

# %%
models = {}
for e in ENHANCERS:
    d = adapt[adapt.method == f"{e}+adaptive"]
    models[e] = safe_fit(d[FEATURES].to_numpy(float), (d.f1 >= SUCCESS_F1).astype(int))
    if hasattr(models[e], "steps"):
        coefs = models[e][-1].coef_[0]
        print(e, "coefficients (standardised):", dict(zip(FEATURES, np.round(coefs, 2))))
joblib.dump(models, FROZEN / "confidence_models.joblib")
pos_unc_fill = float(adapt.median_pos_unc.max())
(FROZEN / "frozen.json").write_text(json.dumps(dict(
    enhancers=ENHANCERS, adaptive_max_unc=best_unc, adaptive_max_disp=best_disp, features=FEATURES,
    success_f1_for_training=SUCCESS_F1, median_pos_unc_fill=pos_unc_fill,
    trained_on="ladder-500 validation split (synthetic)", tolerance_px=TOL,
    note="FROZEN. Do not change after evaluating test or experimental data."), indent=2))
print("\nFrozen settings and models saved to", FROZEN)
