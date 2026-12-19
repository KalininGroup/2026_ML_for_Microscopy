"""Error analysis (descriptive; uses labels ONLY to describe failures that have already occurred, fits nothing).

A) Confident error: model trained only on AsCast (cross-fit) on Q980_9h_AC_Overview_Nital, se_low.
   Predicts ~0 % carbide with std ≈ 0.02 pp; reference 20.9 %.
B) Etching grooves (Nital) in AsCast_Detail_Nital: starter threshold (fitted on Q980) vs. the fold's U-Net.

Usage: python eval/error_analysis.py → figures/error_confident.png, figures/error_nital_grooves.png,
     results/exploration/error_analysis.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion

from reliable_sem.core import Dataset, ThresholdModel, normalize

ROOT = Path(__file__).resolve().parents[1]
ds = Dataset(ROOT / "starter/data/processed")
P = ROOT / "results/seg/subset_v1/preds"
pred = pd.read_csv(ROOT / "results/seg/subset_v1/predictions.csv")
out = {}


def prob(tag, roi, view):
    return np.load(P / f"{tag}__{roi}__{view}.npz")["prob"]


def errmap(ax, img, pm, gt, title):
    g = normalize(img)
    rgb = np.stack([g] * 3, -1) * 0.75
    fp, fn = pm & ~gt, ~pm & gt
    rgb[fp] = [0.95, 0.25, 0.15]; rgb[fn] = [0.15, 0.45, 0.95]
    ax.imshow(rgb, interpolation="nearest"); ax.set_title(title, fontsize=8.5)


def clean(axs):
    for a in np.ravel(axs):
        a.set_xticks([]); a.set_yticks([])


# ---------------------------------------------------------------- A) confident error
roi, tag = "Q980_9h_AC_Overview_Nital", "AsCast"
gt = ds.label(roi)
rows = pred[(pred.roi == roi) & (pred.model_train_set == tag)].set_index("view")
fig = plt.figure(figsize=(15, 6.6))
gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.35])
for i, v in enumerate(("se_low", "bse_low")):
    r = rows.loc[v]
    pm = prob(tag, roi, v)
    ax = [fig.add_subplot(gs[i, j]) for j in range(4)]
    ax[0].imshow(ds.image(roi, v), cmap="gray"); ax[0].set_title(f"{v} (input)", fontsize=9)
    ax[1].imshow(gt, cmap="magma"); ax[1].set_title(f"reference f={gt.mean():.3f}", fontsize=9)
    ax[2].imshow(pm, cmap="magma", vmin=0, vmax=1)
    ax[2].set_title(f"U-Net (AsCast only) f={r.fraction:.3f}\nstd={100 * r.fraction_std:.2f} pp, error {r.error_pp:.1f} pp", fontsize=8.5)
    errmap(ax[3], ds.image(roi, v), pm > 0.5, gt, "red = false carbide, blue = missed carbide")
    clean(ax)
    out[f"confident_{v}"] = {"fraction": float(r.fraction), "ref": float(gt.mean()), "error_pp": float(r.error_pp),
                             "std_pp": float(100 * r.fraction_std), "uncertain_px": float(r.uncertain_px),
                             "member_fractions": r.member_fractions}
ax = fig.add_subplot(gs[:, 4])
for role, mk in (("crossfit", "o"), ("test", "s")):
    d = pred[pred.role == role]
    ax.scatter(100 * d.fraction_std, d.error_pp, s=16, marker=mk, alpha=0.6,
               c=["#257de0" if v.startswith("bse") else "#f47230" for v in d.view], label=role)
c = rows.loc["se_low"]
ax.scatter(100 * c.fraction_std, c.error_pp, s=180, facecolor="none", edgecolor="#b00020", lw=2)
ax.annotate("confident error:\n21 pp with std 0.02 pp", (100 * c.fraction_std, c.error_pp), xytext=(1.5, 24),
            fontsize=8.5, color="#b00020", arrowprops=dict(arrowstyle="->", color="#b00020"))
ax.set_xscale("symlog", linthresh=0.5); ax.axhline(5, color="#666", ls="--", lw=0.8)
ax.set_xlabel("std of the fraction across members (pp)"); ax.set_ylabel("|error| (pp)")
ax.set_title("all subset_v1 predictions\n(blue BSE, orange SE; o cross-fit, □ test)", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.suptitle("Confident failure: all 5 members agree on 'no carbide' → the ensemble std does not detect it",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(ROOT / "figures/error_confident.png", dpi=120); plt.close(fig)
# signals that do reveal it (label-free): absurd fraction compared with the bse_low of the same episode
out["confident_signals"] = {"delta_vs_bse_low_pp": float(100 * abs(rows.loc["se_low"].fraction - rows.loc["bse_low"].fraction)),
                            "note": "the discrepancy with bse_low and a ~0 fraction in an Overview region are label-free signals"}

# ---------------------------------------------------------------- B) Nital grooves
roi = "AsCast_Detail_Nital"
held, train = "AsCast", ["Q980_0h_WC", "Q980_9h_AC"]
tag = "+".join(train)
gt = ds.label(roi)
train_regions = [r for r in ds.regions if r["specimen"] in train]
tm = ThresholdModel("fitted").fit(train_regions, ds.image, ds.label)
Z, c0 = 320, (300, 380)
sl = np.s_[c0[0]:c0[0] + Z, c0[1]:c0[1] + Z]
fig, axes = plt.subplots(2, 4, figsize=(15, 7.8))
res = {}
for i, v in enumerate(("bse_high", "se_high")):
    img = ds.image(roi, v)
    thr = tm.predict(img, v).mask
    un = prob(tag, roi, v) > 0.5
    a = normalize(img)
    # "groove" (label-free proxy): very dark pixels (<5th percentile of the image) in a 6 px band
    # around the edge of the reference mask → ONLY descriptive
    dark = a < np.percentile(a, 5)
    band = binary_dilation(gt, iterations=6) & ~binary_erosion(gt, iterations=6)
    groove = dark & band & ~gt
    fp_thr = thr & ~gt
    res[v] = {"threshold_fraction": float(thr.mean()), "unet_fraction": float(un.mean()), "ref": float(gt.mean()),
              "threshold_error_pp": float(100 * abs(thr.mean() - gt.mean())),
              "unet_error_pp": float(100 * abs(un.mean() - gt.mean())),
              "threshold_params": list(map(str, tm.parameters[v])),
              "groove_px_share": float(groove.mean()),
              "groove_px_called_carbide_threshold": float((groove & thr).sum() / max(1, groove.sum())),
              "groove_px_called_carbide_unet": float((groove & un).sum() / max(1, groove.sum())),
              "threshold_fp_share_of_image": float(fp_thr.mean()), "threshold_fn_share_of_image": float((~thr & gt).mean())}
    r = res[v]
    axes[i, 0].imshow(img[sl], cmap="gray", interpolation="nearest"); axes[i, 0].set_title(f"{v} (zoom {Z} px)", fontsize=9)
    ov = np.stack([a[sl]] * 3, -1) * 0.8
    ov[groove[sl]] = [1.0, 0.85, 0.0]
    axes[i, 1].imshow(ov, interpolation="nearest")
    axes[i, 1].set_title(f"yellow = dark groove next to the edge\n(outside the reference carbide)", fontsize=8.5)
    errmap(axes[i, 2], img[sl], thr[sl], gt[sl],
           f"starter threshold (fitted on Q980): f={r['threshold_fraction']:.2f}\nerror {r['threshold_error_pp']:.0f} pp; "
           f"grooves→carbide {r['groove_px_called_carbide_threshold']:.0%}")
    errmap(axes[i, 3], img[sl], un[sl], gt[sl],
           f"U-Net subset_v1 (fold): f={r['unet_fraction']:.2f}\nerror {r['unet_error_pp']:.1f} pp; "
           f"grooves→carbide {r['groove_px_called_carbide_unet']:.0%}")
clean(axes)
fig.suptitle(f"AsCast_Detail_Nital (ref. f={gt.mean():.2f}). The global threshold keeps the DARKEST pixels (grooves and edges) and misses "
             "the gray carbide (blue):\nthe error is mostly missed carbide, not grooves mistaken for carbide. Red = false carbide.",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(ROOT / "figures/error_nital_grooves.png", dpi=120); plt.close(fig)
out["nital_grooves"] = res
(ROOT / "results/exploration/error_analysis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
print(json.dumps(out, indent=1, default=str))
