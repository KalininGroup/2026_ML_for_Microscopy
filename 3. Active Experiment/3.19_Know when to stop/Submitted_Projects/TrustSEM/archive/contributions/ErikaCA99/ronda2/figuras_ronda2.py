"""Round 2 figures (visual evidence) for challenge 3.19, TrustSEM.

Usage (from any folder):
  python figuras_ronda2.py --processed RUTA/processed --repo RUTA/TrustSEM --out figuras_listas

Reads only: processed/ (images, labels, index.json from data/processed_data.zip),
benchmark/results/externo_B_baja|alta/filas.csv (already produced predictions) and
data/kv_examples/. It does NOT run any model or evaluation. Nothing here is tuned.
Needs numpy, pandas, matplotlib, Pillow. Writes PNG (300 dpi) + PDF per figure and two CSV files.
Data: HCCI SEM dataset, Bachmann, Stiefel, Mueller, Muecklich, Zenodo 10.5281/zenodo.21931379, CC BY 4.0.
"""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "figure.dpi": 100,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})
W = 7.1  # inches: full width of an A4 page with margins (about 180 mm)
SPEC = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]
SPEC_LABEL = {"AsCast": "AsCast", "Q980_0h_WC": "Q980 0 h WC", "Q980_9h_AC": "Q980 9 h AC"}
ORDER = ["Detail_Nital", "Detail_Vilella", "Overview_Nital", "Overview_Vilella"]
CREDIT = "Data: HCCI SEM dataset v1 (Bachmann et al., Zenodo 10.5281/zenodo.21931379, CC BY 4.0). Crops 1024x1024 px."


def pretty(roi):
    p = roi.split("_")
    return f"{p[-2]} · {p[-1]}"


def contrast(a):
    return float(np.percentile(a, 99) - np.percentile(a, 1))


def noise(a):
    d = np.abs(np.diff(a.astype(np.float32), axis=1))
    return float(np.median(d) / np.sqrt(2))


def auc_dark(img, mask):
    """P(a random carbide pixel is darker than a random matrix pixel); 0.5 = no separation."""
    rng = np.random.default_rng(0)
    c = img[mask].astype(np.float32); m = img[~mask].astype(np.float32)
    c = rng.choice(c, size=min(20000, c.size), replace=False)
    m = rng.choice(m, size=min(20000, m.size), replace=False)
    allv = np.concatenate([c, m]); ranks = allv.argsort().argsort() + 1.0
    # ties get ordinal ranks; fine at this size for a descriptive number
    u = ranks[: c.size].sum() - c.size * (c.size + 1) / 2
    return 1.0 - u / (c.size * m.size)


def outline(ax, mask, lw=0.5):
    ax.contour(mask.astype(float), levels=[0.5], colors="black", linewidths=lw * 2.4)
    ax.contour(mask.astype(float), levels=[0.5], colors="white", linewidths=lw)


def show(ax, img):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="antialiased")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)


def to_gray_png(path):
    """The figures are pure grey: store them as 8-bit greyscale PNG (about a third of the size, no loss)."""
    im = Image.open(path).convert("RGB"); a = np.asarray(im)
    if np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2]):
        Image.fromarray(a[..., 0], "L").save(path, dpi=(300, 300))


def save(fig, out, name):
    for t in fig.texts:  # wrap the small footers so they never run off the page
        if t.get_fontsize() < 6.1 and t.get_position()[1] < 0.05:
            t.set_text("\n".join(textwrap.fill(line, 150) for line in t.get_text().split("\n")))
    fig.savefig(out / f"{name}.png", dpi=300, facecolor="white")
    to_gray_png(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def load(processed):
    idx = json.loads((processed / "index.json").read_text())
    R = {}
    for reg in idx["regions"]:
        roi = reg["roi"]
        R[roi] = {
            "spec": reg["specimen"], "views": reg["views"],
            "im": {v: np.load(processed / "images" / f"{roi}__{v}.npy") for v in ["bse_low", "bse_high", "se_low", "se_high"]},
            "mask": np.load(processed / "labels" / f"{roi}.npy").astype(bool),
        }
    return R


def dwell_txt(reg):
    lo = reg["views"]["bse_low"]["dwell_s"] * 1e6; hi = reg["views"]["bse_high"]["dwell_s"] * 1e6
    return f"low {lo:g} µs / high {hi:g} µs"


# ---------------------------------------------------------------- A: 12 regions, 3 per specimen figure
def fig_pairs(R, out):
    for sp in SPEC:
        rois = [f"{sp}_{o}" for o in ORDER]
        s = 2.05
        fig = plt.figure(figsize=(W, 4 * (s + 0.12) + 0.75))
        cols = ["BSE, low dwell", "BSE, high dwell", "BSE, high dwell + expert-mask outline"]
        left = 0.62
        for r, roi in enumerate(rois):
            reg = R[roi]
            top = 0.40 + r * (s + 0.12)
            for c in range(3):
                ax = fig.add_axes([(left + c * (s + 0.06)) / W, 1 - (top + s) / fig.get_figheight(), s / W, s / fig.get_figheight()])
                img = reg["im"]["bse_low" if c == 0 else "bse_high"]
                show(ax, img)
                if c == 2:
                    outline(ax, reg["mask"])
                if r == 0:
                    ax.set_title(cols[c], fontsize=7, pad=3)
                if c == 0:
                    ax.set_ylabel(f"{pretty(roi)}\ncarbide {100*reg['mask'].mean():.1f} %\n{dwell_txt(reg)}", fontsize=6.5, labelpad=4)
        fig.text(0.01, 0.995, f"{SPEC_LABEL[sp]}: BSE views and expert carbide mask", fontsize=8.5, weight="bold", va="top")
        fig.text(0.01, 0.006, CREDIT + " Expert masks are approximate.", fontsize=5.8, color="#444")
        save(fig, out, f"fig_regions_{sp}_bse_low_high_mask")


# ---------------------------------------------------------------- B: representative examples
def examples_table(repo):
    U = repo / "benchmark" / "results"
    b = pd.read_csv(U / "externo_B_baja" / "filas.csv")
    a = pd.read_csv(U / "externo_B_alta" / "filas.csv")
    m = b[["specimen", "roi", "fraction", "verdad", "error_pp"]].merge(a[["roi", "fraction", "error_pp"]], on="roi", suffixes=("_low", "_high"))
    m["gain_pp"] = m.error_pp_low - m.error_pp_high  # >0: the expensive view reduced the error
    return m


def fig_examples(R, m, out):
    cats = [
        ("Close to truth (cheap-view error below 1 pp)", m.sort_values("error_pp_low").head(2).roi.tolist()),
        ("Large error with the cheap view", m.sort_values("error_pp_low", ascending=False).head(2).roi.tolist()),
        ("High dwell reduced the error most", m.sort_values("gain_pp", ascending=False).head(2).roi.tolist()),
        ("High dwell increased the error most", m.sort_values("gain_pp").head(2).roi.tolist()),
    ]
    rows = []
    s = 1.62; hdr = 0.24; capH = 0.34; gap = 0.14; left = 0.1
    H = 4 * (hdr + capH + s + gap) + 0.75
    fig = plt.figure(figsize=(W, H))
    for r, (name, rois) in enumerate(cats):
        top = 0.42 + r * (hdr + capH + s + gap)
        fig.text(left / W, 1 - top / H, name, fontsize=7.8, weight="bold", va="top")
        for e, roi in enumerate(rois):
            row = m[m.roi == roi].iloc[0]; reg = R[roi]
            x0 = left + e * (2 * s + 0.04 + 0.2)
            for c in range(2):
                ax = fig.add_axes([(x0 + c * (s + 0.04)) / W, 1 - (top + hdr + capH + s) / H, s / W, s / H])
                show(ax, reg["im"]["bse_low" if c == 0 else "bse_high"])
                outline(ax, reg["mask"], lw=0.45)
            fig.text(x0 / W, 1 - (top + hdr + 0.01) / H, f"{SPEC_LABEL[reg['spec']]} · {pretty(roi)}", fontsize=6.8, weight="bold", va="top")
            fig.text(x0 / W, 1 - (top + hdr + 0.15) / H,
                     f"true {100*row.verdad:.1f} %  |  cheap {100*row.fraction_low:.1f} (err {row.error_pp_low:.1f})  |  "
                     f"expensive {100*row.fraction_high:.1f} (err {row.error_pp_high:.1f})", fontsize=5.9, va="top")
            rows.append({"category": name, "roi": roi, "true_pct": round(100 * row.verdad, 1),
                         "cheap_pred_pct": round(100 * row.fraction_low, 1), "cheap_err_pp": round(row.error_pp_low, 1),
                         "expensive_pred_pct": round(100 * row.fraction_high, 1), "expensive_err_pp": round(row.error_pp_high, 1)})
    fig.text(0.01, 0.006,
             "Left tile of each pair: BSE low dwell (cheap view); right tile: BSE high dwell (expensive view, about 25x cost). White/black line = expert-mask outline (approximate).\n"
             "Numbers: carbide fraction in %, absolute error in percentage points, from the held-out predictions of the pixel forest (benchmark/results/externo_B_baja and externo_B_alta).\n"
             + CREDIT, fontsize=5.5, color="#444", va="bottom")
    fig.text(0.01, 0.995, "Representative regions: close, far, and what the expensive view changed", fontsize=8.5, weight="bold", va="top")
    save(fig, out, "fig_examples_hits_misses_dwell")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C: 5, 10, 20 kV
def kv_data(repo):
    d = repo / "data" / "kv_examples"
    D = {}
    for sp in SPEC:
        D[sp] = {"mask": np.array(Image.open(d / f"{sp}_expert_mask.png").convert("L")) > 127}
        for kv in (5, 10, 20):
            D[sp][kv] = np.array(Image.open(d / f"{sp}_BSE_{kv}kV.png").convert("L"))
    return D


def pick_window(mask, size=256):
    best, pos = -1, (0, 0)
    gy, gx = np.gradient(mask.astype(float))
    edge = (np.hypot(gx, gy) > 0)
    for y in range(0, mask.shape[0] - size + 1, 32):
        for x in range(0, mask.shape[1] - size + 1, 32):
            frac = mask[y:y + size, x:x + size].mean()
            if 0.3 <= frac <= 0.7:
                sc = edge[y:y + size, x:x + size].sum()
                if sc > best:
                    best, pos = sc, (y, x)
    return pos


def fig_kv(D, out):
    stats = []
    s = 1.5
    fig = plt.figure(figsize=(W, 3 * (s + 0.14) + 0.65))
    H = fig.get_figheight(); win = {}
    for r, sp in enumerate(SPEC):
        top = 0.38 + r * (s + 0.14)
        y0, x0 = pick_window(D[sp]["mask"]); win[sp] = (y0, x0)
        for c, key in enumerate([5, 10, 20, "mask"]):
            ax = fig.add_axes([(0.55 + c * (s + 0.05)) / W, 1 - (top + s) / H, s / W, s / H])
            img = D[sp]["mask"].astype(np.uint8) * 255 if key == "mask" else D[sp][key]
            show(ax, img)
            ax.add_patch(plt.Rectangle((x0, y0), 256, 256, fill=False, ec="white", lw=1.1))
            ax.add_patch(plt.Rectangle((x0, y0), 256, 256, fill=False, ec="black", lw=0.4))
            if r == 0:
                ax.set_title(f"BSE {key} kV" if key != "mask" else "Expert mask (white = carbide)", fontsize=7, pad=3)
            if c == 0:
                ax.set_ylabel(f"{SPEC_LABEL[sp]}\ncarbide {100*D[sp]['mask'].mean():.1f} %", fontsize=6.8, labelpad=3)
            if key != "mask":
                a = D[sp][key]; mk = D[sp]["mask"]
                stats.append({"specimen": sp, "kV": key, "contrast_p99_p1": round(contrast(a), 1), "noise_est": round(noise(a), 2),
                               "mean_grey_in_mask": round(float(a[mk].mean()), 1), "mean_grey_outside_mask": round(float(a[~mk].mean()), 1),
                               "auc_carbide_darker": round(auc_dark(a, mk), 3)})
    fig.suptitle("BSE at 5, 10 and 20 kV: same field and settings (high dwell, Vilella, 5000x)", fontsize=8, weight="bold", x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.007, "Square = 256x256 px window enlarged in the next figure. Different acquisitions of the same fields, not independent samples.\n" + CREDIT,
             fontsize=5.6, color="#444")
    save(fig, out, "fig_kv_overview_5_10_20kV")

    # zoom
    s = 1.5
    fig = plt.figure(figsize=(W, 3 * (s + 0.14) + 0.65)); H = fig.get_figheight()
    for r, sp in enumerate(SPEC):
        y0, x0 = win[sp]; top = 0.38 + r * (s + 0.14)
        for c, key in enumerate([5, 10, 20, "mask"]):
            ax = fig.add_axes([(0.55 + c * (s + 0.05)) / W, 1 - (top + s) / H, s / W, s / H])
            img = D[sp]["mask"].astype(np.uint8) * 255 if key == "mask" else D[sp][key]
            show(ax, img[y0:y0 + 256, x0:x0 + 256])
            if key != "mask":
                outline(ax, D[sp]["mask"][y0:y0 + 256, x0:x0 + 256], lw=0.4)
            if r == 0:
                ax.set_title(f"BSE {key} kV + mask outline" if key != "mask" else "Expert mask", fontsize=7, pad=3)
            if c == 0:
                ax.set_ylabel(f"{SPEC_LABEL[sp]}\nwindow at (x={x0}, y={y0})", fontsize=6.6, labelpad=3)
    fig.suptitle("Zoom on a carbide edge at 5, 10 and 20 kV (256x256 px, same window in each row)", fontsize=8, weight="bold", x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.007, "White/black line = expert-mask outline, approximate. Windows chosen automatically where the mask edge is longest (about half carbide).\n" + CREDIT,
             fontsize=5.6, color="#444")
    save(fig, out, "fig_kv_zoom_edges_5_10_20kV")
    return pd.DataFrame(stats)


# ---------------------------------------------------------------- D: SE vs BSE
def fig_se_bse(R, out):
    rois = [f"{sp}_Detail_Vilella" for sp in SPEC]
    views = ["se_low", "se_high", "bse_low", "bse_high"]
    names = ["SE, low dwell", "SE, high dwell", "BSE, low dwell", "BSE, high dwell"]
    s = 1.55
    fig = plt.figure(figsize=(W, 3 * (s + 0.14) + 0.65)); H = fig.get_figheight()
    for r, roi in enumerate(rois):
        reg = R[roi]; top = 0.38 + r * (s + 0.14)
        for c, v in enumerate(views):
            ax = fig.add_axes([(0.62 + c * (s + 0.06)) / W, 1 - (top + s) / H, s / W, s / H])
            show(ax, reg["im"][v])
            outline(ax, reg["mask"], lw=0.35)
            if r == 0:
                ax.set_title(names[c], fontsize=7, pad=3)
            if c == 0:
                ax.set_ylabel(f"{SPEC_LABEL[reg['spec']]}\n{pretty(roi)}\ncarbide {100*reg['mask'].mean():.1f} %", fontsize=6.6, labelpad=3)
    fig.suptitle("SE and BSE of the same fields (Detail, Vilella etch)", fontsize=8, weight="bold", x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.007, "Same display range (0-255) in every tile; white/black line = expert-mask outline, approximate.\nIn the Task 1 check these three regions had SE/BSE shifts of 0-3 px. " + CREDIT,
             fontsize=5.5, color="#444")
    save(fig, out, "fig_se_vs_bse_detail_vilella")

    # histograms inside / outside mask
    fig, axs = plt.subplots(3, 4, figsize=(W, 4.6), sharey="row")
    for r, roi in enumerate(rois):
        reg = R[roi]
        for c, v in enumerate(views):
            ax = axs[r, c]; img = reg["im"][v]; mk = reg["mask"]
            bins = np.linspace(0, 255, 52)
            ax.hist(img[~mk].ravel(), bins=bins, density=True, histtype="step", color="#777777", lw=1.0, ls="--", label="outside mask (matrix)")
            ax.hist(img[mk].ravel(), bins=bins, density=True, histtype="step", color="black", lw=1.0, label="inside mask (carbide)")
            ax.set_xlim(0, 255)
            ax.set_xlabel("grey level" if r == 2 else "")
            ax.text(0.97, 0.97, f"P(carbide darker) = {auc_dark(img, mk):.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=6)
            if r == 0:
                ax.set_title(names[c], fontsize=7)
            if c == 0:
                ax.set_ylabel(f"{SPEC_LABEL[reg['spec']]}\ndensity", fontsize=6.6)
            for sp_ in ("top", "right"):
                ax.spines[sp_].set_visible(False)
    for r in range(3):
        top = max(ax.dataLim.ymax for ax in axs[r]) * 1.3
        for ax in axs[r]:
            ax.set_ylim(0, top)
    h, l = axs[0, 3].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 0.985))
    fig.suptitle("Grey levels inside and outside the expert mask, SE and BSE", fontsize=8, weight="bold", x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.005, "P(carbide darker) = probability that a random carbide pixel is darker than a random matrix pixel (0.5 = the two overlap completely). "
             "Spikes at 0 or 255 are saturated pixels. Same three regions as the previous figure. " + CREDIT, fontsize=5.4, color="#444")
    fig.tight_layout(rect=(0, 0.075, 1, 0.97))
    save(fig, out, "fig_se_vs_bse_grey_histograms")


def export_video_tiles(R, out):
    """Clean single tiles at native 1024x1024 for the video editor: no text, no title."""
    for roi in ["AsCast_Detail_Nital", "Q980_0h_WC_Detail_Nital", "Q980_9h_AC_Overview_Vilella"]:
        reg = R[roi]
        for name, img, ol in [("bse_low", reg["im"]["bse_low"], False), ("bse_high", reg["im"]["bse_high"], False),
                              ("bse_high_outline", reg["im"]["bse_high"], True)]:
            fig = plt.figure(figsize=(10.24, 10.24), dpi=100)
            ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            if ol:
                outline(ax, reg["mask"], lw=0.9)
            fig.savefig(out / f"fig_video_{roi}_{name}.png", dpi=100)
            to_gray_png(out / f"fig_video_{roi}_{name}.png")
            plt.close(fig)
    print("wrote video tiles")


def auc_table(R):
    rows = []
    for roi, reg in R.items():
        row = {"roi": roi, "specimen": reg["spec"]}
        for v in ["bse_low", "bse_high", "se_low", "se_high"]:
            row[f"auc_carbide_darker_{v}"] = round(auc_dark(reg["im"][v], reg["mask"]), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True, type=Path)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--out", default="figuras_listas", type=Path)
    ap.add_argument("--tables", default=None, type=Path, help="folder for CSV tables (default: --out)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tab = a.tables or a.out
    tab.mkdir(parents=True, exist_ok=True)
    R = load(a.processed)
    fig_pairs(R, a.out)
    m = examples_table(a.repo)
    fig_examples(R, m, a.out).to_csv(tab / "table_representative_examples.csv", index=False)
    D = kv_data(a.repo)
    fig_kv(D, a.out)[["specimen", "kV", "contrast_p99_p1", "noise_est", "mean_grey_in_mask", "mean_grey_outside_mask", "auc_carbide_darker"]].to_csv(tab / "table_kv_descriptive.csv", index=False)
    fig_se_bse(R, a.out)
    export_video_tiles(R, a.out)
    auc_table(R).to_csv(tab / "table_se_bse_separability_by_region.csv", index=False)


if __name__ == "__main__":
    main()
