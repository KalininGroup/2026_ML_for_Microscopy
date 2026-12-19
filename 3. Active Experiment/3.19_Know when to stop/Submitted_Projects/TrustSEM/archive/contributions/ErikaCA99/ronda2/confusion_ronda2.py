"""Round 2, extra: where carbide and matrix look alike, in each of the 48 images (12 regions x 4 views).

Usage:
  python confusion_ronda2.py --processed RUTA/processed --out figuras_listas --tables tablas

Descriptive only. For every image we take the expert mask ONLY TO LOOK: we compare the grey levels of carbide pixels with
those of matrix pixels, find the single grey-level threshold that would separate them best (balanced accuracy), and mark the
pixels that stay on the wrong side. This is not a model and nothing here is tuned or evaluated on held-out data.
Two versions: raw pixels, and pixels after a light Gaussian blur (sigma = 2 px) that removes most of the noise, so the
remaining confusion is structure and not speckle. Reads only processed/ (from data/processed_data.zip). Runs no model.
Needs numpy, scipy, pandas, matplotlib, Pillow.
Data: HCCI SEM dataset v1, Bachmann, Stiefel, Mueller, Muecklich, Zenodo 10.5281/zenodo.21931379, CC BY 4.0.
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
from scipy import ndimage as ndi

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "figure.dpi": 100, "pdf.fonttype": 42,
})
W = 7.1
SPEC = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]
SPEC_LABEL = {"AsCast": "AsCast", "Q980_0h_WC": "Q980 0 h WC", "Q980_9h_AC": "Q980 9 h AC"}
VIEWS = ["bse_low", "bse_high", "se_low", "se_high"]
VIEW_LABEL = {"bse_low": "BSE low dwell", "bse_high": "BSE high dwell", "se_low": "SE low dwell", "se_high": "SE high dwell"}
CREDIT = "Data: HCCI SEM dataset v1 (Bachmann et al., Zenodo 10.5281/zenodo.21931379, CC BY 4.0). Crops 1024x1024 px."
SIGMA = 2.0
NEAR = 8  # px from the mask edge


def pretty(roi):
    p = roi.split("_")
    return f"{p[-2]} · {p[-1]}"


def best_threshold(v, mask):
    """Best single grey-level cut by balanced accuracy, either polarity. v uint8-like (0..255)."""
    q = np.clip(np.rint(v), 0, 255).astype(np.int32)
    hc = np.bincount(q[mask], minlength=256).astype(np.float64)
    hm = np.bincount(q[~mask], minlength=256).astype(np.float64)
    fc = np.cumsum(hc) / hc.sum()  # P(carbide <= t)
    fm = np.cumsum(hm) / hm.sum()  # P(matrix <= t)
    ba_dark = 0.5 * (fc + (1 - fm))  # predict carbide if value <= t
    ba_bright = 1 - ba_dark  # predict carbide if value > t
    t_d, t_b = int(ba_dark.argmax()), int(ba_bright.argmax())
    if ba_dark[t_d] >= ba_bright[t_b]:
        return "darker", t_d, float(ba_dark[t_d]), q
    return "brighter", t_b, float(ba_bright[t_b]), q


def pred_carbide(q, pol, t):
    return q <= t if pol == "darker" else q > t


def analyse(img, mask, near):
    rows = {}
    c = img[mask].astype(np.float32); m = img[~mask].astype(np.float32)
    mc, mm = float(np.median(c)), float(np.median(m))
    sc = float(np.median(np.abs(c - mc)) * 1.4826); sm = float(np.median(np.abs(m - mm)) * 1.4826)
    rows.update(carbide_median=mc, matrix_median=mm, matrix_minus_carbide=mm - mc,
                spread_carbide=sc, spread_matrix=sm, separation_d=(mm - mc) / np.sqrt(0.5 * (sc ** 2 + sm ** 2) + 1e-9))
    out = {}
    for name, a in (("raw", img.astype(np.float32)), ("smooth", ndi.gaussian_filter(img.astype(np.float32), SIGMA))):
        pol, t, ba, q = best_threshold(a, mask)
        pc = pred_carbide(q, pol, t)
        miss = mask & ~pc  # carbide pixels that look like matrix
        false = ~mask & pc  # matrix pixels that look like carbide
        rows.update({f"ba_{name}": ba, f"polarity_{name}": pol, f"threshold_{name}": t,
                     f"carbide_looks_like_matrix_pct_{name}": 100 * miss.sum() / mask.sum(),
                     f"matrix_looks_like_carbide_pct_{name}": 100 * false.sum() / (~mask).sum()})
        if name == "smooth":
            out["miss"], out["false"] = miss, false
            err = miss | false
            rows["confused_within_near_edge_pct"] = 100 * (err & near).sum() / max(err.sum(), 1)
    rows["near_edge_area_pct"] = 100 * near.mean()
    return rows, out


def edge_zone(mask):
    d_in = ndi.distance_transform_edt(mask)
    d_out = ndi.distance_transform_edt(~mask)
    return np.where(mask, d_in, d_out) <= NEAR


def load(processed):
    idx = json.loads((processed / "index.json").read_text())
    regs = []
    for reg in idx["regions"]:
        roi = reg["roi"]
        regs.append({"roi": roi, "spec": reg["specimen"], "views": reg["views"],
                     "im": {v: np.load(processed / "images" / f"{roi}__{v}.npy") for v in VIEWS},
                     "mask": np.load(processed / "labels" / f"{roi}.npy").astype(bool)})
    return regs


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def wrap(s, n=150):
    return "\n".join(textwrap.wrap(s, n))


def fig_specimen(regs, df, sp, out):
    rs = sorted([r for r in regs if r["spec"] == sp], key=lambda r: ["Detail_Nital", "Detail_Vilella", "Overview_Nital", "Overview_Vilella"].index("_".join(r["roi"].split("_")[-2:])))
    fig, axes = plt.subplots(4, 4, figsize=(W, W * 1.12))
    for i, r in enumerate(rs):
        near = edge_zone(r["mask"])
        for j, v in enumerate(VIEWS):
            ax = axes[i, j]
            img = r["im"][v].astype(np.float32)
            _, o = analyse(img, r["mask"], near)
            base = 0.25 + 0.5 * np.clip(img, 0, 255) / 255.0
            rgb = np.dstack([base] * 3)
            rgb[o["miss"]] = 1.0  # carbide pixel that looks like matrix
            rgb[o["false"]] = 0.0  # matrix pixel that looks like carbide
            ax.imshow(rgb, interpolation="antialiased")
            ax.contour(r["mask"].astype(float), levels=[0.5], colors="#0072B2", linewidths=0.45)
            ax.set_xticks([]); ax.set_yticks([])
            row = df[(df.roi == r["roi"]) & (df.view == v)].iloc[0]
            ax.text(0.02, 0.02, f"BA {row.ba_smooth:.2f}", transform=ax.transAxes, fontsize=6, color="white",
                    bbox=dict(facecolor="black", alpha=0.65, pad=1.2, lw=0), va="bottom", ha="left")
            if i == 0:
                ax.set_title(VIEW_LABEL[v])
            if j == 0:
                ax.set_ylabel(pretty(r["roi"]), fontsize=7)
    fig.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, fc="white", ec="k", lw=0.5, label="carbide pixel that looks like matrix"),
        plt.Rectangle((0, 0), 1, 1, fc="black", ec="k", lw=0.5, label="matrix pixel that looks like carbide"),
        plt.Line2D([0], [0], color="#0072B2", lw=1, label="expert-mask outline")],
        loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.045))
    fig.text(0.01, 0.995, f"{SPEC_LABEL[sp]}: where carbide and matrix look alike (all four views)", fontsize=8.5, weight="bold", va="top")
    fig.text(0.01, 0.006, wrap("Image dimmed to mid-grey so white and black marks stand out. After a light blur (sigma 2 px), the single grey-level cut that "
                               "best separates carbide from matrix in that image is applied; marks show pixels left on the wrong side. BA = balanced accuracy of that "
                               "cut (1 = fully separable, 0.5 = no better than chance). Expert masks are approximate and were used only to look. " + CREDIT, 175),
             fontsize=5.4, color="#444", va="bottom")
    fig.tight_layout(rect=(0, 0.095, 1, 0.97))
    save(fig, out, f"fig_confusion_{sp}_all_views")


def fig_summary(df, out):
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.9))
    cols = {"bse_low": "#222222", "bse_high": "#777777", "se_low": "#C0392B", "se_high": "#E8A09A"}
    mk = {"bse_low": "o", "bse_high": "s", "se_low": "^", "se_high": "v"}
    for k, (ycol, title, ylab) in enumerate([("ba_raw", "A  Raw pixels", "balanced accuracy of best cut"),
                                              ("ba_smooth", "B  After blur (sigma 2 px)", "balanced accuracy of best cut"),
                                              ("confused_within_near_edge_pct", "C  Confusion near the carbide edge", "share of confused pixels (%)")]):
        ax = axes[k]
        for j, v in enumerate(VIEWS):
            d = df[df.view == v]
            x = j + np.linspace(-0.18, 0.18, len(d))
            ax.scatter(x, d[ycol], s=14, c=cols[v], marker=mk[v], edgecolors="k", linewidths=0.3, zorder=3)
            ax.hlines(d[ycol].median(), j - 0.3, j + 0.3, colors="k", lw=1.1, zorder=4)
        ax.set_xticks(range(4)); ax.set_xticklabels([VIEW_LABEL[v].replace(" dwell", "\ndwell") for v in VIEWS])
        ax.set_title(title, loc="left", weight="bold"); ax.set_ylabel(ylab)
        ax.grid(axis="y", color="#e5e5e5", lw=0.5); ax.spines[["top", "right"]].set_visible(False)
        if ycol.startswith("ba"):
            ax.axhline(0.5, color="#888", lw=0.6, ls="--"); ax.set_ylim(0.45, 1.01)
        else:
            base = df.near_edge_area_pct.median()
            ax.axhline(base, color="#888", lw=0.6, ls="--"); ax.set_ylim(0, 100)
            ax.text(-0.45, base + 2.5, f"edge zone (<= {NEAR} px) = {base:.0f}% of the image", ha="left", fontsize=5.6, color="#555")
    fig.suptitle("How alike carbide and matrix look, per view (12 regions, one dot each; bar = median)", x=0.01, ha="left", fontsize=8.5, weight="bold")
    fig.text(0.01, 0.005, wrap("Dashed line in A and B: chance (0.5); in C: share of the image lying within the edge zone, so points above it mean the confusion concentrates near the carbide edge. "
                               "Expert masks used only to look; no model. " + CREDIT, 170), fontsize=5.4, color="#444", va="bottom")
    fig.tight_layout(rect=(0, 0.075, 1, 0.93))
    save(fig, out, "fig_confusion_summary_by_view")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True); ap.add_argument("--out", default="figuras_listas"); ap.add_argument("--tables", default="tablas")
    a = ap.parse_args()
    regs = load(Path(a.processed)); out = Path(a.out); tab = Path(a.tables); tab.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in regs:
        near = edge_zone(r["mask"])
        for v in VIEWS:
            d, _ = analyse(r["im"][v], r["mask"], near)
            rows.append({"roi": r["roi"], "specimen": r["spec"], "view": v, **d})
    df = pd.DataFrame(rows)
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(3)
    df.to_csv(tab / "table_carbide_matrix_confusion_by_image.csv", index=False)
    summ = df.groupby("view")[["separation_d", "ba_raw", "ba_smooth", "carbide_looks_like_matrix_pct_smooth",
                               "matrix_looks_like_carbide_pct_smooth", "confused_within_near_edge_pct", "near_edge_area_pct"]].median().round(3)
    summ.to_csv(tab / "table_carbide_matrix_confusion_median_by_view.csv")
    print(summ.to_string())
    for sp in SPEC:
        fig_specimen(regs, df, sp, out)
    fig_summary(df, out)
    print("ok")


if __name__ == "__main__":
    main()
