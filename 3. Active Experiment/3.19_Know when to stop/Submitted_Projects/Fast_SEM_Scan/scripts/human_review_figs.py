"""Diagnostic figures for a human look at held-out errors (seed 0 outer models).

Evaluator-only: uses held-out masks after E1, for diagnosis. Nothing here feeds a
setting; any change prompted by these figures must be logged as a deviation.

Writes results/human_review/*.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "cache" / "probs"
OUT = ROOT / "results" / "human_review"

PALETTE = {
    "Austenite (as-cast)": (0, 0, 255),
    "Fresh martensite (as-cast)": (0, 255, 255),
    "Eutectic carbide (target)": (255, 0, 255),
    "Tempered mart. + sec. carbides": (135, 100, 65),
    "Secondary carbides": (0, 255, 0),
    "Tempered martensite": (255, 255, 0),
    "Retained austenite": (247, 148, 29),
}
INDEX = {r["roi"]: r for r in json.loads((DATA / "index.json").read_text())["regions"]}
WIN = 256


def image(roi, view):
    im = np.load(DATA / "images" / f"{roi}__{view}.npy").astype(float)
    lo, hi = np.percentile(im, [1, 99])
    return np.clip((im - lo) / (hi - lo + 1e-9), 0, 1)


def label(roi):
    return np.load(DATA / "labels" / f"{roi}.npy").astype(bool)


def pred(roi, view):
    spec = INDEX[roi]["specimen"]
    return np.load(CACHE / f"outer_{spec}" / "seed0" / f"{roi}__{view}.npy").astype(float) > 0.5


def classes(roi):
    r = INDEX[roi]
    top, left, h, w = r["crop_yxhw"]
    fid = r["views"]["bse_low"]["file_id"]
    return np.asarray(Image.open(RAW / f"Masks/{fid}_Mask.png").convert("RGB"))[top : top + h, left : left + w]


def error_map(p, y):
    """dark grey = matrix (agree), light grey = carbide (agree), red = false carbide, blue = missed carbide."""
    out = np.zeros(p.shape + (3,))
    out[~p & ~y] = (0.15, 0.15, 0.15)
    out[p & y] = (0.80, 0.80, 0.80)
    out[p & ~y] = (0.90, 0.10, 0.10)
    out[~p & y] = (0.15, 0.45, 1.00)
    return out


def best_window(score):
    s = ndi.uniform_filter(score.astype(float), WIN, mode="constant")
    h = WIN // 2
    s[:h], s[-h:], s[:, :h], s[:, -h:] = 0, 0, 0, 0
    cy, cx = np.unravel_index(np.argmax(s), s.shape)
    return slice(cy - h, cy + h), slice(cx - h, cx + h)


def pp(x):
    return 100 * x.mean()


def frame(ax, im, title, cmap="gray"):
    ax.imshow(im, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])


def legend_err(fig, loc="lower center"):
    fig.legend(
        handles=[
            Patch(color=(0.80, 0.80, 0.80), label="carbide, correct"),
            Patch(color=(0.15, 0.15, 0.15), label="matrix, correct"),
            Patch(color=(0.90, 0.10, 0.10), label="false carbide"),
            Patch(color=(0.15, 0.45, 1.00), label="missed carbide"),
        ],
        loc=loc, ncol=4, fontsize=8, frameon=False, title="prediction vs reference", title_fontsize=8,
    )


def fig_se_failure(roi="AsCast_Overview_Nital"):
    y, rgb = label(roi), classes(roi)
    p_b, p_s = pred(roi, "bse_low"), pred(roi, "se_low")
    fp = p_s & ~y
    shares = {n: 100 * (fp & np.all(rgb == c, -1)).sum() / fp.sum() for n, c in PALETTE.items()}
    shares = {n: v for n, v in shares.items() if v >= 1}
    area = {n: 100 * np.all(rgb == c, -1).mean() for n, c in PALETTE.items()}
    win = best_window(fp)
    fig, axes = plt.subplots(2, 5, figsize=(17, 9.2))
    for row, sl in enumerate([(slice(None), slice(None)), win]):
        a = axes[row]
        tag = "full 1024 px crop" if row == 0 else f"zoom {WIN} px (most false carbide)"
        frame(a[0], image(roi, "bse_low")[sl], f"bse_low image\n{tag}")
        frame(a[1], image(roi, "se_low")[sl], f"se_low image\n{tag}")
        a[2].imshow(rgb[sl], interpolation="nearest"), a[2].set_xticks([]), a[2].set_yticks([])
        a[2].set_title("reference: 7-class mask", fontsize=9)
        frame(a[3], error_map(p_b[sl], y[sl]), f"bse_low prediction\nerror {pp(p_b) - pp(y):+.1f} pp")
        frame(a[4], error_map(p_s[sl], y[sl]), f"se_low prediction\nerror {pp(p_s) - pp(y):+.1f} pp")
        if row == 0:
            for r in (a[3], a[4]):
                r.add_patch(plt.Rectangle((win[1].start, win[0].start), WIN, WIN, fill=False, ec="yellow", lw=1.2))
    txt = "; ".join(f"{n} {v:.0f}% (that class is {area[n]:.0f}% of the area)"
                    for n, v in sorted(shares.items(), key=lambda kv: -kv[1]))
    fig.suptitle(f"{roi}: se_low's false carbide pixels fall on: {txt}", fontsize=10)
    present = [Patch(color=np.array(c) / 255, label=n) for n, c in PALETTE.items() if area[n] > 0]
    fig.legend(handles=present, loc="lower left", ncol=len(present), fontsize=8, frameon=False,
               title="7-class mask", title_fontsize=8)
    legend_err(fig, loc="lower right")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95), h_pad=2.5)
    fig.savefig(OUT / "1_se_failure_AsCast_Overview_Nital.png", dpi=110)
    plt.close(fig)


def fig_opposite_signs(rois=("AsCast_Detail_Vilella", "Q980_9h_AC_Overview_Nital")):
    fig, axes = plt.subplots(len(rois), 4, figsize=(15, 9.4))
    for a, roi in zip(axes, rois):
        y = label(roi)
        p_b, p_s = pred(roi, "bse_low"), pred(roi, "se_low")
        frame(a[0], image(roi, "bse_low"), f"{roi}\nbse_low image")
        frame(a[1], image(roi, "se_low"), "se_low image")
        for ax, p, v in ((a[2], p_b, "bse_low"), (a[3], p_s, "se_low")):
            fp, fn = p & ~y, ~p & y
            frame(
                ax, error_map(p, y),
                f"{v} prediction: net {pp(p) - pp(y):+.1f} pp\n"
                f"(false +{pp(fp):.1f}, missed -{pp(fn):.1f})",
            )
    fig.suptitle("Full 1024 px crops. bse_low reads low, se_low reads high in the same regions", fontsize=10)
    legend_err(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95), h_pad=3.5)
    fig.savefig(OUT / "2_bse_vs_se_opposite_signs.png", dpi=110)
    plt.close(fig)


def fig_rectangle(roi="Q980_9h_AC_Overview_Nital"):
    y = label(roi)
    edge = ndi.binary_dilation(y, iterations=1) & ~y
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.9))
    for ax, v in zip(axes, ("bse_low", "bse_high", "se_low", "se_high")):
        rgb = np.repeat(image(roi, v)[..., None], 3, -1)
        rgb[edge] = (1, 0, 1)
        ax.imshow(rgb, interpolation="nearest")
        ax.set_title(v, fontsize=9), ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{roi}, full 1024 px crop, label outline magenta: dark rectangle in the SE views?", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "4_dark_rectangle_Q980_9h_Overview_Nital.png", dpi=110)
    plt.close(fig)


def fig_offsets(rois=("Q980_0h_WC_Overview_Nital", "AsCast_Detail_Nital")):
    fig, axes = plt.subplots(len(rois), 4, figsize=(15, 9.2))
    for a, roi in zip(axes, rois):
        y = label(roi)
        edge = ndi.binary_dilation(y, iterations=1) & ~y
        win = best_window(edge)
        for ax, v in zip(a, ("bse_low", "bse_high", "se_low", "se_high")):
            rgb = np.repeat(image(roi, v)[win][..., None], 3, -1)
            rgb[edge[win]] = (1, 0, 1)
            ax.imshow(rgb, interpolation="nearest")
            ax.set_title(f"{roi}: {v}" if v == "bse_low" else v, fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"Does the magenta label outline sit on the carbide edge in every view? (zoom {WIN} px)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3.0)
    fig.savefig(OUT / "3_label_offsets_Nital.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_se_failure()
    fig_opposite_signs()
    fig_offsets()
    fig_rectangle()
    print("written:", *sorted(p.name for p in OUT.glob("*.png")))
