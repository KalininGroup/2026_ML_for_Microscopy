"""Hero visual: the same noisy image as the starter reports it and as the trust layer certifies it.

Dark theme (microscopy convention). Colours from the validated palette's dark steps:
accepted / trusted = blue #338ced, false or rejected = orange #e76624, truth = aqua #00a888.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from atoms_challenge.baseline import predict  # noqa: E402
from atoms_challenge.data import read_manifest, read_sample  # noqa: E402
from atoms_challenge.metrics import match_coordinates  # noqa: E402
from crlb import fit_psf_width  # noqa: E402
from mle import refine  # noqa: E402
from noise_confidence import detection_snr, fit_noise_model  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "repos" / "DL4EM_michack3-trustworthy-atoms" / "data" / "prepared" / "ladder-500"
IMAGE_ID = "particlelocseg-ladder-00285-noise-09"
BG, INK, INK2 = "#111418", "#efefef", "#9c9c9c"
BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"


def load():
    row = next(r for r in read_manifest(DATA, "test") if r["image_id"] == IMAGE_ID)
    return read_sample(DATA, row)


def trust(image):
    model = fit_noise_model(image)
    raw = predict(image, 0.0)
    z = detection_snr(image, raw["xy"], model)
    keep = z > 5
    s = fit_psf_width(image, raw["xy"][keep])
    xy, A, B, vx, vy = refine(image, raw["xy"][keep], s, model)
    cal = json.loads((ROOT / "out" / "mle-ladder500-test" / "errorbar_calibration.json").read_text())["rawz_mle"]
    r95 = cal["q95"] * np.sqrt((vx + vy) / 2 + cal["sigma_sys"] ** 2)
    return raw, z, keep, xy, r95, float(keep.mean())


def panel_image(ax, image, title, sub):
    ax.imshow(image, cmap="gray", vmin=np.percentile(image, 1), vmax=np.percentile(image, 99.5))
    ax.set_axis_off()
    ax.set_xlim(-0.5, image.shape[1] - 0.5)
    ax.set_ylim(image.shape[0] - 0.5, -0.5)
    ax.set_title(title, color=INK, fontsize=13, loc="left", pad=34, fontweight="bold")
    ax.text(0, 1.015, sub, transform=ax.transAxes, color=INK2, fontsize=9.5, va="bottom")


def main():
    image, truth = load()
    raw, z, keep, xy, r95, conf = trust(image)
    pairs_raw, _ = match_coordinates(raw["xy"], truth)
    tp_raw = np.zeros(len(raw["xy"]), bool)
    tp_raw[pairs_raw[:, 0]] = True
    pairs_fit, _ = match_coordinates(xy, truth)
    tp_fit = np.zeros(len(xy), bool)
    tp_fit[pairs_fit[:, 0]] = True

    fig = plt.figure(figsize=(15, 5.6), facecolor=BG)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.06, left=0.02, right=0.98, top=0.83, bottom=0.04)
    a1, a2, a3 = (fig.add_subplot(gs[0, i]) for i in range(3))

    # 1. starter
    panel_image(a1, image, "What the finder reports",
                f"Starter: {len(raw['xy'])} atoms, {int((~tp_raw).sum())} of them false.\nIts own confidence: {raw['image_confidence']:.2f}")
    a1.scatter(*raw["xy"][tp_raw].T, s=16, c=INK, lw=0, label="matches a real atom")
    a1.scatter(*raw["xy"][~tp_raw].T, s=26, marker="x", c=ORANGE, lw=1.4, label="false atom")
    leg = a1.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor=BG, edgecolor=INK2, labelcolor=INK)

    # 2. trust layer
    M = 3
    panel_image(a2, image, "What the trust layer certifies",
                f"{int(keep.sum())} atoms supported at 5σ, {int((~tp_fit).sum())} false.  Image confidence {conf:.2f}.\n"
                f"Circles: 95% error ×{M}")
    a2.scatter(*raw["xy"][~keep].T, s=18, marker="x", c=ORANGE, lw=1.0, alpha=0.55, label="rejected: not supported by the data")
    for (x, y), r in zip(xy, r95):
        a2.add_patch(Circle((x, y), r * M, fill=False, ec=BLUE, lw=1.2, clip_on=True))
    a2.scatter(*xy.T, s=5, c=BLUE, lw=0, label=f"supported atom, 95% error circle ×{M}")
    a2.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor=BG, edgecolor=INK2, labelcolor=INK)

    # 3. zoom at true scale
    cx, cy, h = np.median(xy[:, 0]), np.median(xy[:, 1]), 18
    a2.add_patch(Rectangle((cx - h, cy - h), 2 * h, 2 * h, fill=False, ec=INK, lw=1.0, ls="--"))
    panel_image(a3, image, "Zoom, true scale: is the error circle honest?",
                "Blue: fitted atom and its 95% circle.\nAqua +: true position (never seen by the method)")
    a3.set_xlim(cx - h, cx + h)
    a3.set_ylim(cy + h, cy - h)
    for (x, y), r in zip(xy, r95):
        a3.add_patch(Circle((x, y), r, fill=False, ec=BLUE, lw=2.0))
    a3.scatter(*xy.T, s=14, c=BLUE, lw=0)
    a3.scatter(*truth.T, s=90, marker="+", c=AQUA, lw=2.0)
    a3.scatter(*raw["xy"][~keep].T, s=60, marker="x", c=ORANGE, lw=1.6, alpha=0.8)
    inside = sum(np.hypot(*(xy[i] - truth[j])) <= r95[i] for i, j in pairs_fit)
    a3.text(0.02, 0.02, f"{inside} of {len(pairs_fit)} true atoms lie inside their circle in this image",
            transform=a3.transAxes, color=INK, fontsize=9.5, va="bottom",
            bbox=dict(facecolor=BG, edgecolor="none", alpha=0.75, pad=3))

    fig.suptitle("Same image, two answers.  Synthetic STEM test image, dose level 09 of 12 (held-out)",
                 color=INK2, fontsize=10, x=0.02, ha="left", y=0.985)
    out = ROOT / "figures" / "fig0_hero.png"
    fig.savefig(out, dpi=200, facecolor=BG)
    print(out, "inside", inside, "/", len(pairs_fit))


if __name__ == "__main__":
    main()
