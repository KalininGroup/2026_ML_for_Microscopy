"""Figure for the 3.2 summary: one scored task walked through the method, as frames of its own scoring run.

    python scripts/fig_steps.py [runs/hpc_scoring]      # writes submission/3.2/fig_steps.png and .pdf

The run is the best-scoring particle-size run under the given folder (frames/0001..0005.png, 16 bit): the survey
at 100 x, then three views of the particle at 4 000 x cut to the same part of its rim: as found (blurred by the
task's hidden astigmatism), with the stigmator displaced for the measurement, and corrected.

Style: plain write-up figures (Arial, 6.5 in wide, bold panel letters outside the axes, white scale bars with a
dark halo, one blue for marks).
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BLUE, INK, AXIS = "#257de0", "#191919", "#c2c2c2"
DARK_HALO = [pe.withStroke(linewidth=1.8, foreground="black")]
WIDTH_IN = 6.5


def setup():
    arial = "/System/Library/Fonts/Supplemental/Arial.ttf"
    family = ["DejaVu Sans"]
    if os.path.exists(arial):
        for p in ("Arial.ttf", "Arial Bold.ttf"):
            q = os.path.join(os.path.dirname(arial), p)
            if os.path.exists(q):
                font_manager.fontManager.addfont(q)
        family = ["Arial"]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": family, "font.size": 8, "axes.titlesize": 8.5,
                         "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "text.color": INK, "pdf.fonttype": 42,
                         "savefig.dpi": 300})


def stretch(path):
    a = np.asarray(Image.open(path)).astype(np.float32)
    lo, hi = np.percentile(a, [0.5, 99.7])
    return np.clip((a - lo) / max(hi - lo, 1.0), 0, 1) ** 0.9


def panel(ax, img, letter, title, pix_um, bar_um):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    h, w = img.shape
    n = bar_um / pix_um
    x0, y0 = 0.06 * w, 0.92 * h
    ax.plot([x0, x0 + n], [y0, y0], color="white", lw=2.0, solid_capstyle="butt", path_effects=DARK_HALO, zorder=20)
    ax.text(x0 + n / 2, y0 - 0.035 * h, f"{bar_um:g} µm", color="white", fontsize=7.5, ha="center", va="bottom",
            path_effects=DARK_HALO, zorder=20)
    ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left", color=INK)
    ax.text(0.0, 1.03, "    " + title, transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left", color=INK)


def main(root):
    setup()
    d = max(glob.glob(os.path.join(root, "*-SCORING-particle-size")),
            key=lambda p: json.load(open(os.path.join(p, "run.json")))["verdict"]["score"])
    meta = [json.load(open(os.path.join(d, "frames", f"{i:04d}.json"))) for i in range(1, 6)]
    im = [stretch(os.path.join(d, "frames", f"{i:04d}.png")) for i in range(1, 6)]
    pix = [float(m["readouts"]["pixel"]) * 1e6 for m in meta]
    run = json.load(open(os.path.join(d, "run.json")))

    # the survey: where the particle is, from the run's own answer position and the survey's stage position
    st = meta[0]["readouts"]["stage"]
    u = (run["x"] + float(st["x"]) * 1e6) / pix[0] + 512
    v = (run["z"] + float(st["y"]) * 1e6) / pix[0] + 384

    # the close views: the same square of the particle's rim in all three (the stage did not move by a pixel)
    y0, x0, n = 150, 566, 260
    cut = lambda a: a[y0:y0 + n, x0:x0 + n]

    fig = plt.figure(figsize=(WIDTH_IN, 1.62))
    gs = fig.add_gridspec(1, 4, width_ratios=[4 / 3, 1, 1, 1], wspace=0.06, left=0.004, right=0.996, top=0.86, bottom=0.01)
    ax = fig.add_subplot(gs[0, 0])
    panel(ax, im[0], "a", "survey at 100 x, 1.2 kV", pix[0], 200)
    ax.add_patch(plt.Circle((u, v), 46, fill=False, ec=BLUE, lw=1.4, zorder=15))
    ax.text(u + 62, v, "particle", color="white", fontsize=7.5, va="center", ha="left", path_effects=DARK_HALO, zorder=20)
    for k, (j, title) in enumerate(((1, "its rim, as found"), (2, "stigmator moved"), (4, "corrected"))):
        panel(fig.add_subplot(gs[0, k + 1]), cut(im[j]), "bcd"[k], title, pix[j], 2)
    out = os.path.join(HERE, "submission", "3.2")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_steps.{ext}"), dpi=300, metadata={"Creator": "scripts/fig_steps.py", "Author": None} if ext == "pdf" else None)
    print("run", os.path.basename(d), "score", run["verdict"]["score"], "particle at pixel (%.0f, %.0f) of the survey" % (u, v))
    print("stigmator settings of b, c, d:", [(round(float(meta[j]["controls"]["stigX"]), 2), round(float(meta[j]["controls"]["stigY"]), 2)) for j in (1, 2, 4)])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs", "hpc_scoring"))
