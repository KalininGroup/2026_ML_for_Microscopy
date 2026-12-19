"""Redraw the two noiseless examples in study/Replay.ipynb, section 2.

From the repository root in the notebook environment, run
    python -IB docs/make_decision.py
The graph uses the controller's score at each acquired pair. Only the waiting
policy supplies pairs 5–16. The images are center crops, with one linear scale
for both arms, times and histories. No experimental images or random draws.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 960, 645
BG, GRID, INK, MUTED = "#10243b", "#3b5369", "#f7fbff", "#c5d4e3"
REPORT, DECLINE = "#75dce6", "#f6b27d"


def examples(root):
    sys.path.insert(0, str((root / "study").resolve()))
    from holography import fixtures, scalar
    histories = [fixtures.example(k)[0] for k in ("recovery", "steady")]
    np.testing.assert_array_equal(histories[0][:8], histories[1][:8])
    compact = [scalar.replay(t, "compact") for t in histories]
    wait = [scalar.replay(t, "wait") for t in histories]
    if (compact[0].record() != compact[1].record() or compact[0].issue
            or compact[0].pairs != 4 or [(r.pairs, r.issue) for r in wait]
            != [(16, True), (16, False)] or scalar.REPORT_LOOKS != (4, 8, 16)):
        raise ValueError("The example decisions changed")
    score = np.array([r.history for r in wait])
    np.testing.assert_array_equal(score[:, :4], [r.history for r in compact])
    return np.array(histories), score, 2 * (wait[0].pairs - compact[0].pairs)


def draw(data, score, saved):
    from matplotlib import rcParams
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "two-histories",
                     "svg.fonttype": "path", "image.composite_image": False})
    fig = Figure(figsize=(W / 72, H / 72), dpi=144, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()

    def label(x, y, text, size=19, color=INK, bold=False, align="left"):
        ax.text(x, y, text, size=size, color=color, weight="bold" if bold else "normal",
                ha=align, va="center", zorder=6)

    def line(xs, ys, color=GRID, width=1, style="-"):
        ax.plot(xs, ys, color=color, lw=width, ls=style, solid_capstyle="round")

    # The center of each paired crop is aligned with the corresponding score.
    x = 130 + 39 * np.arange(16)
    y = lambda v: 364 - 1.34 * v
    label(33, 39, "The same first eight pairs, two outcomes", 33, INK, True)
    label(34, 79, "Noiseless examples   ·   Each pair costs one specimen frame and one vacuum frame.", 19, MUTED)
    label(34, 119, "Information score", 18, MUTED, True)
    label(926, 119, "Decisions at 4, 8 and 16 pairs", 18, MUTED, False, "right")

    ax.add_patch(Rectangle((110, y(160)), 156, y(0)-y(160), fc="#1c3953", ec="none"))
    for tick in (0, 64, 160):
        line([110, 734], [y(tick)] * 2, MUTED if tick == 64 else GRID, 1,
             (0, (5, 5)) if tick == 64 else "-")
        label(92, y(tick), str(tick), 18, MUTED, False, "right")
    label(122, y(64) - 19, "Threshold", 17, MUTED)
    for j, xx, action, detail, color in [
        (3, 188, "Compact", "declines both", DECLINE),
        (7, x[7], "Waiting rule", "continues", INK)
    ]:
        line([x[j], x[j]], [217, y(score[0, j]) - 10], color, 1.25, (0, (2, 4)))
        label(xx, 177, action, 18, color, True, "center")
        label(xx, 201, detail, 18, color, False, "center")
        label(x[j] - 11, y(score[0, j]) - 25, f"{score[0, j]:.1f}", 19, color, True, "right")

    for i, (color, name, outcome, marker) in enumerate([
        (REPORT, "Brightens late", "Report", "o"), (DECLINE, "Stays dim", "Decline", "s")
    ]):
        yy = y(score[i])
        line(x[7:], yy[7:], color, 3)
        ax.scatter(x[8:15], yy[8:15], c=color, s=23, zorder=3)
        ax.scatter(x[-1], yy[-1], c=color, s=115, marker=marker, zorder=4)
        base = yy[-1] - (6 if i == 0 else 32)
        label(752, base, name, 19, INK, True)
        label(752, base + 27, f"Score {score[i,-1]:.1f}", 18, MUTED)
        label(752, base + 53, outcome, 20, color, True)
    line(x[:8], y(score[0, :8]), INK, 3)
    ax.scatter(x[:8], y(score[0, :8]), c=INK, s=23, zorder=3)
    for j, marker, color in [(3, "X", DECLINE), (7, "o", INK)]:
        ax.scatter(x[j], y(score[0, j]), c=color, s=210 if j == 3 else 110,
                   marker=marker, edgecolors=BG, linewidths=1.2, zorder=5)
    label(33, 385, "Pair", 18, MUTED, True)
    for j in range(16):
        active = j + 1 in (4, 8, 16)
        label(x[j], 385, str(j + 1), 18 if active else 16, INK if active else MUTED, active, "center")

    for left, right, text, color in [
        (112, 264, "Both rules", INK), (268, 733, "Only the waiting rule sees these pairs", MUTED)
    ]:
        line([left, left, right, right], [440, 433, 433, 440], color, 1)
        label((left + right) / 2, 418, text, 18, color, True, "center")
    for i, (name, color, top) in enumerate([("Late", REPORT, 447), ("Dim", DECLINE, 505)]):
        label(92, top + 24, name, 19, color, True, "right")
        for j, center in enumerate(x):
            for a in (0, 1):
                cut = data[i, j, a, 58:70, 55:73]
                y0 = top + 26 * a
                # Repeated early crops are pixel-identical. Give them unique SVG IDs.
                ax.imshow(cut, gid=f"pair_{i}_{j + 1}_{a}",
                          extent=(center - 18, center + 18, y0 + 24, y0),
                          cmap="gray", vmin=0, vmax=130, interpolation="nearest", aspect="auto")
    label(751, 459, "Specimen", 18, MUTED)
    label(751, 485, "Vacuum", 18, MUTED)
    label(751, 527, "Center crops", 17, MUTED)
    label(751, 549, "0–130 counts", 17, MUTED)
    line([33, 927], [570, 570], GRID, 1.5)
    label(33, 594, f"Compact saves {saved} frames on each field.", 22, INK, True)
    label(33, 623, "On the dim field both methods decline. On the other, waiting recovers a reading.", 19, MUTED)
    fig.savefig(HERE / "decision.png", dpi=144)
    fig.savefig(HERE / "decision.svg", dpi=144, metadata={"Date": None, "Title": "One late recovery in two noiseless examples"})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent,
                        help="Repository containing study/Replay.ipynb")
    with tempfile.TemporaryDirectory(dir=HERE) as cache:
        os.environ["MPLCONFIGDIR"] = os.environ["XDG_CACHE_HOME"] = cache
        draw(*examples(parser.parse_args().root))
