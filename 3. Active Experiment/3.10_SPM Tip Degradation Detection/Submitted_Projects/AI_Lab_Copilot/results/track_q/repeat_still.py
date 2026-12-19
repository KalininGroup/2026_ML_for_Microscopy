"""Still 1920 x 1080 for the video: on real scans, one scan predicts which detail comes back in a repeat.
Run from the repo root, isolated (untrusted data):
conda run -n microhack python -I results/track_q/repeat_still.py <data folder> <repeat_pairs.json> <out.png>

Page style of track B (`copilot/viewer/session_figure.py`). Same cleaning, area and curve as `repeat_figure.py`."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib
matplotlib.use("Agg")
import numpy as np
from copilot.quality import nhf
from copilot.quality.repeat import EDGES_NM, align, combine
from copilot.viewer.check_session import text_problems
from copilot.viewer.replay import _font
from copilot.viewer.session_figure import _AXIS, _BLUE, _INK, _INK2, _LINE, _LUT, _SECOND, W, SessionFigure, _px

A, B = "Diana_B_5", "Diana_C_6"
data, pairs = Path(sys.argv[1]), json.load(open(sys.argv[2]))
a, b = (nhf.load_nhf(data / f"{n}.nhf") for n in (A, B))
ca, cb = combine(a["height_trace"], a["height_retrace"]), combine(b["height_trace"], b["height_retrace"])
cut, warp, _ = align(ca, cb, 2.0)
v = slice(190, 265)                                       # 75 px = 150 nm, the area of repeat_figure.py
images = [im[v, v] - np.median(im[v, v]) for im in (cut(ca), warp(cb))]
good = [q for q in pairs["pairs"] if q["res"] < 1]
measured, predicted = (np.median([q[k] for q in good], axis=0) for k in ("meas", "pred"))
size = np.sqrt(np.array(EDGES_NM[:-1]) * np.array(EDGES_NM[1:]))

pic = SessionFigure()
with matplotlib.rc_context({"font.family": [_font()], "text.color": _INK, "axes.edgecolor": _AXIS, "text.parse_math": False}):
    pic.fig.set_facecolor("white")
    pic._text("title", 40, 50, "One scan is enough to predict which detail comes back in a repeat", 29, weight="bold")
    pic._chip("real", W - 40, 50, "REAL SCANS, Nanosurf", fill=("white", _INK), ink=_INK)
    pic._rule(40, W - 40, 92)
    for x, im, head, name in ((40, images[0], "First scan of a spot", A), (640, images[1], "The same spot, scanned again", B)):
        pic._text("", x, 150, head, 20, weight="semibold")
        ax = pic.fig.add_axes(_px(x, 190, 570, 570))
        ax.imshow(_LUT[np.clip((im + 0.6) / 1.2 * 255, 0, 255).astype(np.uint8)], origin="lower", interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values(): s.set_visible(False)
        pic._text("", x + 570, 788, f"rough silicon, {name}", 14.5, ha="right", colour=_INK2)
        pic._rule(x, x + 570 / 3, 788, colour=_INK, lw=4)
        pic._text("", x + 570 / 3 + 14, 788, "50 nm", 14.5)
    pic._text("", 1290, 150, "How much of the detail comes back?", 20, weight="semibold")
    ax = pic.fig.add_axes(_px(1350, 190, 530, 510))
    ax.plot(size, measured, color=_BLUE, lw=4, marker="o", ms=9)
    ax.plot(size, predicted, color=_SECOND, lw=4, ls=(0, (3, 1.6)))
    ax.set(xscale="log", xlim=(130, 4.2), ylim=(0, 1.05))
    ax.set_xticks([100, 50, 20, 10, 5], ["100", "50", "20", "10", "5 nm"])
    ax.set_yticks([0, 0.5, 1], ["0", "half", "all"])
    ax.minorticks_off()
    ax.tick_params(labelsize=15, colors=_INK2, length=0)
    ax.grid(True, axis="y", color=_LINE)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    pic._text("", 1880, 766, "size of the detail, finer to the right", 14.5, ha="right", colour=_INK2)
    pic._rule(1380, 1440, 520, colour=_SECOND, lw=4); pic._text("", 1456, 520, "predicted from one scan", 16)
    pic._rule(1380, 1440, 560, colour=_BLUE, lw=4); pic._text("", 1456, 560, "measured with the repeat scan", 16)
    pic._text("", 1456, 600, f"median of {len(good)} scan pairs", 14.5, colour=_INK2)
    pic._rule(40, W - 40, 850)
    pic._text("", 40, 905, "What is on the sample comes back in the next scan. Random noise does not.", 22, weight="semibold")
    pic._text("", 40, 955, "The forward and backward pass of a single scan already tell how much will come back, without a reference image.", 18)
    pic._text("", 40, 1030, "40 scans, challenge 1.12 data, Nanosurf. Both images cleaned in the same way: lines levelled, feedback lag undone, both passes "
              "combined.", 14.5, colour=_INK2)
    pic.fig.canvas.draw()
    print("text problems:", text_problems(pic), "| measured - predicted:", np.round(measured - predicted, 3))
    pic.fig.savefig(sys.argv[3], dpi=100)
