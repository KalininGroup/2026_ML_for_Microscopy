"""A page 1920 x 1080 for the video: the tip breaks in the middle of a line, seen by comparing the two passes of that line.

    conda run -n microhack python results/track_b/midline_page.py 36 OUT.png          (entry of copilot.samples.tip_break)

A chosen example; the rates on the page are those of `python -m copilot.detect.midline 20-59` (rerun on PC Nick 2026-12-16).
The check is track A's `copilot.detect.midline`. Our loop simulator, not part of the official result. The marked pixel of the
check is not shown: it is off by 100 to 800 pixels in 4 of 14 found breaks.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib
import numpy as np
from copilot.detect.midline import LEVEL, MidLineCheck
from copilot.samples.tip_break import make
from copilot.viewer.replay import _font, _levelled
from copilot.viewer.session_figure import _ALERT, _AXIS, _BLUE, _GREY, _INK, _INK2, _LINE, _LUT, H, W, SessionFigure, _px

entry, out = int(sys.argv[1]), sys.argv[2]
scans = [make(entry, broken=b) for b in (True, False)]
scores = []
for scan in scans:
    check = MidLineCheck()
    scores.append(np.array([check.step(r.height_trace, r.height_retrace)[0] for r in scan["records"]]))
recs, y, px = scans[0]["records"], scans[0]["truth"]["line"], scans[0]["header"].pixel_size_nm
t, r = (np.stack([getattr(x, k) for x in recs]).astype(float) for k in ("height_trace", "height_retrace"))
nx = t.shape[1]
gap = np.abs((t[y] - r[y]) - np.median(t[y] - r[y]))
wide = 260                                                # pixels shown: where the passes differ most
a = int(np.argmax(np.convolve(gap, np.ones(wide), "valid")))
cols = np.arange(a, a + wide)
pic = SessionFigure()
with matplotlib.rc_context({"font.family": [_font()], "text.color": _INK, "axes.edgecolor": _AXIS, "text.parse_math": False}):
    pic.fig.set_facecolor("white")
    pic._text("title", 40, 50, "The tip breaks in the middle of a line", 29, weight="bold")
    pic._chip("simulated", W - 40, 50, "SIMULATED SCAN", fill=("white", _INK), ink=_INK)
    pic._rule(40, W - 40, 92)
    z = _levelled(t)
    lo, hi = np.percentile(z, [0.5, 99.8])
    first = min(max(y - 250, 0), t.shape[0] - 500)
    x0 = min(max(a + wide // 2 - 250, 0), nx - 500)
    pic._text("", 40, 124, "Forward pass, part of the scan", 18, weight="semibold")
    ax = pic.fig.add_axes(_px(40, 148, 560, 560))
    ax.imshow(_LUT[np.clip((z[first:first + 500, x0:x0 + 500] - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)],
              extent=(x0, x0 + 500, first + 500, first), interpolation="antialiased")
    ax.axhline(y + 0.5, color="white", lw=4.5); ax.axhline(y + 0.5, color=_ALERT, lw=2.2)
    ax.set(xticks=[], yticks=[])
    pic._rule(40, 40 + 100 / px / 500 * 560, 732, colour=_INK, lw=4)
    pic._text("", 40 + 100 / px / 500 * 560 + 14, 732, "100 nm", 14.5)
    pic._text("", 600, 732, f"red: line {y}", 14.5, ha="right", colour=_INK2)

    top = [(t[k, cols], r[k, cols] + np.median(t[k] - r[k])) for k in (y - 1, y, y + 1)]
    low, high = min(v.min() for p in top for v in p), max(v.max() for p in top for v in p)
    for j, (k, (f, b), what) in enumerate(zip((y - 1, y, y + 1), top, ("the line before: both passes agree", "the tip breaks inside this line: they differ",
                                                                      "the line after: both passes agree again"))):
        pic._text("", 680, 124 + 206 * j, f"Line {k}", 18, weight="semibold", colour=_ALERT if j == 1 else _INK)
        pic._text("", 780, 125 + 206 * j, what, 14.5, colour=_INK2)
        ax = pic.fig.add_axes(_px(730, 142 + 206 * j, 1150, 150))
        ax.plot(cols * px, f, color=_BLUE, lw=3)
        ax.plot(cols * px, b, color="#f08a1d", lw=2.2, ls=(0, (4, 2)))
        ax.set(xlim=(cols[0] * px, cols[-1] * px), ylim=(low - 1, high + 1))
        ax.tick_params(labelsize=13.5, colors=_INK2, length=0); ax.grid(True, axis="y", color=_LINE)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        if j < 2: ax.set_xticklabels([])
    pic._rule(1480, 1520, 124, colour=_BLUE, lw=3); pic._text("", 1530, 124, "forward", 14.5)
    pic._rule(1640, 1680, 124, colour="#f08a1d", lw=2.2); pic._text("", 1690, 124, "backward", 14.5)
    pic._text("", 1880, 750, "height in nm, position along the line in nm", 13.5, ha="right", colour=_INK2)

    pic._text("", 40, 790, "Score of every line", 18, weight="semibold")
    pic._text("", 260, 791, "difference of the two passes beyond what slope and noise explain", 14.5, colour=_INK2)
    ax = pic.fig.add_axes(_px(100, 812, 1080, 190))
    n = np.arange(len(recs))
    ax.plot(n, scores[1], color=_GREY, lw=2)
    ax.plot(n, scores[0], color=_BLUE, lw=2.4)
    ax.axhline(LEVEL, color=_INK, lw=1.5, ls=(0, (4, 3)))
    ax.set(xlim=(0, n.size), ylim=(0, 1.08 * max(s.max() for s in scores)))
    ax.tick_params(labelsize=13.5, colors=_INK2, length=0); ax.grid(True, axis="y", color=_LINE)
    ax.set_xticks([0, n.size // 2, n.size], ["0", str(n.size // 2), f"line {n.size}"])
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    flagged = np.flatnonzero(scores[0] >= LEVEL)
    for k, (colour, words) in enumerate(((_BLUE, f"this scan: flagged {'only line' if flagged.size == 1 else 'lines'} {', '.join(map(str, flagged))}"),
                                         (_GREY, f"the same scan without a break: {'none' if scores[1].max() < LEVEL else 'lines'} flagged"), (_INK, "alarm level"))):
        pic._rule(1230, 1270, 826 + 32 * k, colour=colour, lw=3); pic._text("", 1284, 826 + 32 * k, words, 14.5)
    pic._text("", 1230, 930, "Chosen example. In 40 scans with a break and 40 without:", 14.5, weight="semibold")
    pic._text("", 1230, 956, "14 of 19 breaks that change at least 20 pixels of the line found;", 14.5)
    pic._text("", 1230, 982, "the other 21 leave almost no sign there, none found; no false flag", 14.5)
    pic._text("", 40, 1052, "Our own loop simulator, not part of the official result. The check sees that the line contains a break, not exactly where.", 13.5, colour=_INK2)
    pic.fig.canvas.draw()
    from copilot.viewer.check_session import text_problems
    print(entry, scans[0]["truth"], "flagged", flagged, "problems", text_problems(pic))
    pic.fig.savefig(out, dpi=100)
