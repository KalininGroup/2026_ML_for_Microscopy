"""Report figure 4: tip error over the scan and the tip at the end, estimated beside true, for the recorded run n24
(video scene h24_net). Same data and numbers as the truth page of the video (copilot.viewer truth_frame); drawn anew at
print size (11 cm wide) so that the text can be read on A4. The viewer itself is not changed.

    conda run -n microhack python results/report_grill/make_fig_tip.py F:/MicroHack_3_ext/mcp_agent_runs/n24/session
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from copilot.contracts import TipMap  # noqa: E402
from copilot.viewer.replay import _font  # noqa: E402
from copilot.viewer.session import Playback  # noqa: E402
from copilot.viewer.session_figure import _ALERT, _BLUE, _DELIVERED_RGB, _GREY, _INK, _INK2, _LINE, height_limits, truth_frame  # noqa: E402
from copilot.viewer.tip_body import PX_PER_NM, TipBody  # noqa: E402
from copilot.viewer.tip_compare import error_curve, estimate_at, read_truth  # noqa: E402

OUT = Path(__file__).resolve().parent / "fig_tip_estimated_vs_true.png"
BIG = (590, 300)                                          # the tip picture as in the video's tip panel


def main(folder: str) -> None:
    play = Playback(folder)
    truth = read_truth(Path(folder) / "truth_000.json")
    page = truth_frame(play.full, truth, limits=height_limits(play.full))   # the video's page: its numbers
    numbers = page.numbers
    view = play.full.views[0]
    n = view.lines_done
    curve = error_curve(view, truth)
    est_tip, true_tip = estimate_at(view, n - 1), truth.tip(n - 1)

    pictures = []
    for tip, colour in ((est_tip, None), (true_tip, _DELIVERED_RGB)):
        body = TipBody()
        body.main = colour
        body.aim(tip, view.header.nominal_tip, est_tip.valid_depth_nm if isinstance(est_tip, TipMap) else None)
        body.advance(math.inf)
        pictures.append(body.picture(*BIG))
    # one crop for both pictures (same scale), to the drawn bodies with a small margin; aspect kept
    drawn = np.zeros(pictures[0].shape[:2], bool)
    for p in pictures:
        drawn |= (p[..., 3] > 0) & (p[..., :3].min(axis=-1) < 250)
    rows, cols = np.flatnonzero(drawn.any(axis=1)), np.flatnonzero(drawn.any(axis=0))
    r0, r1 = max(rows[0] - 6, 0), min(rows[-1] + 7, BIG[1])
    c0, c1 = max(cols[0] - 6, 0), min(cols[-1] + 7, BIG[0])
    pictures = [p[r0:r1, c0:c1] for p in pictures]
    ch, cw = r1 - r0, c1 - c0

    cm = 1 / 2.54
    with matplotlib.rc_context({"font.family": [_font()], "font.size": 8, "text.color": _INK, "axes.edgecolor": "#c2c2c2",
                                "text.parse_math": False}):
        fig = plt.figure(figsize=(11 * cm, 4.6 * cm), dpi=600)
        fig.set_facecolor("white")

        ax = fig.add_axes((0.075, 0.19, 0.50, 0.66))
        line = np.arange(view.header.n_lines)
        ax.plot(line, curve["nominal"], color=_GREY, lw=1.1, ls=(0, (4, 2.5)))
        ax.plot(line, curve["estimate"], color=_BLUE, lw=1.3)
        for ev in view.events:
            ax.axvline(ev.line, color=_ALERT, lw=1.0)
        top = 1.12 * max(np.nanmax(curve["nominal"]), np.nanmax(np.nan_to_num(curve["estimate"])), 1.0)
        ax.set(xlim=(0, view.header.n_lines), ylim=(0, top))
        ax.set_xticks([0, view.header.n_lines // 2, view.header.n_lines])
        ax.set_yticks([0, 2.5, 5, 7.5], ["0", "2.5", "5", "7.5"])
        ax.tick_params(labelsize=7.5, colors=_INK2, length=0, pad=2)
        ax.tick_params(axis="y", pad=4)
        ax.tick_params(axis="x", pad=3)
        ax.grid(True, axis="y", color=_LINE, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("scan line", fontsize=7.5, color=_INK2, labelpad=1)
        ax.set_ylabel("tip error (nm)", fontsize=7.5, color=_INK2, labelpad=2)
        nominal, tip = numbers["tip_nominal_nm"], numbers["tip_nm"]
        ax.text(view.header.n_lines - 4, nominal + 0.25, f"fresh tip assumed: {nominal:.1f} nm", ha="right", va="bottom", fontsize=7.5,
                color=_INK2)
        ax.text(view.header.n_lines - 4, 4.15, f"estimated tip: {tip:.1f} nm", ha="right", va="bottom", fontsize=8.5,
                color=_BLUE, weight="semibold")
        ax.text(view.header.n_lines - 4, 4.1, "median after the change", ha="right", va="top", fontsize=7, color=_BLUE)
        if view.events:
            ev = view.events[0].line
            ax.text(ev + 8, 6.1, "tip change\ndetected", ha="left", va="center", fontsize=7, color=_ALERT, linespacing=1.0)
        fig.text(0.075 - 0.06, 0.93, "Tip error over the scan", fontsize=9, weight="semibold", va="center")

        fig.text(0.61, 0.93, "Tip at the end", fontsize=9, weight="semibold", va="center")
        w = 0.185
        for k, (pic, label, colour) in enumerate(((pictures[0], "estimated", _BLUE), (pictures[1], "true\n(simulation only)", _INK2))):
            x0 = 0.61 + k * (w + 0.01)
            tax = fig.add_axes((x0, 0.30, w, 0.52), anchor="S")
            tax.imshow(pic, extent=(0, cw, 0, ch), aspect="equal", interpolation="antialiased")
            tax.set(xlim=(0, cw), ylim=(0, ch))
            tax.set_axis_off()
            fig.text(x0 + w / 2, 0.255, label, ha="center", va="top", fontsize=7.5, color=colour, linespacing=1.0)
            if k == 1:
                bar = 10 * PX_PER_NM                       # picture px, same scale as the video's tip panel
                tax.plot([cw - bar, cw], [ch + 0.08 * ch] * 2, color=_INK, lw=1.4, clip_on=False, solid_capstyle="butt")
                tax.text(cw - bar - 0.04 * cw, ch + 0.08 * ch, "10 nm", ha="right", va="center", fontsize=7, clip_on=False)
        fig.savefig(OUT, dpi=600, facecolor="white")
        plt.close(fig)

    shown = (round(tip, 1), round(nominal, 1))
    print(f"numbers: estimated {tip:.3f} nm, fresh tip assumed {nominal:.3f} nm, events at {[e.line for e in view.events]}, lines {n}")
    print(f"wrote {OUT}")
    assert shown == (0.9, 7.5), f"numbers differ from the video: {shown}"
    from PIL import Image
    with Image.open(OUT) as im:
        assert im.size[0] >= 2500, im.size
    print("all checks passed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "F:/MicroHack_3_ext/mcp_agent_runs/n24/session")
