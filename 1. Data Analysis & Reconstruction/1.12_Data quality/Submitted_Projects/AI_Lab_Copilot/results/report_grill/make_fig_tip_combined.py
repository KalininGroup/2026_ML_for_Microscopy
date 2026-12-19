"""Report figure 3 as one figure: (a) tip error over the scan and (b) the tip at the end, estimated beside true, for the recorded run n24
(same data and numbers as make_fig_tip.py: fresh tip assumed 7.5 nm, estimated 0.9 nm); a separator; (c) a second example, the
asymmetric tip of the held-out set with the median error (demo seed 824, 128 lines after the alarm; network t13, see
make_fig_tip_gallery.py and fig_tip_gallery.txt). Both tip comparisons at one picture scale, one 10 nm bar for both.

    conda run -n microhack python results/report_grill/make_fig_tip_combined.py [F:/MicroHack_3_ext/mcp_agent_runs/n24/session]

Errors under the pictures: (b) as in the video and make_fig_tip.py (rms tip error, median over the lines after the change);
(c) the held-out table's error of that window (make_fig_tip_gallery.py). The viewer and the network are not changed.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import make_fig_tip_gallery as G  # noqa: E402  (also puts scratches/ on the path)

OUT = HERE / "fig_tip_combined.png"
SEED = 824                                                 # the median window of the held-out set, fig_tip_gallery.txt


def second_example():
    """(estimate TipMap, true TipMap, error nm) of the held-out demo scan SEED, 128 lines after the alarm, from t13."""
    from copilot.contracts import TipMap
    r = G.demo_job(SEED)
    d = dict(x=r["x"][None], map=r["map"][None].astype(np.float16), relief=np.array([min(r["relief"], 14.0)]), px=np.ones(1))
    recentred = G.score({"one": d})
    err = float(d["err"][0])
    est = TipMap(line=0, first_line=0, pixel_size_nm=1.0, kernel=recentred(d["K"][0]), valid_depth_nm=float(d["relief"][0]))
    true = TipMap(line=0, first_line=0, pixel_size_nm=1.0, kernel=np.maximum(np.asarray(r["map"], np.float32), -200.0), valid_depth_nm=G.sim.MAX_DEPTH)
    return est, true, err


def main(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from copilot import contracts as c
    from copilot.contracts import TipMap
    from copilot.viewer.replay import _font
    from copilot.viewer.session import Playback
    from copilot.viewer.session_figure import _ALERT, _BLUE, _DELIVERED_RGB, _GREY, _INK, _INK2, _LINE, height_limits, truth_frame
    from copilot.viewer.tip_body import PX_PER_NM, TipBody
    from copilot.viewer.tip_compare import error_curve, estimate_at, read_truth

    # (a), (b): the recorded run, as make_fig_tip.py
    play = Playback(folder)
    truth = read_truth(Path(folder) / "truth_000.json")
    numbers = truth_frame(play.full, truth, limits=height_limits(play.full)).numbers
    view = play.full.views[0]
    n = view.lines_done
    curve = error_curve(view, truth)
    est_b, true_b = estimate_at(view, n - 1), truth.tip(n - 1)
    reach_b = est_b.valid_depth_nm if isinstance(est_b, TipMap) else None
    nominal, tip = numbers["tip_nominal_nm"], numbers["tip_nm"]
    # (c)
    est_c, true_c, err_c = second_example()

    def picture(tip_, colour, reach, nominal_tip):
        body = TipBody()
        body.main = colour
        body.aim(tip_, nominal_tip, reach)
        body.advance(math.inf)
        return body.picture(*G.BIG)

    pairs = [[picture(est_b, None, reach_b, view.header.nominal_tip), picture(true_b, _DELIVERED_RGB, reach_b, view.header.nominal_tip)],
             [picture(est_c, None, est_c.valid_depth_nm, c.NOMINAL_TIP), picture(true_c, _DELIVERED_RGB, est_c.valid_depth_nm, c.NOMINAL_TIP)]]

    def mask(q):
        return (q[..., 3] > 0) & (q[..., :3].min(axis=-1) < 250)
    rows = np.flatnonzero(np.any([mask(q).any(axis=1) for p in pairs for q in p], axis=0))
    r0, r1 = max(rows[0] - 6, 0), min(rows[-1] + 7, G.BIG[1])
    crops = []
    for p in pairs:
        cols = np.flatnonzero(np.any([mask(q).any(axis=0) for q in p], axis=0))
        c0, c1 = max(cols[0] - 6, 0), min(cols[-1] + 7, G.BIG[0])
        crops.append([q[r0:r1, c0:c1] for q in p])
    ch = r1 - r0

    cm = 1 / 2.54
    W, H = 17.0, 4.0                                       # cm
    room = (5.1, 5.3)                                      # cm of width for each comparison
    inch = min(2.05 * cm / ch, *((r - 0.12) * cm / (2 * p[0].shape[1]) for r, p in zip(room, crops)))   # one scale for both
    gap = 0.12                                             # cm between estimated and true
    sep = 11.55                                            # cm: the separator between (a)+(b) and (c)
    centres = (8.85, 14.3)                                 # cm: middle of each comparison
    y_pic, y_word, y_err = 1.30, 1.17, 0.25                # cm from the bottom
    with matplotlib.rc_context({"font.family": [_font()], "font.size": 8, "text.color": _INK, "axes.edgecolor": "#c2c2c2",
                                "text.parse_math": False}):
        fig = plt.figure(figsize=(W * cm, H * cm), dpi=600)
        fig.set_facecolor("white")

        def fx(x):
            return x / W

        def fy(y):
            return y / H

        # (a) tip error over the scan, as make_fig_tip.py
        ax = fig.add_axes((fx(1.05), fy(0.75), fx(4.95), fy(2.6)))
        line = np.arange(view.header.n_lines)
        ax.plot(line, curve["nominal"], color=_GREY, lw=1.1, ls=(0, (4, 2.5)))
        ax.plot(line, curve["estimate"], color=_BLUE, lw=1.3)
        for ev in view.events:
            ax.vlines(ev.line, 0, nominal - 0.35, color=_ALERT, lw=1.0)       # ends below the dashed line: its label stays clear
        top = 1.12 * max(np.nanmax(curve["nominal"]), np.nanmax(np.nan_to_num(curve["estimate"])), 1.0)
        ax.set(xlim=(0, view.header.n_lines), ylim=(0, top))
        ax.set_xticks([0, view.header.n_lines // 2, view.header.n_lines])
        ax.set_yticks([0, 2.5, 5, 7.5], ["0", "2.5", "5", "7.5"])
        ax.tick_params(labelsize=7.5, colors=_INK2, length=0, pad=3)
        ax.tick_params(axis="y", pad=4)
        ax.grid(True, axis="y", color=_LINE, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("scan line", fontsize=7.5, color=_INK2, labelpad=1)
        ax.set_ylabel("tip error (nm)", fontsize=7.5, color=_INK2, labelpad=2)
        ax.text(view.header.n_lines + 14, nominal + 0.25, f"fresh tip assumed: {nominal:.1f} nm", ha="right", va="bottom", fontsize=7.5, color=_INK2, clip_on=False)
        ax.text(view.header.n_lines + 14, 4.2, f"estimated tip: {tip:.1f} nm", ha="right", va="bottom", fontsize=8.5, color=_BLUE, weight="semibold", clip_on=False)
        ax.text(view.header.n_lines + 14, 4.15, "median after the change", ha="right", va="top", fontsize=7, color=_BLUE)
        if view.events:
            ax.text(view.events[0].line + 8, 6.3, "tip change\ndetected", ha="left", va="center", fontsize=7, color=_ALERT, linespacing=1.0)

        title_y = fy(H - 0.25)
        fig.text(fx(0.15), title_y, "Tip error over the scan", fontsize=9, weight="semibold", va="center")
        fig.text(fx(centres[0]), title_y, "Tip at the end of the scan", fontsize=9, weight="semibold", va="center", ha="center")
        fig.text(fx(centres[1]), title_y, "Second example: asymmetric tip", fontsize=9, weight="semibold", va="center", ha="center")
        fig.text(fx(centres[1]), fy(H - 0.62), "not seen in training", fontsize=7.5, color=_INK2, va="center", ha="center")

        # (b), (c)
        bar_ax = None
        for k, (pair, err) in enumerate(zip(crops, (tip, err_c))):
            cw = pair[0].shape[1]
            w_cm = cw * inch / cm
            for j, (q, word, colour) in enumerate(((pair[0], "estimated", _BLUE), (pair[1], "true\n(simulation only)", _INK2))):
                x0 = centres[k] - w_cm - gap / 2 if j == 0 else centres[k] + gap / 2
                a = fig.add_axes((fx(x0), fy(y_pic), fx(w_cm), fy(ch * inch / cm)))
                a.imshow(q, extent=(0, cw, 0, ch), aspect="equal", interpolation="antialiased")
                a.set(xlim=(0, cw), ylim=(0, ch))
                a.set_axis_off()
                fig.text(fx(x0 + w_cm / 2), fy(y_word), word, ha="center", va="top", fontsize=7.5, color=colour, linespacing=1.0)
                bar_ax = a
            fig.text(fx(centres[k]), fy(y_err), f"error {err:.1f} nm", ha="center", va="center", fontsize=8, color=_BLUE, weight="semibold")
        cw = crops[1][1].shape[1]                          # one bar for both: same scale; above the last picture
        bar = 10 * PX_PER_NM
        bar_ax.plot([cw - bar, cw], [ch * 1.06] * 2, color=_INK, lw=1.2, clip_on=False, solid_capstyle="butt")
        bar_ax.text(cw - bar - 0.04 * cw, ch * 1.06, "10 nm", ha="right", va="center", fontsize=7, clip_on=False)
        fig.add_artist(plt.Line2D([fx(sep)] * 2, [fy(0.15), fy(H - 0.1)], color="#555555", lw=1.6))
        fig.savefig(OUT, dpi=600, facecolor="white")
        plt.close(fig)

    print(f"numbers: (a)/(b) estimated {tip:.3f} nm, fresh tip assumed {nominal:.3f} nm, events at {[e.line for e in view.events]}, lines {n}; "
          f"(c) seed {SEED}, error {err_c:.3f} nm")
    print(f"wrote {OUT}")
    assert (round(tip, 1), round(nominal, 1)) == (0.9, 7.5), (tip, nominal)
    assert abs(err_c - 0.899) < 0.01, err_c                # fig_tip_gallery.txt: 0.899 nm, rank 15 of 30
    from PIL import Image
    with Image.open(OUT) as im:
        assert im.size[0] >= 4000, im.size
    print("all checks passed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "F:/MicroHack_3_ext/mcp_agent_runs/n24/session")
