"""Two pages of a session that stand outside the live picture: the tuning before the scan and the agent's report at the end.

    page = setup_frame(session, folder)          # None if the session was not tuned
    page = report_frame(session, folder)         # None if there is no report
    page.fig, page.texts                         # 1920 x 1080; the words on it, for tests

Numbers and line ranges come from the logs and `tuning.json` (`copilot.mcp.report`, `copilot.mcp.tuning`), the report's text from the agent.
"""
from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib.patches import Rectangle

from copilot.viewer.replay import _font
from copilot.viewer.session import Session, goal_now, is_simulated, quality_now, quality_value, start_choice
from copilot.viewer.session_figure import (_ALERT, _AXIS, _BLUE, _GOOD, _GREY, _INK, _INK2, _LINE, _WARN, H, W, SessionFigure, _px, _Rows)

__all__ = ["setup_frame", "report_frame"]

_NAMES = (("line_rate_hz", "Lines per second", "{:.2f}"), ("Ki", "Integral gain Ki (1/s)", "{:.0f}"), ("Kp", "Proportional gain Kp", "{:.2g}"),
          ("setpoint_nm", "Setpoint (nm)", "{:.1f}"))


def _page(title: str, sub: str, session: Session, state: str) -> SessionFigure:
    pic = SessionFigure()
    pic.fig.set_facecolor("white")
    pic._text("title", 40, 50, title, 29, weight="bold")
    pic._text("subtitle", 40 + pic._width(title, 29, "bold") + 22, 54, sub, 18, colour=_INK2)
    x = W - 40
    if is_simulated(session.views[0]):
        x = pic._chip("simulated", x, 50, "SIMULATED SCAN", fill=("white", _INK), ink=_INK) - 14
    pic._chip("state", x, 50, state, fill=(_BLUE, _BLUE), ink="white")
    pic._rule(40, W - 40, 92)
    return pic


def _style() -> dict:
    return {"font.family": [_font()], "text.color": _INK, "axes.edgecolor": _AXIS, "axes.linewidth": 1.0, "text.parse_math": False}


def _quote(pic, name, x, y, width, text, lines, size=16.5) -> float:
    """The agent's words with a blue bar; returns the y below them."""
    top, step = y, round(size * 1.65)
    pic._text("", x + 20, y + 11, "The agent's words:", 14, colour=_INK2)
    y += 28
    told = pic._wrap(text, size, width - 20, lines)
    for line in told:
        pic._text("", x + 20, y + 12, line, size)
        y += step
    pic.fig.add_artist(Rectangle(_px(x, top, 4, y - top)[:2], 4 / W, (y - top) / H, fc=_BLUE, ec="none", transform=pic.fig.transFigure))
    pic.texts[name] = " ".join(told)
    return y


def setup_frame(session: Session, folder, upto: int | None = None) -> SessionFigure | None:
    """Every trial scan on the test patch, and what the agent made of it. upto: only so many trials and no result yet, for the video."""
    from copilot.mcp.tuning import read_runs

    runs = read_runs(folder)
    if not runs or not session.views:
        return None
    chosen, reason = start_choice(session.views[0])
    run = next((r for r in reversed(runs) if r["met"] and abs(r["best"]["settings"]["line_rate_hz"] - chosen.get("line_rate_hz", -1)) < 0.01), runs[-1])
    applied = bool(chosen)
    with matplotlib.rc_context(_style()):
        pic = _page("Before the scan", "the agent tunes the settings on a test patch", session, "TUNING")
        x, width, y = 40, 760, 118
        goal = goal_now(session)
        if goal is not None and goal.args.get("text"):
            pic._text("", x, y + 6, "Goal", 16, weight="semibold", colour=_INK2)
            y += 34
            for line in pic._wrap(goal.args["text"], 21, width, 3, weight="semibold"):
                pic._text("", x, y + 10, line, 21, weight="semibold")
                y += 36
            pic.texts["goal_main"] = goal.args["text"]
            y += 22
        now, new = run["start"], dict(run["best"])
        cols = (x + 400, x + 560, x + 730)
        for label, cx in (("before", cols[0]), ("now" if applied else "found, not used", cols[2])):
            if upto is None or cx == cols[0]:
                pic._text("", cx, y + 8, label, 15, colour=_INK2, ha="right")
        y += 32
        final = {**now["settings"], **chosen} if applied else new["settings"]
        rows = [("Whole scan", f"{now['whole_scan_s']:.0f} s", f"{new['whole_scan_s']:.0f} s", True),
                ("Image error, estimate", f"{now['image_error_nm']:.2f} nm", f"{new['image_error_nm']:.2f} nm", True)]
        rows += [(label, form.format(now["settings"][k]), form.format(final[k]), False) for k, label, form in _NAMES]
        for k, (label, a, b, strong) in enumerate(rows):
            size, weight = (20, "semibold") if strong else (16, "normal")
            pic._rule(x, x + width - 30, y)
            row = y + (26 if strong else 21)
            pic._text("", x, row, label, 16)
            pic._text(f"before_{k}", cols[0], row, a, size, weight=weight, ha="right", colour=_INK2)
            if upto is None:
                pic._text(f"now_{k}", cols[2], row, b, size, weight=weight, ha="right", colour=_BLUE if strong else _INK)
            y += 52 if strong else 42
        y += 26
        if reason and upto is None:
            y = _quote(pic, "quote", x, y, width, reason, 5)

        left, top, w, h = 930, 190, 930, 720
        n_lines = run["n_lines"]
        ax = pic.fig.add_axes(_px(left, top, w, h), label="trials")
        seconds = np.array([m["s_per_line"] * n_lines for m in run["tried"]])
        error = np.array([m["error_nm"] for m in run["tried"]], float)
        lost = np.array([m["rejected"] for m in run["tried"]])
        good = ~lost & np.isfinite(error)
        top_y = max(float(error[good].max()) * 1.5, run["target_nm"] * 1.8)
        low_y = min(float(error[good].min()) * 0.7, run["target_nm"] * 0.6)
        ax.set(xlim=(float(seconds.min()) * 0.75, float(seconds.max()) * 1.35), ylim=(low_y, top_y))
        ax.set(xscale="log", yscale="log")
        ax.axhline(run["target_nm"], color=_INK, lw=1.8, ls=(0, (4, 3)), zorder=2)
        tried = np.arange(len(good)) < (len(good) if upto is None else upto)
        ax.scatter(seconds[good & tried], error[good & tried], s=120, color=_BLUE, alpha=0.45, lw=0, zorder=3, gid="trials")
        shown = [(0, _INK, "before"), (run["best_index"], _GOOD, "found" if run["met"] else "nearest")]
        for i, colour, label in shown[:1] if upto is not None else shown:
            ax.scatter(seconds[i], error[i], s=300, color=colour, edgecolor="white", lw=2, zorder=5)
            ax.annotate(label, (seconds[i], error[i]), xytext=(0, 18 if i == 0 else -18), textcoords="offset points", ha="center", va="bottom" if i == 0 else "top", fontsize=17, fontweight="semibold", color=colour, zorder=6,
                        bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85})
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
        for axis, ticks, (lo, hi) in ((ax.xaxis, (10, 20, 30, 50, 100, 200, 300, 500, 1000), ax.get_xlim()), (ax.yaxis, (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2, 5, 10), ax.get_ylim())):
            axis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
            axis.set_minor_locator(NullLocator())
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(labelsize=15, colors=_INK2, length=0, pad=8)
        ax.grid(True, color=_LINE, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        pic._text("trials_title", left - 60, 122, f"{len(run['tried']) if upto is None else upto} trial scans of a test patch", 18, weight="semibold")
        pic._text("", left - 60, 154, "image error from lag and noise, nm rms, estimate", 15, colour=_INK2)
        pic._text("", left + w, top + h + 52, "time for the whole scan, s", 15, colour=_INK2, ha="right")
        pic._text("target", left + w, 154, f"- -  largest error allowed: {run['target_nm']:.2f} nm", 15, ha="right")
        more = f" The agent ran {len(runs)} searches; this is the one it used." if len(runs) > 1 and applied else ""
        n_lost = int((~good).sum())
        pic._text("sources", 40, 1048, "The test patch is another piece of the same kind of sample, scanned with a fresh tip; the area of the scan is not touched."
                  + (f" Not shown: {n_lost} trial{'s' if n_lost > 1 else ''} that lost contact." if n_lost else "") + more, 13.5, colour=_INK2)
        pic.fig.canvas.draw()
    return pic


def report_frame(session: Session, folder) -> SessionFigure | None:
    """Left: the agent's report, as it wrote it. Right: the scans with the line ranges from the log."""
    from copilot.mcp import report
    from copilot.viewer.session_figure import height_limits

    text = report.read(folder)
    if not text or not session.views:
        return None
    known = report.facts(session.views, folder)
    n, odd = report.check_numbers(text, known)
    with matplotlib.rc_context(_style()):
        pic = _page("Report", "written by the agent", session, "REPORT")
        x, width, bottom = 40, 900, 1010
        blocks = [b.strip() for b in text.replace("\r", "").split("\n") if b.strip()]
        for size in (19, 17.5, 16, 14.5, 13.5):           # the largest type that fits
            step, plan, y = round(size * 1.62), [], 124
            for b in blocks:
                head = b.startswith("#")
                words = b.lstrip("# ").replace("**", "").replace("`", "")
                indent = 22 if b.startswith(("- ", "* ")) else 0
                y += round(size * (0.9 if head else 0.25))
                for line in pic._wrap(words, size + 1 if head else size, width - indent, 99, weight="semibold" if head else "normal"):
                    plan.append((x + (0 if line.startswith(("- ", "* ")) else indent), y, line, size + 1 if head else size, "semibold" if head else "normal"))
                    y += step
            if y <= bottom:
                break
        for k, (px, py, line, s, weight) in enumerate(plan):
            if py <= bottom:
                pic._text("", px, py, line, s, weight=weight)
        pic.texts["report"], pic.texts["report_cut"] = text, "yes" if y > bottom + step else ""
        check = (f"All {n} numbers in the text are in the records of the session." if n and not odd else f"Not found in the records of the session: {', '.join(odd)}." if odd else "")
        pic._text("numbers", 40, 1048, check, 14.5, colour=_ALERT if odd else _INK2)

        limits, last = height_limits(session), len(session.views) - 1
        scans = [0, last] if last else [0]
        side = 410 if last else 540
        for j, k in enumerate(scans):
            view, left, top = session.views[k], 1030 + j * 440, 176
            rows = _Rows(view)
            rows.update(view, limits)
            pic._text(f"scan_{k}", left, 130, f"Scan {k + 1}", 19, weight="semibold")
            q = quality_now(view)
            value = None if q is None else quality_value(q)
            pic._text(f"quality_{k}", left + side, 131, "no quality number" if value is None else f"quality {value:.2f}", 16, ha="right", colour=_INK2)
            ax, box = pic._image_axes(view, left, top, side, side)
            pic._show_rows(ax, rows)
            y = top + side + 34
            ranges = report.line_ranges(view)
            for name, label, colour in (("before_tip_change", "before the tip change" if view.events else "no tip change detected", _GOOD),
                                        ("uncertain", "uncertain", _WARN), ("after_tip_change", "after the tip change", _ALERT)):
                span = ranges[name]
                if span is None:
                    continue
                per = box[3] / view.header.n_lines
                pic.fig.add_artist(Rectangle(_px(left - 14, top + span[0] * per, 8, (span[1] + 1 - span[0]) * per)[:2], 8 / W,
                                             (span[1] + 1 - span[0]) * per / H, fc=colour, ec="none", transform=pic.fig.transFigure, gid=f"range_{name}"))
                pic._rule(left, left + 22, y, colour=colour, lw=8)
                pic._text(f"{name}_{k}", left + 34, y, f"lines {span[0]} to {span[1]}", 15.5, weight="semibold")
                pic._text("", left + 34, y + 24, label, 14.5, colour=_INK2)
                y += 62
            scan = known["scans"][k]
            detail = [f"Scan time {scan['scan_time_s'] // 60:.0f}:{scan['scan_time_s'] % 60:02.0f} min"] if scan["scan_time_s"] is not None else []
            after = scan.get("quality_after_tip_change") or scan.get("quality")
            if after:
                detail += ["Tip: as delivered, no change found" if key == "tip_error_nm" and isinstance(after[key], str) else f"{label} {after[key]:.2f} nm" for label, key in (("Tip error", "tip_error_nm"), ("Lag error", "feedback_lag_nm"), ("Noise", "noise_nm")) if after[key] is not None]
            y += 4
            for line in detail:
                pic._text("", left, y, line, 14.5, colour=_INK2)
                y += 25
        pic._text("sources", 1016, 1048, "Line ranges and errors from the scan logs; estimates, nm rms. The truth is not used.", 13.5, colour=_INK2)
        pic.fig.canvas.draw()
    return pic
