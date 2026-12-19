"""Log viewer, first version: one matplotlib figure of a scan log, as a still, an animation or a live window.

    from copilot.viewer.replay import draw, replay, follow, view_at
    fig = draw(ScanView.from_log("scan.jsonl"))               # finished or partial log -> Figure
    fig = draw(view, upto_line=120)                           # the state as it was after line 120
    replay("scan.jsonl", out="scan.gif", every=8, fps=10)     # or out="scan.png", or no out: a window
    follow("scan.jsonl")                                      # window that follows a growing log

Command line, from the repo root: `conda run -n microhack python -m copilot.viewer --help`
(self-check: `conda run -n microhack python -m copilot.viewer --selfcheck`).

Panels: (a) height image, trace, line offsets removed (`_levelled`); (b) error channel, trace (the retrace
height where the log has no error channel); (c) tip event probability against the scan line and, where
logged, the quality scores; (d) the current tip estimate as a 3D surface at the scan's pixel size, and
after a tip event the tip before that event beside it; (e) a status line on top and the last messages
below. Lines not scanned yet stay blank; every tip event is a red line in the images and in the curves.

`draw` needs no display (it builds a plain `matplotlib.figure.Figure`); only the window modes import
pyplot. Lengths in nm. Line numbers count from 0, the status line shows "line k of n" with k lines done.
"""
from __future__ import annotations

import math
import time
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from copilot.contracts import NOMINAL_TIP, TipParams, render_tip
from copilot.log import LogFollower
from copilot.viewer.scan_view import ScanView

__all__ = ["draw", "replay", "follow", "view_at", "colour_limits", "FIGSIZE"]

FIGSIZE = (12.8, 7.2)             # inches, 16:9: 1920 x 1080 px at dpi 150
TIP_HALF_WIDTH_NM = 20.0          # lateral half-width of the tip panels
_TIP_VIEW = (26.0, -58.0)         # elevation, azimuth of every tip panel (degrees)
_MAX_MESSAGES = 3

# colours: neutral inks, one hue per quantity, red only for tip events and alarms
_INK, _INK2, _GRID, _AXIS, _BLANK = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
_C_EVENT_P, _C_Q_TIP, _C_Q_GENERAL, _C_ALERT = "#257de0", "#f47230", "#00b894", "#dc3c3d"
_TIP_NOW = LinearSegmentedColormap.from_list("tip_now", ["#0e3d7e", "#257de0", "#9dc8f7", "#e4f0fe"])
_TIP_OLD = LinearSegmentedColormap.from_list("tip_old", ["#5c5c5c", "#9a9a9a", "#cfcfcf", "#eeeeee"])

# layout in figure fractions (x0, y0, width, height)
_SLOT_IMAGE = ((0.055, 0.528, 0.295, 0.357), (0.372, 0.528, 0.295, 0.357))
_SLOT_CURVES = (0.055, 0.195, 0.585, 0.235)
_SLOT_TIP = ((0.690, 0.535, 0.300, 0.375), (0.690, 0.135, 0.300, 0.375))
_Y_STATUS, _Y_MESSAGES = 0.957, 0.108


@lru_cache(maxsize=1)
def _font() -> str:
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((name for name in ("Segoe UI", "Helvetica Neue", "Arial") if name in have), "DejaVu Sans")


def _rc() -> dict:
    return {"font.family": [_font()], "font.size": 9.0, "text.color": _INK,
            "axes.titlesize": 10.0, "axes.titleweight": "semibold", "axes.titlelocation": "left",
            "axes.titlepad": 5.0, "axes.labelsize": 9.0, "axes.labelcolor": _INK2, "axes.edgecolor": _AXIS,
            "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
            "xtick.color": _INK2, "ytick.color": _INK2, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
            "xtick.major.size": 3.0, "ytick.major.size": 3.0, "grid.color": _GRID, "grid.linewidth": 0.6,
            "lines.linewidth": 1.8, "legend.fontsize": 8.5, "legend.frameon": False,
            "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white"}


# ----------------------------------------------------------------------------------------------------------
# state at an earlier line
# ----------------------------------------------------------------------------------------------------------
def view_at(view: ScanView, upto_line: int | None) -> ScanView:
    """The scan as a follower had it right after all records of line `upto_line` (counted from 0) were
    written: later lines blank, later events, quality records, actions, commands and messages gone, no end
    record. None, or a line at or beyond the last one scanned, returns `view` itself. Records without a
    line number (messages and commands may have none) cannot be placed in time and are kept."""
    if view.header is None or upto_line is None or upto_line >= view.lines_done - 1:
        return view
    n = max(int(upto_line) + 1, 0)
    out = ScanView()
    out.update([view.header])
    for name in ("height_trace", "height_retrace", "error_trace", "error_retrace", "t_start_s",
                 "line_duration_s", "p_event", "tip_confidence", "quality_general", "quality_tip",
                 "class_probs"):
        getattr(out, name)[:n] = getattr(view, name)[:n]
    out.stripe_state[:n] = view.stripe_state[:n]
    out.tips[:n] = view.tips[:n]
    out.lines_done = n
    out.events = [e for e in view.events if e.line < n]
    out.quality = [q for q in view.quality if q.line < n]
    out.actions = [a for a in view.actions if a.line < n]
    out.commands = [r for r in view.commands if r.line is None or r.line < n]
    out.messages = [m for m in view.messages if m.line is None or m.line < n]
    out.tip_maps = [m for m in view.tip_maps if m.line < n]
    out.unknown = list(view.unknown)
    return out


# ----------------------------------------------------------------------------------------------------------
# what is drawn
# ----------------------------------------------------------------------------------------------------------
def _levelled(image: np.ndarray) -> np.ndarray:
    """Line offsets removed (display only): each line is shifted by the median of its difference to the line
    before, the first line by its own median. A line's plain median would jump where structure covers more
    or less than half of it. Causal: later lines never change earlier ones. Lines without data stay NaN."""
    out = np.full(image.shape, np.nan)
    rows = np.isfinite(image).any(axis=1)
    if rows.any():
        z = np.asarray(image[rows], dtype=np.float64)
        steps = np.concatenate([[np.nanmedian(z[0])], np.nanmedian(np.diff(z, axis=0), axis=1)])
        out[rows] = z - np.cumsum(steps)[:, None]
    return out


def _has(image: np.ndarray) -> bool:
    return bool(np.isfinite(image).any())


def _error_image(view: ScanView) -> tuple[np.ndarray, str] | None:
    for name, title in (("error_trace", "Error signal, trace"), ("error_retrace", "Error signal, retrace")):
        if _has(getattr(view, name)):
            return getattr(view, name), title
    return None


def colour_limits(view: ScanView) -> dict:
    """Colour limits `draw` would choose for this state: {"height": (lo, hi), "error": (lo, hi) or None}.
    Height: 0.5th to 99.8th percentile of the levelled trace and retrace; error: symmetric about 0 at the
    99.5th percentile of |error|. `replay` takes them from the finished log so the colours hold still."""
    out: dict = {"height": None, "error": None}
    if view.header is None:
        return out
    h = np.concatenate([_levelled(view.height_trace).ravel(), _levelled(view.height_retrace).ravel()])
    h = h[np.isfinite(h)]
    if h.size:
        lo, hi = (float(v) for v in np.percentile(h, [0.5, 99.8]))
        if hi - lo < 1e-6:
            lo, hi = lo - 0.5, hi + 0.5
        out["height"] = (lo, hi)
    err = _error_image(view)
    if err is not None:
        e = np.abs(err[0][np.isfinite(err[0])])
        top = float(np.percentile(e, 99.5)) if e.size else 0.0
        out["error"] = (-max(top, 1e-6), max(top, 1e-6))
    return out


def _clock(view: ScanView) -> str:
    """Instrument time at the end of the last scanned line."""
    if view.lines_done == 0:
        return "t = 0 s"
    t = view.t_start_s[view.lines_done - 1] + np.nan_to_num(view.line_duration_s[view.lines_done - 1])
    if not math.isfinite(t):
        return "no instrument clock"
    return f"t = {t:.1f} s" if t < 600 else f"t = {int(t // 60)} min {t % 60:02.0f} s"


def _label(kind: str) -> str:
    return kind.replace("_", " ")


def _image_axes(fig: Figure, slot, n_lines: int, n_px: int, name: str):
    """Axes with the scan's aspect ratio in the upper left of `slot`, and a colour-bar axes of the same
    height beside it."""
    x0, y0, w, h = slot
    fw, fh = fig.get_size_inches()
    bar_w, bar_pad, bar_text = 0.011, 0.007, 0.040
    iw = min((w - bar_w - bar_pad - bar_text) * fw, h * fh * n_px / n_lines)
    ih = iw * n_lines / n_px
    ax = fig.add_axes((x0, y0 + h - ih / fh, iw / fw, ih / fh), label=name)
    cax = fig.add_axes((x0 + iw / fw + bar_pad, y0 + h - ih / fh, bar_w, ih / fh), label=name + "_colourbar")
    return ax, cax


def _draw_image(fig: Figure, slot, view: ScanView, image: np.ndarray, *, name: str, title: str, unit: str,
                cmap: str, clim, show_y: bool) -> None:
    hd = view.header
    px = hd.pixel_size_nm
    ax, cax = _image_axes(fig, slot, hd.n_lines, hd.n_px, name)
    ax.set_facecolor(_BLANK)
    lo, hi = clim if clim is not None else (0.0, 1.0)
    im = ax.imshow(np.ma.masked_invalid(image), cmap=cmap, vmin=lo, vmax=hi, origin="upper", aspect="auto",
                   interpolation="nearest", extent=(0.0, hd.n_px * px, hd.n_lines * px, 0.0))
    for ev in view.events:
        y = (ev.line + 0.5) * px
        ax.axhline(y, color="white", lw=2.6, alpha=0.9, gid="event_marker_halo")
        ax.axhline(y, color=_C_ALERT, lw=1.3, gid="event_marker")
    ax.set_title(title)
    ax.set_xlabel("x (nm)")
    if show_y:
        ax.set_ylabel("y (nm)")
    else:
        ax.tick_params(labelleft=False)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5, integer=True))
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    bar = fig.colorbar(im, cax=cax)
    bar.set_label(unit, labelpad=3)
    bar.outline.set_edgecolor(_AXIS)
    bar.outline.set_linewidth(0.8)
    bar.ax.yaxis.set_major_locator(ticker.MaxNLocator(5))


def _mark_events(ax, view: ScanView, *, with_text: bool) -> None:
    n = view.header.n_lines
    for i, ev in enumerate(view.events):
        if ev.onset_line is not None and ev.onset_line != ev.line:
            ax.axvline(ev.onset_line, color=_C_ALERT, lw=0.9, ls=(0, (2, 2)), gid="event_onset")
        ax.axvline(ev.line, color=_C_ALERT, lw=1.3, gid="event_marker")
        if with_text:
            right = ev.line < 0.72 * n
            ax.annotate(f"{_label(ev.kind)}, line {ev.line}", xy=(ev.line, (0.5, 0.24, 0.76)[i % 3]),
                        xycoords=("data", "axes fraction"), xytext=(6 if right else -6, 0),
                        textcoords="offset points", ha="left" if right else "right", va="center", fontsize=8.5,
                        color=_INK, gid="event_text",
                        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.85})


def _draw_curves(fig: Figure, slot, view: ScanView) -> None:
    hd = view.header
    x0, y0, w, h = slot
    lines = np.arange(hd.n_lines)
    has_p = _has(view.p_event)
    goal = np.full(hd.n_lines, np.nan)
    for q in view.quality:
        if q.goal is not None and 0 <= q.line < hd.n_lines:
            goal[q.line] = q.goal
    series = [(name, colour, style, values) for name, colour, style, values in
              (("general", _C_Q_GENERAL, "-", view.quality_general), ("tip", _C_Q_TIP, "-", view.quality_tip),
               ("goal", _INK2, (0, (4, 2)), goal)) if _has(values)]
    if not has_p and not series:
        fig.text(x0 + 0.5 * w, y0 + 0.5 * h, "No tracker or quality records in this log", ha="center",
                 va="center", color=_INK2, fontsize=10, gid="no_curves")
        return
    gap = 0.075 if has_p and series else 0.0
    h_each = (h - gap) / (2 if has_p and series else 1)
    ax_p = ax_q = None
    if has_p:
        ax_p = fig.add_axes((x0, y0 + h - h_each, w, h_each), label="p_event")
        ax_p.plot(lines, view.p_event, color=_C_EVENT_P, gid="p_event")
        ax_p.set_ylim(-0.04, 1.04)
        ax_p.set_yticks([0.0, 0.5, 1.0])
        ax_p.set_ylabel("p (event)")
        ax_p.set_title("Tip event probability")
        _mark_events(ax_p, view, with_text=True)
    if series:
        ax_q = fig.add_axes((x0, y0, w, h_each), label="quality")
        for name, colour, style, values in series:
            ax_q.plot(lines, values, color=colour, ls=style, lw=1.2 if name == "goal" else 1.8, label=name,
                      gid="quality_" + name)
        lo = min(float(np.nanmin(v)) for *_, v in series)
        hi = max(float(np.nanmax(v)) for *_, v in series)
        if 0.0 <= lo and hi <= 1.0:
            ax_q.set_ylim(-0.04, 1.04)
            ax_q.set_yticks([0.0, 0.5, 1.0])
        else:
            pad = 0.08 * max(hi - lo, 1e-6)
            ax_q.set_ylim(lo - pad, hi + pad)
        ax_q.set_ylabel("quality")
        ax_q.set_title("Quality")
        ax_q.legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=len(series), borderaxespad=0.0,
                    handlelength=1.8, columnspacing=1.4, labelcolor=_INK2)
        _mark_events(ax_q, view, with_text=not has_p)
    for ax in (ax_p, ax_q):
        if ax is None:
            continue
        ax.set_xlim(0, max(hd.n_lines - 1, 1))
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        ax.yaxis.set_label_coords(-0.052, 0.5)
    bottom = ax_q if ax_q is not None else ax_p
    bottom.set_xlabel("scan line")
    if ax_p is not None and ax_q is not None:
        ax_p.tick_params(labelbottom=False)


def _draw_tip(fig: Figure, slot, tip: TipParams, pixel_size_nm: float, *, name: str, title: str,
              cmap) -> None:
    """Tip kernel (apex up, as a sharp spike is imaged) on the scan's pixel grid, top `depth` nm."""
    x0, y0, w, h = slot
    half_px = max(int(math.ceil(TIP_HALF_WIDTH_NM / pixel_size_nm)), 6)
    half_nm = half_px * pixel_size_nm
    depth = 1.5 * half_nm
    z = np.maximum(render_tip(tip, pixel_size_nm, half_px), -depth)
    u = np.arange(-half_px, half_px + 1) * pixel_size_nm
    uu, vv = np.meshgrid(u, u)
    ax = fig.add_axes((x0, y0, w, h - 0.03), projection="3d", label=name)
    ax.plot_surface(uu, vv, z, cmap=cmap, vmin=-depth, vmax=0.0, rstride=1, cstride=1, linewidth=0.25,
                    edgecolor=(0.1, 0.1, 0.1, 0.35), antialiased=True, shade=False, gid=name + "_surface")
    ax.set_xlim(-half_nm, half_nm)
    ax.set_ylim(-half_nm, half_nm)
    ax.set_zlim(-depth, 0.0)
    ax.set_box_aspect((1.0, 1.0, 0.75), zoom=0.92)
    ax.view_init(elev=_TIP_VIEW[0], azim=_TIP_VIEW[1])
    step = _nice_step(half_nm)
    ticks = np.arange(-math.floor(half_nm / step) * step, half_nm + 1e-9, step)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_zticks(np.arange(-math.floor(depth / step) * step, 1e-9, step))
    ax.set_xlabel("x (nm)", labelpad=-4)
    ax.set_ylabel("y (nm)", labelpad=-4)
    ax.set_zlabel("z (nm)", labelpad=-3)
    ax.tick_params(pad=-2, labelsize=8)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        axis.pane.set_edgecolor(_AXIS)
        axis.line.set_color(_AXIS)
        axis._axinfo["grid"].update({"color": _GRID, "linewidth": 0.6})   # no public setter for 3D grid lines
    fig.text(x0 + 0.012, y0 + h - 0.004, title, fontsize=10, fontweight="semibold", va="top", gid=name + "_title")


def _nice_step(half_nm: float) -> float:
    raw = half_nm / 2.0
    mag = 10.0 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1.0, 2.0, 5.0, 10.0) if m * mag >= raw * 0.99)


def _draw_text(fig: Figure, view: ScanView) -> None:
    hd = view.header
    alarm = bool(view.quality) and bool(view.quality[-1].alarm)
    state = (f"finished ({view.end.reason})" if view.end is not None
             else "scanning" if view.lines_done < hd.n_lines else "all lines in, no end record")
    fig.text(0.02, _Y_STATUS, f"Scan {hd.scan_id}", fontsize=15, fontweight="semibold", va="center", gid="scan_id")
    fig.text(0.372, _Y_STATUS, f"line {view.lines_done} of {hd.n_lines}", fontsize=12, va="center",
             gid="line_count")
    fig.text(0.515, _Y_STATUS, _clock(view), fontsize=12, va="center", gid="clock")
    fig.text(0.69, _Y_STATUS, f"{hd.n_px * hd.pixel_size_nm:g} x {hd.n_lines * hd.pixel_size_nm:g} nm, "
             f"{hd.pixel_size_nm:g} nm/px", fontsize=10, color=_INK2, va="center", gid="scan_size")
    fig.text(0.985, _Y_STATUS, ("quality alarm, " if alarm else "") + state, fontsize=11, ha="right", va="center",
             fontweight="semibold" if alarm else "normal", gid="status")
    if alarm:
        fig.add_artist(Line2D([0.02, 0.985], [0.928, 0.928], color=_C_ALERT, lw=2.0, transform=fig.transFigure,
                              gid="alarm_rule"))
    else:
        fig.add_artist(Line2D([0.02, 0.985], [0.928, 0.928], color=_GRID, lw=1.0, transform=fig.transFigure))
    fig.add_artist(Line2D([0.02, 0.985], [0.123, 0.123], color=_GRID, lw=1.0, transform=fig.transFigure))
    fig.text(0.02, _Y_MESSAGES, "Messages", fontsize=8.5, color=_INK2, va="top")
    shown = view.messages[-_MAX_MESSAGES:]
    if not shown:
        fig.text(0.085, _Y_MESSAGES, "none", fontsize=9, color=_INK2, va="top", gid="message")
    for i, m in enumerate(shown):
        y = _Y_MESSAGES - i * 0.031
        where = "" if m.line is None else f"line {m.line}"
        text = " ".join(str(m.text).split())
        if len(text) > 150:
            text = text[:147] + "..."
        warn = m.level != "info"
        fig.text(0.085, y, where, fontsize=9, color=_INK2, va="top")
        fig.text(0.140, y, m.level.replace("_", " "), fontsize=9, color=_INK if warn else _INK2, va="top",
                 fontweight="semibold" if warn else "normal")
        fig.text(0.205, y, text, fontsize=9, va="top", gid="message")


def draw(view: ScanView, fig: Figure | None = None, *, upto_line: int | None = None,
         height_clim: tuple[float, float] | None = None, error_clim: tuple[float, float] | None = None) -> Figure:
    """Draw the state of `view` into `fig` (cleared first; None makes a new 12.8 x 7.2 inch Figure).

    upto_line: show the scan as it was after that line (see `view_at`); None shows everything received.
    height_clim / error_clim: fixed colour limits in nm; None takes them from the data shown
        (`colour_limits`), which changes while a scan runs.
    Axes carry labels ("height", "error" or "height_retrace", "p_event", "quality", "tip", "tip_before")
    and event markers the gid "event_marker", so a caller can find what was drawn.
    """
    view = view_at(view, upto_line)
    with matplotlib.rc_context(_rc()):
        if fig is None:
            fig = Figure(figsize=FIGSIZE, dpi=100)
        else:
            fig.clear()
        fig.set_facecolor("white")
        if view.header is None:
            fig.text(0.5, 0.5, "Waiting for the log header ...", ha="center", va="center", fontsize=14,
                     color=_INK2, gid="waiting")
            return fig
        hd = view.header
        px = hd.pixel_size_nm
        limits = colour_limits(view)
        h_clim = height_clim if height_clim is not None else limits["height"]
        _draw_image(fig, _SLOT_IMAGE[0], view, _levelled(view.height_trace), name="height",
                    title="Height, trace (line-levelled)", unit="height (nm)", cmap="viridis", clim=h_clim,
                    show_y=True)
        err = _error_image(view)
        if err is not None:
            _draw_image(fig, _SLOT_IMAGE[1], view, err[0], name="error", title=err[1], unit="error (nm)",
                        cmap="RdBu_r", clim=error_clim if error_clim is not None else limits["error"],
                        show_y=False)
        else:
            _draw_image(fig, _SLOT_IMAGE[1], view, _levelled(view.height_retrace), name="height_retrace",
                        title="Height, retrace (line-levelled)", unit="height (nm)", cmap="viridis",
                        clim=h_clim, show_y=False)
        _draw_curves(fig, _SLOT_CURVES, view)

        tip = view.tip
        if tip is not None:
            _draw_tip(fig, _SLOT_TIP[0], tip, px, name="tip", cmap=_TIP_NOW,
                      title=f"Tip estimate after line {max(view.lines_done - 1, 0)}")
        else:
            _draw_tip(fig, _SLOT_TIP[0], hd.nominal_tip or NOMINAL_TIP, px, name="tip", cmap=_TIP_OLD,
                      title="Nominal tip (no estimate since the event)" if view.events
                      else "Nominal tip (no estimate in the log yet)")
        before = next((ev for ev in reversed(view.events) if ev.tip_before is not None), None)
        if before is not None:
            _draw_tip(fig, _SLOT_TIP[1], before.tip_before, px, name="tip_before", cmap=_TIP_OLD,
                      title=f"Tip before the event at line {before.line}")
        else:
            x0, y0, w, h = _SLOT_TIP[1]
            fig.text(x0 + 0.5 * w, y0 + 0.55 * h, "No tip event so far" if not view.events
                     else "Tip event without a tip shape", ha="center", va="center", color=_INK2, fontsize=10,
                     gid="no_tip_before")
        _draw_text(fig, view)
    return fig


# ----------------------------------------------------------------------------------------------------------
# replay and follow
# ----------------------------------------------------------------------------------------------------------
def _frame_lines(lines_done: int, every: int) -> list[int]:
    if lines_done <= 0:
        return [-1]
    every = max(int(every), 1)
    frames = list(range(every - 1, lines_done - 1, every))
    return frames + [lines_done - 1]


def _interactive() -> bool:
    return matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template", "pgf")


def _pause(fig, seconds: float) -> bool:
    """Let the window breathe for `seconds`; False once the window was closed."""
    import matplotlib.pyplot as plt

    if not _interactive():
        time.sleep(seconds)
        return True
    if not plt.fignum_exists(fig.number):
        return False
    fig.canvas.draw_idle()
    plt.pause(max(seconds, 0.001))
    return plt.fignum_exists(fig.number)


def replay(path, *, out=None, every: int = 8, fps: float = 10, dpi: int | None = None) -> Path | None:
    """Step through a finished (or abandoned) log, one frame every `every` lines plus the last line.

    out: None plays in a window and leaves the last frame up until it is closed. A name ending in ".png"
        writes the final frame (dpi 150); ".gif" writes the animation at `fps` (dpi 80, needs Pillow; without
        it the frames go as PNG files into a folder named after `out`). Returns what was written.
    The colour limits are those of the whole log, so they do not move during the replay.
    """
    view = ScanView.from_log(path)
    if view.header is None:
        raise ValueError(f"{path}: no log header found")
    limits = colour_limits(view)
    kw = {"height_clim": limits["height"], "error_clim": limits["error"]}
    frames = _frame_lines(view.lines_done, every)
    if out is None:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=FIGSIZE, dpi=100 if dpi is None else dpi)
        for k in frames:
            draw(view, fig, upto_line=k, **kw)
            if not _pause(fig, 1.0 / fps):
                return None
        plt.show()
        return None
    out = Path(out)
    suffix = out.suffix.lower()
    if suffix == ".png":
        fig = draw(view, **kw)
        fig.savefig(out, dpi=150 if dpi is None else dpi)
        return out
    if suffix != ".gif":
        raise ValueError("out must end in .png or .gif")
    from matplotlib.animation import PillowWriter

    fig = Figure(figsize=FIGSIZE, dpi=100)
    dpi = 80 if dpi is None else dpi
    if PillowWriter.isAvailable():
        writer = PillowWriter(fps=fps)
        with writer.saving(fig, str(out), dpi=dpi):
            for k in frames:
                draw(view, fig, upto_line=k, **kw)
                writer.grab_frame()
            for _ in range(max(int(round(fps)), 1)):      # hold the last frame for a second
                writer.grab_frame()
        return out
    folder = out.with_name(out.stem + "_frames")
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Pillow is not installed: no GIF, writing {len(frames)} PNG frames to {folder}")
    for i, k in enumerate(frames):
        draw(view, fig, upto_line=k, **kw).savefig(folder / f"frame_{i:04d}.png", dpi=dpi)
    return folder


def follow(path, *, interval_s: float = 0.5, timeout_s: float | None = None) -> ScanView:
    """Window that follows a growing log: polls it every `interval_s` and redraws when records arrived,
    until the `end` record is there (the window then stays up until closed), the window is closed, or
    `timeout_s` has passed without a new record. The file may not exist yet. Returns the final state.
    Under a backend without windows (Agg) it runs the same loop without showing anything."""
    import matplotlib.pyplot as plt

    follower, view = LogFollower(path), ScanView()
    fig = plt.figure(figsize=FIGSIZE, dpi=100)
    draw(view, fig)
    last_news = time.monotonic()
    while True:
        records = follower.poll()
        if records:
            view.update(records)
            draw(view, fig)
            last_news = time.monotonic()
        if view.end is not None:
            break
        if timeout_s is not None and time.monotonic() - last_news > timeout_s:
            break
        if not _pause(fig, interval_s):
            return view
    if _interactive():
        plt.show()
    else:
        plt.close(fig)
    return view
