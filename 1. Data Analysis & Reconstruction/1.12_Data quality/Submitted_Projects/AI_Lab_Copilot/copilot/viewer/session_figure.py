"""The picture of a session, 1920 x 1080, as an operator sees it: the scan as recorded and with the tip removed, the live
tip with the fresh one small beside it, the story and the quality. No truth on it; `truth_frame` is a page of its own.

    pic = SessionFigure(limits=height_limits(session))
    rgba = pic.draw(session, scan=0, phase="scan")       # uint8 (1080, 1920, 4); also in pic.fig for a window

Only what moves (image rows, scan line, clock, quality curve) is redrawn per frame; everything else is kept as a
background until its content changes. `pic.texts` holds the words on screen, for tests.

What is an estimate is labelled so: "estimate" at the tip and the quality of a real tracker, "as delivered, not
measured yet" while the tracker has no confidence in its start value, "demo values, true tip known" for an oracle.
Without an estimate the panel says so; an old value is never shown.
"""
from __future__ import annotations

import base64
import math

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

from copilot.viewer.replay import _font, _levelled
from copilot.viewer.scan_view import LINE_CHECK, SECOND_TIP, second_tip_event
from copilot.viewer.session import (Session, error_budget, holds, is_simulated, quality_now, quality_value, scan_state, second_tip_words, story, suggestion,
                                    tip_radius, tip_shown, tip_width, truth_known)
from copilot.viewer.tip_body import PX_PER_NM, TipBody
from copilot.contracts import TipMap
from copilot.viewer.tip_compare import TipRemover, error_curve, estimate_at, image_error_nm

__all__ = ["SessionFigure", "height_limits", "W", "H"]

W, H = 1920, 1080                                         # px at dpi 100
_INK, _INK2, _LINE, _AXIS = "#191919", "#5a5a5a", "#e3e3e3", "#c2c2c2"
_DELIVERED_RGB = np.array([0.62, 0.64, 0.67])            # video style: the tip as delivered, an assumption, not a measurement
_BLANK = "#ececec"
_ALERT, _WARN, _GOOD, _BLUE, _GREY = "#dc3c3d", "#fbb315", "#0a8a1c", "#257de0", "#8d8d8d"
_HEIGHT = LinearSegmentedColormap.from_list("height", ["#20140b", "#55310f", "#9a5f16", "#d9982f", "#f6d27d", "#fffbe9"])
_LUT = (_HEIGHT(np.linspace(0, 1, 256)) * 255).astype(np.uint8)
_TIP_BOX = (1290, 146, 590, 300)                   # the tip, seen from the side
_SECOND = "#f08a1d"
_IMAGE = 590                                             # side of the two scan images
_RIGHT = 1290                                             # left edge of the right column: tip, quality
_PLOT = (_RIGHT + 36, 700, 310, 300)                      # quality curve
_STORY_Y, _STORY_END = 812, 1030


def _px(x, y, w, h):
    """Figure fractions of a box given in px from the top left."""
    return (x / W, 1 - (y + h) / H, w / W, h / H)


# ----------------------------------------------------------------------------------------------------------
# height image, kept line by line
# ----------------------------------------------------------------------------------------------------------
def _odd_lines(view) -> tuple[int, ...]:
    return tuple(m.line for m in view.messages if m.source == LINE_CHECK)


class _Rows:
    """Levelled height image of one scan and its colours, extended as lines arrive. Same levelling as
    `replay._levelled`: causal, so finished rows never change."""

    def __init__(self, view):
        hd = view.header
        self.z = np.full((hd.n_lines, hd.n_px), np.nan)
        self.rgba = np.empty((hd.n_lines, hd.n_px, 4), np.uint8)
        self.rgba[:] = [int(_BLANK[i:i + 2], 16) for i in (1, 3, 5)] + [255]
        self.n, self.offset, self.before, self.limits = 0, 0.0, None, None

    def update(self, view, limits) -> bool:
        first = self.n
        for k in range(self.n, view.lines_done):
            row = np.asarray(view.height_trace[k], np.float64)
            if np.isfinite(row).any():
                self.offset += float(np.nanmedian(row if self.before is None else row - self.before))
                self.z[k], self.before = row - self.offset, row
        self.n = view.lines_done
        if limits is None:
            limits = self._own_limits()
        if limits != self.limits:
            self.limits, first = limits, 0
        if first == self.n:
            return False
        lo, hi = self.limits
        z = self.z[first:self.n]
        index = np.clip(np.nan_to_num((z - lo) / (hi - lo)) * 255, 0, 255).astype(np.uint8)
        self.rgba[first:self.n] = np.where(np.isfinite(z)[..., None], _LUT[index], self.rgba[first:self.n])
        return True

    def _own_limits(self):
        """Running scan: limits from the data so far, moved only when they are off by more than 10 %."""
        z = self.z[:self.n]
        z = z[np.isfinite(z)]
        if z.size == 0:
            return self.limits or (0.0, 1.0)
        lo, hi = (float(v) for v in np.percentile(z, [0.5, 99.8]))
        hi = max(hi, lo + 1e-3)
        if self.limits is not None:
            a, b = self.limits
            if abs(lo - a) < 0.1 * (b - a) and abs(hi - b) < 0.1 * (b - a):
                return self.limits
        return lo, hi


class _Removed:
    """Colours of the scan with the tip removed (`tip_compare.TipRemover`), on the same scale as the recorded image."""

    def __init__(self, view):
        self.remover, self.seen = TipRemover(), None
        self.z = np.full(view.height_trace.shape, np.nan)
        self.rgba = _Rows(view).rgba

    def update(self, view, limits) -> None:
        now = (view.lines_done, len(view.tip_maps), len(view.events), limits)
        if now == self.seen or view.lines_done == 0:
            return
        self.seen, self.z = now, self.remover.update(view)
        lo, hi = limits
        index = np.clip(np.nan_to_num((self.z - lo) / (hi - lo)) * 255, 0, 255).astype(np.uint8)
        n = view.lines_done
        self.rgba[:n] = np.where(np.isfinite(self.z[:n])[..., None], _LUT[index[:n]], self.rgba[:n])


def height_limits(session: Session) -> tuple[float, float]:
    """One pair of colour limits (nm) for all scans of a finished session, so colours compare and hold still."""
    z = np.concatenate([_levelled(v.height_trace).ravel() for v in session.views])
    z = z[np.isfinite(z)]
    if z.size == 0:
        return 0.0, 1.0
    lo, hi = (float(v) for v in np.percentile(z, [0.5, 99.8]))
    return lo, max(hi, lo + 1e-3)


# ----------------------------------------------------------------------------------------------------------
# the figure
# ----------------------------------------------------------------------------------------------------------
class SessionFigure:
    """limits: fixed colour limits in nm, None for a running scan. words: `AgentWords` or None. fig: a pyplot
    figure for a window (its size is set by the caller), None for export. style: "full", or "video" for the scene of the video (users,
    2026-12-17): no source line and no pause note, the alarm says "the agent gets notified", the delivered tip grey, thin lines between the
    parts, line numbers beside the scan, the moment of the new quality marked green, the agent's decisions in a box marked AGENT."""

    def __init__(self, *, limits=None, words=None, fig=None, dpi: float = 100.0, style: str = "full"):
        if style not in ("full", "video"):
            raise ValueError("style must be 'full' or 'video'")
        self.limits, self.words, self.video = limits, words, style == "video"
        self.fig = Figure(figsize=(W / 100, H / 100), dpi=dpi) if fig is None else fig
        if fig is None:
            FigureCanvasAgg(self.fig)
        self._rows: dict[int, _Rows] = {}
        self._removed: dict[int, _Removed] = {}
        self._key = self._back = None
        self.body, self._t = TipBody(), None
        self._moving: list = []
        self.texts: dict[str, str] = {}
        self.redraws = 0                                  # number of full rebuilds
        self.fig.canvas.mpl_connect("resize_event", lambda event: setattr(self, "_key", None))

    # ---- public
    def draw(self, session: Session, *, scan: int | None = None, phase: str = "live", speed: float | None = None,
             note: str = "", t: float | None = None, front: float | None = None) -> np.ndarray:
        """scan: index of the scan shown (None: the newest). phase: a `Moment.phase`, or "live". speed: playback
        speed for the label. note: small text beside a paused scan. t: time in s, for the tip that moves from one estimate to the next (None: show it at rest).
        front: lines scanned including the part of the running one. Returns the frame."""
        with matplotlib.rc_context({"font.family": [_font()], "text.color": _INK, "axes.edgecolor": _AXIS,
                                    "axes.linewidth": 1.0, "text.parse_math": False}):
            self._fit()
            if not session.views:
                return self._waiting()
            i = len(session.views) - 1 if scan is None else scan
            view = session.views[i]
            if i not in self._rows or self._rows[i].z.shape != view.height_trace.shape:
                self._rows[i], self._removed[i] = _Rows(view), _Removed(view)
            rows = self._rows[i]
            rows.update(view, self.limits)
            if phase == "compare" and len(session.views) > 1:
                key = ("compare", len(session.views))
                build = self._build_compare
                move = None
            else:
                self._removed[i].update(view, rows.limits)
                tip, label = tip_shown(view)
                if self.video:
                    self.body.main = _DELIVERED_RGB if label.startswith("as delivered") else None
                self.body.aim(tip, view.header.nominal_tip, view.tip_maps[-1].valid_depth_nm if view.tip_maps else None)
                if self.body.ready:
                    self.body.advance(math.inf if t is None else t)
                self._t, self._front = t, front
                q = quality_now(view)
                told = tuple(tuple(r.items()) for r in story(session, self.words))
                key = ("scan", i, phase, scan_state(view), bool(note), told, None if tip is None else (self._size(self._steady(view, tip)), getattr(tip, "lobes", ())), label, len(view.events), len(view.commands), _odd_lines(view), rows.limits,
                       view.lines_done == 0, None if q is None else (q.alarm, q.goal, quality_value(q) is None,
                       q.parts.get("tip_state"), q.parts.get("limited_by")), tuple((error_budget(view) or {}).values()))
                build, move = self._build_scan, self._move_scan
            if key != self._key:
                self.fig.clear()
                self.fig.set_facecolor("white")
                self.texts, self._moving = {}, []
                build(session, i, phase, note)
                self.fig.canvas.draw()
                self._back = self.fig.canvas.copy_from_bbox(self.fig.bbox)
                self._key = key
                self.redraws += 1
            else:
                self.fig.canvas.restore_region(self._back)
            if move is not None:
                move(session, i, speed, note)
                renderer = self.fig.canvas.get_renderer()
                for artist in self._moving:
                    artist.set_visible(True)
                    artist.draw(renderer)
                    artist.set_visible(False)
            return np.asarray(self.fig.canvas.buffer_rgba())

    @property
    def moving(self) -> bool:
        """The tip turns and follows its estimate with the time, so the next frame differs even without news."""
        return self._t is not None and self.body.ready

    @property
    def stale(self) -> bool:
        """The picture is gone, for example after the window changed its size."""
        return self._key is None

    # ---- small helpers
    def _fit(self):
        """A window can have any size: change the dpi, not the inches, so text and boxes scale together."""
        w, h = self.fig.get_size_inches() * self.fig.dpi
        dpi = min(w / W, h / H) * 100
        if abs(dpi / self.fig.dpi - 1) > 0.002 and dpi > 10:
            self.fig.set_dpi(dpi)
            self.fig.set_size_inches(w / dpi, h / dpi, forward=False)
            self._key = None

    def _waiting(self):
        self.fig.clear()
        self._key = ("waiting",)
        self._text("waiting", W / 2, H / 2, "Waiting for the scan to start ...", 26, colour=_INK2, ha="center")
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())

    def _text(self, name, x, y, text, size, *, colour=_INK, weight="normal", ha="left", va="center", style="normal",
              moving=False):
        t = self.fig.text(x / W, 1 - y / H, text, fontsize=size, color=colour, fontweight=weight, ha=ha, va=va,
                          fontstyle=style, zorder=10)
        if name:
            t.set_gid(name)
            self.texts[name] = text
        if moving:
            t.set_visible(False)
            self._moving.append(t)
        return t

    def _width(self, text, size, weight="normal", style="normal") -> float:
        prop = FontProperties(family=[_font()], size=size, weight=weight, style=style)
        w, _, _ = self.fig.canvas.get_renderer().get_text_width_height_descent(text, prop, False)
        return w * 100.0 / self.fig.dpi

    def _wrap(self, text, size, width, lines, **font) -> list[str]:
        """Text broken at spaces to at most `lines` lines; what does not fit is cut with an ellipsis."""
        out, line = [], ""
        todo = str(text).split()
        while todo:
            longer = (line + " " + todo[0]).strip()
            if self._width(longer, size, **font) <= width or not line:
                line = longer
                todo.pop(0)
                continue
            if len(out) == lines - 1:
                while line and self._width(line + " ...", size, **font) > width:
                    line = line.rsplit(" ", 1)[0] if " " in line else ""
                return out + [line + " ..."]
            out.append(line)
            line = ""
        return out + [line] if line else out

    def _chip(self, name, right, y, text, *, fill, ink, size=14.5):
        """Rounded label whose right edge is at `right`; returns its left edge."""
        w = self._width(text, size, "semibold") + 32
        x, y0, fw, fh = _px(right - w, y - 20, w, 40)
        self.fig.add_artist(FancyBboxPatch((x, y0), fw, fh, transform=self.fig.transFigure, mutation_aspect=W / H,
                                           boxstyle=f"round,pad=0,rounding_size={8 / W}", fc=fill[0], ec=fill[1], lw=1.5))
        self._text(name, right - w / 2, y, text, size, colour=ink, weight="semibold", ha="center")
        return right - w

    def _rule(self, x0, x1, y, colour=_LINE, lw=1.2):
        self.fig.add_artist(Line2D([x0 / W, x1 / W], [1 - y / H] * 2, color=colour, lw=lw, transform=self.fig.transFigure,
                                   solid_capstyle="butt"))

    def _image_axes(self, view, x, y, w, h):
        """Axes with the scan's aspect in the box, in data coordinates of pixels; returns (axes, px box)."""
        hd = view.header
        scale = min(w / hd.n_px, h / hd.n_lines)
        box = (x, y, hd.n_px * scale, hd.n_lines * scale)
        ax = self.fig.add_axes(_px(*box))
        ax.set(xlim=(0, hd.n_px), ylim=(hd.n_lines, 0), xticks=[], yticks=[])
        ax.set_anchor("NW")                              # a window of another shape must not stretch the scan
        return ax, box

    def _show_rows(self, ax, rows):
        ny, nx = rows.z.shape
        return ax.imshow(rows.rgba, extent=(0, nx, ny, 0), aspect="equal", interpolation="auto", origin="upper", zorder=1)

    def _mark_event(self, ax, ev, n_px, *, moving):
        """Red line with a white edge over the line at which the event was reported."""
        out = [ax.plot([0, n_px], [ev.line + 0.5] * 2, color=c, lw=w, zorder=z, gid="event_marker", scalex=False,
                       scaley=False)[0] for c, w, z in (("white", 5.5, 3), (_ALERT, 2.6, 4))]
        if moving:
            for a in out:
                a.set_visible(False)
                self._moving.append(a)

    def _scale_strip(self, view, limits, x, y, px_per_pixel):
        """Length bar and height colours below an image. The heights shown have their line offsets removed."""
        nm = view.header.pixel_size_nm
        want = 160 / px_per_pixel * nm
        mag = 10.0 ** math.floor(math.log10(want))
        length = next(m * mag for m in (5.0, 2.0, 1.0) if m * mag <= want * 1.001)
        wide = length / nm * px_per_pixel
        self._rule(x, x + wide, y, colour=_INK, lw=4)
        self._text("", x + wide + 14, y, f"{length:g} nm", 14.5)
        x1 = x + 400
        lo, hi = limits
        self._text("", x1, y, "Height, levelled", 14.5, ha="right", colour=_INK2)
        self._text("", x1 + 60, y, f"{lo:.0f}" if round(lo) else "0", 14.5, ha="right")
        ax = self.fig.add_axes(_px(x1 + 70, y - 9, 220, 18))
        ax.imshow(_LUT[None, :, :], aspect="auto")
        ax.set(xticks=[], yticks=[])
        self._text("", x1 + 300, y, f"{hi:.0f} nm", 14.5)

    # ---- header shared by both layouts
    def _header(self, session, title, sub, state):
        view = session.views[-1]
        if self.video:                                    # users, 2026-12-17: no scan title; what the picture is, in the middle
            self._chip("challenge", 40 + self._width("CHALLENGE 3.10", 14.5, "semibold") + 32, 50, "CHALLENGE 3.10", fill=("white", _INK), ink=_INK)
            self._text("title", 968, 50, "Application on a digital-twin scan", 22, weight="semibold", ha="center")
        else:
            self._text("title", 40, 50, title, 29, weight="bold")
            self._text("subtitle", 40 + self._width(title, 29, "bold") + 22, 54, sub, 18, colour=_INK2)
        x = W - 40
        if is_simulated(view):
            x = self._chip("simulated", x, 50, "SIMULATED SCAN", fill=("white", _INK), ink=_INK) - 14
        if truth_known(view):
            x = self._chip("truth", x, 50, "DEMO VALUES, TRUE TIP KNOWN", fill=("white", _ALERT), ink=_INK) - 14
        label, fill, ink = {"paused": ("PAUSED", _WARN, _INK), "finished": ("FINISHED", _INK, "white"),
                            "scanning": ("SCANNING", _BLUE, "white"),
                            "compare": ("COMPARISON", _INK, "white")}[state]
        self._chip("state", x, 50, label, fill=(fill, fill), ink=ink)
        self._rule(40, W - 40, 92)

    def _sources(self, view, x, y, width):
        """What is simulated, estimated or read from the truth."""
        meta = view.header.meta
        if truth_known(view):
            names = [f"{what}: {meta[k]}" for what, k in (("Tip", "estimator"), ("Quality", "quality")) if meta.get(k)]
            text = "Demo values, true tip known. " + "; ".join(names or ["Tip and quality read the simulated truth"])
        else:
            text = ("Scan simulated. " if is_simulated(view) else "") + "Tip and quality are estimates from the recorded lines"
            if meta.get("tip_picture"):
                text += "; two tips: read from the doubled objects" if second_tip_event(view) is not None else "; tip shape: from the objects since the change" if (
                    view.tip_maps and view.tip_maps[-1].source == "blind reconstruction") else f"; tip picture: {meta['tip_picture']}"
            text += "; the true tip is not used." if meta.get("truth_access") is False else "."
        lines = self._wrap(text, 13.5, width, 2)
        for k, line in enumerate(lines):
            self._text("", x, y + 24 * (k - (len(lines) - 1) / 2), line, 13.5, colour=_INK2)
        self.texts["sources"] = text

    # ---- layout 1: one scan
    def _build_scan(self, session, i, phase, note):
        view, rows = session.views[i], self._rows[i]
        hd, state = view.header, "paused" if phase == "decided" else scan_state(view)
        sub = "first tip" if i == 0 else "same area, fresh tip"
        self._header(session, f"Scan {i + 1}", sub, state)
        self._note = None
        self._clock = (self._text("clock", 40, 1060, "", 14.5, colour=_INK2, moving=True) if self.video else
                       self._text("clock", 968, 50, "", 18, ha="center", colour=_INK2, moving=True))

        top = 148
        self._text("recorded_title", 40, 120, "As recorded", 17, weight="semibold")
        self._text("removed_title", 64 + _IMAGE, 120, "Tip removed", 17, weight="semibold")
        self._text("removed_tag", 64 + _IMAGE + self._width("Tip removed", 17, "semibold") + 12, 121,
                   "with the estimated tip" if tip_shown(view)[0] is not None else "no tip estimate yet", 14.5, colour=_INK2)
        ax2, _ = self._image_axes(view, 64 + _IMAGE, top, _IMAGE, _IMAGE)
        self._im2 = self._show_rows(ax2, self._removed[i])
        ax, box = self._image_axes(view, 40, top, _IMAGE, _IMAGE)
        self._im = self._show_rows(ax, rows)
        for im in (self._im2, self._im):
            im.set_visible(False)
            self._moving.append(im)
        for ev in view.events:
            self._mark_event(ax, ev, hd.n_px, moving=True)
        for ev in view.events:                            # label beside the line, on the side with more room; the newest on the right
            newest, second = ev is view.events[-1], ev.source == SECOND_TIP
            below = second and ev.line < 0.9 * hd.n_lines or ev.line < 0.15 * hd.n_lines      # fixed places, so that no label jumps when the next one comes
            would = {"exchange_tip": "the agent would exchange the tip here", "continue": "the agent would not exchange it yet",
                     "stop": "the agent would stop here"}.get(suggestion(view, ev))
            if self.video and ev.source != SECOND_TIP:
                would = "the agent gets notified"
            right = second
            t = ax.text((0.985 if right else 0.015) * hd.n_px, ev.line + 0.5, ("Second tip found" if ev.source == SECOND_TIP else "Tip change detected") + f", line {ev.line}" + (f":\n{would}" if would else ""), fontsize=14.5,
                        ha="right" if right else "left",
                        va="top" if below else "bottom", fontweight="semibold", zorder=6, gid="event_label",
                        bbox={"boxstyle": "square,pad=0.3", "fc": "white", "ec": _ALERT, "lw": 1.6})
            t.set_transform(ax.transData + matplotlib.transforms.ScaledTranslation(0, (-0.12 if below else 0.12),
                                                                                  self.fig.dpi_scale_trans))
            t.set_visible(False)
            self._moving.append(t)
            self.texts["event_label" if newest else f"event_label_{view.events.index(ev)}"] = t.get_text()
        odd = _odd_lines(view)                            # single lines that do not fit: a mark at both edges, the line stays visible
        for k in odd:
            for a, b in ((0.0, 0.03), (0.97, 1.0)):
                mark, = ax.plot([a * hd.n_px, b * hd.n_px], [k + 0.5] * 2, color=_WARN, lw=4, zorder=4, gid="odd_line", scalex=False, scaley=False)
                mark.set_visible(False)
                self._moving.append(mark)
        if odd:
            self._text("odd_lines", 64 + 2 * _IMAGE, top + _IMAGE + 28, (f"Line {odd[0]} does not fit its neighbours" if len(odd) == 1 else
                       f"{len(odd)} lines do not fit their neighbours"), 14.5, ha="right")
            self._rule(64 + 2 * _IMAGE - self._width(self.texts["odd_lines"], 14.5) - 40, 64 + 2 * _IMAGE - self._width(self.texts["odd_lines"], 14.5) - 14,
                       top + _IMAGE + 28, colour=_WARN, lw=4)
        self._tipline, = ax.plot([0, hd.n_px], [0, 0], color=_BLUE, lw=3, zorder=5, scalex=False, scaley=False)
        self._tipline.set_visible(False)
        self._moving.append(self._tipline)

        left = hd.n_lines - view.lines_done               # unscanned part of the image: room for words
        if state == "paused" and left * box[3] / hd.n_lines > 185:
            y = box[1] + box[3] * (view.lines_done / hd.n_lines + 1) / 2 + 20
            decision = holds(view)[-1]["decision"]
            told = {t["row"]: t for t in story(session)}["decision"]
            big, small = (("Ready to scan", "The settings are chosen first") if decision is None and not view.lines_done else
                          ("Scan paused", "Waiting for a decision") if decision is None else
                          (told["main"], f"Decision by: {told['detail']}"))
            self._text("banner", box[0] + box[2] / 2, y - 22, big, 25, weight="bold", ha="center", moving=True)
            self._text("banner_detail", box[0] + box[2] / 2, y + 24, small, 17, ha="center", moving=True)
            if note and not self.video:
                self._note = self._text("note", box[0] + box[2] / 2, y + 64, note, 13.5, ha="center", colour=_INK2, moving=True)
            self._again(view, rows, 64 + _IMAGE, top + _IMAGE * view.lines_done / hd.n_lines, top + _IMAGE)
        self._scale_strip(view, rows.limits, box[0], top + _IMAGE + 28, box[2] / hd.n_px)

        self._still = state == "paused"
        self._story(session)
        self._tips(view, 120)
        self._quality(session, i)
        if self.video:
            self._video_marks(view, ax, box)
        else:
            self._sources(view, 40, 1052, _RIGHT - 80)

    def _new_quality_line(self, view) -> int | None:
        """Line at which the scan held for the decision about the tip: the new quality is known there."""
        held = [h["hold"] for h in holds(view) if h["hold"] is not None and h["hold"].args.get("reasons") != ["start"]]
        return held[0].line if held else None

    def _video_marks(self, view, ax, box):
        """Video style: line numbers beside the scan, thin lines between the parts, the moment of the new quality."""
        hd = view.header
        for k in range(0, hd.n_lines + 1, 128):
            self._text(f"line_{k}", box[0] - 6, box[1] + box[3] * k / hd.n_lines, str(k), 11.5, ha="right", colour=_AXIS)
        x_mid, x_right = 40 + _IMAGE + 12, _RIGHT - 23
        for x0, y0, x1, y1 in ((x_mid, 104, x_mid, box[1] + box[3] + 8), (x_right, 104, x_right, _STORY_END + 30)):
            self.fig.add_artist(Line2D([x0 / W, x1 / W], [1 - y0 / H, 1 - y1 / H], color=_LINE, lw=1.2, transform=self.fig.transFigure))
        line = self._new_quality_line(view)
        if line is None or view.lines_done < line:
            return
        out = [ax.plot([0, hd.n_px], [line + 0.5] * 2, color=c, lw=w, zorder=z, gid="quality_marker", scalex=False, scaley=False)[0]
               for c, w, z in (("white", 5.5, 3), (_GOOD, 2.6, 4))]
        t = ax.text(0.985 * hd.n_px, line + 0.5, f"New quality determined, line {line}", fontsize=14.5, ha="right", va="bottom", fontweight="semibold",
                    zorder=6, gid="quality_label", bbox={"boxstyle": "square,pad=0.3", "fc": "white", "ec": _GOOD, "lw": 1.6})
        t.set_transform(ax.transData + matplotlib.transforms.ScaledTranslation(0, 0.12, self.fig.dpi_scale_trans))
        for a in (*out, t):
            a.set_visible(False)
            self._moving.append(a)
        self.texts["quality_label"] = t.get_text()
        self._quality_ax.axvline(line, color=_GOOD, lw=2.2, zorder=3, gid="quality_marker")

    def _again(self, view, rows, x, y0, y1):
        """The early lines that were scanned again with the tip of now, below their first scan, as many as fit in the free part of the right image."""
        got = next((r.args for r in reversed(view.commands) if r.kind == "rescan_result" and "heights" in r.args), None)
        if got is None:
            return
        (first, last), h = got["lines"], got["heights"]
        z = np.frombuffer(base64.b64decode(h["data"]), "<i2").reshape(h["shape"]) * h["step_nm"]
        lo, hi = rows.limits
        z = z + np.median(rows.z[first:last + 1])         # the same level as the image above
        fit = int((y1 - y0 - 2 * 28 - 12) * view.header.n_px / (2 * _IMAGE))      # late in the scan not all of them fit: the first ones
        if fit < min(len(z), 24):
            return
        z, last = z[:fit], min(last, first + fit - 1)
        again = _LUT[np.clip((z - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)]
        tall = _IMAGE * len(z) / view.header.n_px
        room = y1 - y0 - 2 * tall - 2 * 28
        y = y0 + min(room / 2, 24)
        for name, text, image in (("first", f"Lines {first} to {last}, first scan", rows.rgba[first:last + 1]), ("again", "The same lines again, with the tip of now", again)):
            self._text(f"rescan_{name}", x + 8, y + 12, text, 14.5, weight="semibold", moving=True)
            ax = self.fig.add_axes(_px(x, y + 28, _IMAGE, tall), label=f"rescan_{name}", zorder=8)
            ax.imshow(image, aspect="auto", interpolation="auto")
            ax.set(xticks=[], yticks=[])
            ax.set_visible(False)
            self._moving.append(ax)
            y += tall + 28 + min(room / 3, 10)

    def _story(self, session):
        """Goal and what was noticed on the left; decision with the agent's words, at the end also the result, on the right."""
        names = {"goal": "Goal", "noticed": "Noticed", "decision": "Decision", "result": "Result"}
        empty = {"goal": "None yet", "noticed": "Nothing so far", "decision": "None needed so far", "result": ""}
        rows = {r["row"]: r for r in story(session, self.words)}
        many = len(session.views) > 1
        ended = bool(rows["result"]["main"])
        self._rule(40, _RIGHT - 46, _STORY_Y - 14)
        for x, width, column in ((40, 560, ("goal", "noticed")), (64 + _IMAGE, _IMAGE, ("decision", "result"))):
            y = _STORY_Y
            for name in column:
                r = rows[name]
                if name == "result" and not ended:
                    continue
                main, open_row = r["main"], not r["main"]
                waiting = name == "decision" and open_row and bool(r["detail"])
                if open_row:
                    main = r["detail"] or empty[name]
                self._text(f"{name}_name", x, y + 12, names[name], 15, weight="semibold", colour=_ALERT if r["alert"] else _INK2)
                if r["line"] is not None and name in ("noticed", "decision"):
                    where = (f"scan {r['scan'] + 1}, " if many else "") + f"line {r['line']}"
                    self._text(f"{name}_where", x + self._width(names[name], 15, "semibold") + 14, y + 13, where, 13.5, colour=_INK2)
                y += 28
                strong = not open_row or waiting
                size, weight = (18, "semibold") if strong else (16, "normal")
                for line in self._wrap(main, size, width, 2 if name == "goal" else 1, weight=weight):
                    self._text("", x, y + 12, line, size, weight=weight, colour=_INK if strong else _INK2)
                    y += 29
                self.texts[f"{name}_main"] = main
                if r["detail"] and not open_row:
                    for line in self._wrap(r["detail"], 14.5, width, 1 if name in ("decision", "result") else max(1, min(2, int((_STORY_END - 4 - y) // 25)))):
                        self._text("", x, y + 12, line, 14.5, colour=_INK2)
                        y += 25
                    self.texts[f"{name}_detail"] = r["detail"]
                room = int((_STORY_END - y - 26) // 24)
                if r["quote"] and room > 0 and not (ended and name == "decision"):
                    lines = self._wrap(r["quote"], 14, width - 18, min(room, 5))
                    y += 4
                    top = y
                    self._text("", x + 18, y + 11, "The agent's words:", 13.5, colour=_INK2)
                    y += 24
                    for line in lines:
                        self._text("", x + 18, y + 11, line, 14)
                        y += 24
                    self.fig.add_artist(Rectangle(_px(x, top, 4, y - top)[:2], 4 / W, (y - top) / H, fc=_BLUE, ec="none",
                                                  transform=self.fig.transFigure))
                    self.texts[f"{name}_quote"] = " ".join(lines)
                y += 14
        if self.video:                                    # goal, what was noticed and the decision: what goes into and out of the agent
            top, bottom = _STORY_Y - 8, _STORY_END + 12
            self.fig.add_artist(FancyBboxPatch((30 / W, 1 - bottom / H), (64 + 2 * _IMAGE - 18) / W, (bottom - top) / H,
                                               boxstyle=f"round,pad=0,rounding_size={8 / W}", fc="none", ec=_BLUE, lw=1.6, transform=self.fig.transFigure))
            self.fig.add_artist(FancyBboxPatch((6 / W, 1 - bottom / H), 22 / W, (bottom - top) / H, boxstyle=f"round,pad=0,rounding_size={6 / W}",
                                               fc=_BLUE, ec=_BLUE, lw=1.0, transform=self.fig.transFigure))
            self.fig.text(17 / W, 1 - (top + bottom) / 2 / H, "AGENT", rotation=90, ha="center", va="center", color="white", fontsize=13,
                          fontweight="semibold")

    def _tips(self, view, y):
        """The tip as one body, seen from the side, over the outline of the tip as delivered."""
        x, y0, w, h = _TIP_BOX
        tip, tag = tip_shown(view)
        self._text("tip_now_title", x, y, "Tip now", 17, weight="semibold")
        self._text("tip_now_tag", x + self._width("Tip now", 17, "semibold") + 12, y + 1, tag, 14.5, colour=_INK2)
        self._tip_axes = None
        if tip is None:
            since = f" since line {view.events[-1].line}" if view.events else " yet"
            self._text("tip_now_none", x + w / 2, y0 + 150, "No estimate" + since, 18, colour=_INK2, ha="center")
            if view.events:
                self._text("", x + w / 2, y0 + 182, "The old tip shape no longer holds", 14.5, colour=_INK2, ha="center")
            return
        ax = self._tip_axes = self.fig.add_axes(_px(x, y0, w, h), label="tip_now")
        ax.set(xlim=(0, w), ylim=(0, h))
        ax.set_axis_off()
        self._tip_image = ax.imshow(np.zeros((h, w, 4), np.uint8), extent=(0, w, 0, h), aspect="auto", interpolation="nearest", zorder=2)
        bar = 10 * PX_PER_NM
        ax.plot([w - bar, w], [8, 8], color=_INK, lw=4, solid_capstyle="butt")
        ax.text(w - bar / 2, 16, "10 nm", fontsize=14.5, ha="center", va="bottom")
        self._tip_image.set_visible(False)
        self._moving.append(self._tip_image)
        number, unit = self._size(self._steady(view, tip))
        low = y0 + h + 34
        self._text("tip_now_radius", x, low, number, 30, weight="semibold")
        beside = x + self._width(number, 30, "semibold") + 14
        self._text("tip_now_unit", beside, low + 5, unit, 15, colour=_INK2)
        fresh = f"as delivered, {view.header.nominal_tip.effective_radius_nm:.0f} nm"
        left = W - 40 - self._width(fresh, 14.5)
        self._text("tip_fresh", left, low - 8, fresh, 14.5)
        self.fig.add_artist(Line2D([(left - 46) / W, (left - 10) / W], [1 - (low - 8) / H] * 2, color=_INK2, lw=2, alpha=0.6, transform=self.fig.transFigure))
        if view.tip_maps:
            self._text("tip_pale", W - 40, low + 17, "pale: not measured", 13.5, ha="right", colour=_INK2)
        lobes = len(getattr(tip, "lobes", ()))
        if lobes and tip.lobes[0].kind == "apex":
            self._rule(x, x + 22, y + 440, colour=_SECOND, lw=8)
            self._text("tip_second", x + 32, y + 440, "second tip: " + second_tip_words(tip), 14.5)
            self._text("tip_second_note", x + 32, y + 464, "place and height measured, its shape is not", 13.5, colour=_INK2)
        elif lobes:
            self._text("tip_now_lobes", beside + 70, low + 5, f"+ {lobes} extra contact" + ("s" if lobes > 1 else ""), 15, colour=_INK2)

    def _move_tip(self, view):
        if self._tip_axes is None:
            return
        _, _, w, h = _TIP_BOX
        self._tip_image.set_data(self.body.picture(w, h))

    @staticmethod
    def _steady(view, tip):
        """The estimate whose number is shown: renewed every 16 lines, so that it can be read when the shape is renewed every line."""
        if not view.tip_maps or tip is not view.tip_maps[-1] or tip.source == "blind reconstruction":
            return tip
        return next((m for m in reversed(view.tip_maps) if m.line <= view.lines_done - view.lines_done % 16), tip)

    @staticmethod
    def _size(tip) -> tuple[str, str]:
        """The number below the tip: its radius, or for a reconstructed shape how wide it is."""
        radius = tip_radius(tip)
        if radius is not None:
            return f"{radius:.0f} nm", "radius"
        a, b = tip_width(tip)
        return f"{a:.0f} x {b:.0f} nm", "at 5 nm height"

    def _quality(self, session, i):
        view = session.views[i]
        n = view.header.n_lines
        x, y, w, h = _PLOT
        self._rule(_RIGHT, W - 40, y - 62)
        q = quality_now(view)
        value = None if q is None else quality_value(q)
        self._text("quality_title", _RIGHT, y - 34, "Quality", 17, weight="semibold")
        tag = "demo value" if truth_known(view) else "estimate"
        self._text("quality_tag", _RIGHT + self._width("Quality", 17, "semibold") + 12, y - 33,
                   f"{tag}, 1 is perfect", 14.5, colour=_INK2)
        ax = self._quality_ax = self.fig.add_axes(_px(x, y, w, h), label="quality")
        ax.set(xlim=(0, n), ylim=(0, 1.04), yticks=[0, 0.5, 1])
        ax.tick_params(labelsize=13.5, colors=_INK2, length=0)
        ax.grid(True, axis="y", color=_LINE, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([0, n // 2, n], ["0", str(n // 2), f"line {n}"])
        ax.get_xticklabels()[-1].set_ha("right")
        if i:                                             # the first scan stays visible behind the new one
            old = np.array([self._value_at(session.views[0], k) for k in range(session.views[0].header.n_lines)])
            ax.plot(np.arange(old.size), old, color=_AXIS, lw=2.5, zorder=2)
            end = session.views[0].lines_done
            ax.axvline(end, color=_AXIS, lw=1.5, ls=(0, (3, 3)), ymax=0.9)
            ax.text(end + n * 0.012, 0.12, "scan 1 ended", fontsize=13.5, color=_INK2)
        for ev in view.events:
            ax.axvline(ev.line, color=_ALERT, lw=2.2, zorder=3, gid="event_marker")
        self._goal_line, = ax.plot([], [], color=_INK, lw=1.6, ls=(0, (4, 3)), zorder=4)
        self._curve, = ax.plot([], [], color=_BLUE, lw=3.2, zorder=5, solid_capstyle="round", gid="quality_curve")
        for a in (self._goal_line, self._curve):
            a.set_visible(False)
            self._moving.append(a)
        x1 = x + w + 28
        if value is None:
            self._number = None
            self._text("quality_none", x1, y + 22, "No number", 18, colour=_INK2)
            since = "the tip change" if view.events else "the start"
            state = q.parts.get("state", "") if q is not None else ""
            if "64 valid lines" in state:
                self._text("", x1, y + 52, "64 lines needed", 14.5, colour=_INK2)
                self._text("", x1, y + 76, f"since {since}", 14.5, colour=_INK2)
            elif q is not None and str(q.parts.get("tip_state", "")).startswith("withheld"):
                for k, line in enumerate(("tip changed, its", "damage is not yet", "measured")):
                    self._text("", x1, y + 48 + 22 * k, line, 14.5, colour=_INK2)
        else:
            bad = q.goal is not None and value < q.goal
            self._number = self._text("quality_value", x1, y + 18, "", 34, weight="semibold", moving=True)
            if q.goal is not None:
                self._text("quality_goal", x1, y + 64, "below goal" if bad else "goal met", 17, weight="semibold",
                           colour=_ALERT if bad else _GOOD)
            withheld = str(q.parts.get("tip_state", "")).startswith("withheld")
            why = ("tip not graded" if withheld else {"tip": "limited by the tip", "within": "limited by noise"}
                   .get(q.parts.get("limited_by"), ""))
            self._text("quality_why", x1, y + 92, why, 14.5, colour=_INK2)
        if q is not None and q.goal is not None:
            self._text("quality_minimum", x1, y + 120, f"- -  minimum {q.goal:.2f}", 14.5)
        self._budget(view, x1, y + 162)

    def _budget(self, view, x, y):
        """How large each error is, in nm. Bars on one fixed scale, so they compare and hold still."""
        sizes = error_budget(view)
        if sizes is None:
            return
        wide, full = W - 40 - x, 3.0
        self._text("budget_title", x, y, "Error budget", 15, weight="semibold")
        self._text("", x, y + 23, "nm rms, estimates", 13.5, colour=_INK2)
        for k, (name, label, colour) in enumerate((("tip", "Tip *", _BLUE), ("lag", "Feedback lag", _SECOND), ("noise", "Noise", _GREY))):
            row, value = y + 52 + 34 * k, sizes[name]
            self._text("", x, row, label, 14.5)
            self._text(f"budget_{name}", x + wide, row, "not known" if value is None else value if isinstance(value, str) else f"{value:.2f}", 14.5, weight="semibold", ha="right")
            self.fig.add_artist(Rectangle(_px(x, row + 13, wide, 5)[:2], wide / W, 5 / H, fc=_LINE, ec="none", transform=self.fig.transFigure))
            if value and not isinstance(value, str):
                bar = max(wide * min(value / full, 1.0), 2.0)
                self.fig.add_artist(Rectangle(_px(x, row + 13, bar, 5)[:2], bar / W, 5 / H, fc=colour, ec="none", transform=self.fig.transFigure))
        self._text("", x, y + 160, "* on similar surfaces", 13.5, colour=_INK2)

    @staticmethod
    def _value_at(view, k) -> float:
        q = view.quality[k] if k < len(view.quality) and view.quality[k].line == k else None
        value = None if q is None else quality_value(q)
        return math.nan if value is None else value

    def _move_scan(self, session, i, speed, note):
        view, rows = session.views[i], self._rows[i]
        hd, n = view.header, view.lines_done
        self._move_tip(view)
        self._im.set_data(rows.rgba)
        self._im2.set_data(self._removed[i].rgba)
        if self._note is not None:
            self._note.set_text(note)
            self.texts["note"] = note
        self._tipline.set_ydata([n if self._front is None else self._front] * 2)
        self._tipline.set_alpha(1.0 if view.end is None and 0 < n < hd.n_lines and not self._still else 0.0)
        if n:
            t = view.t_start_s[n - 1] + np.nan_to_num(view.line_duration_s[n - 1])
            clock = f"{int(t // 60)}:{int(t % 60):02d} min" if math.isfinite(t) else "no clock"
        else:
            clock = "0:00 min"
        text = f"Line {n} of {hd.n_lines}    Scan time {clock}"
        if speed is not None:
            text += f"    Playback {speed:.3g}x"
        self._clock.set_text(text)
        self.texts["clock"] = text
        if view.quality:
            at = np.full(hd.n_lines, math.nan)
            goal = np.full(hd.n_lines, math.nan)
            for q in view.quality:
                value = quality_value(q)
                at[q.line] = math.nan if value is None else value
                goal[q.line] = math.nan if q.goal is None else q.goal
            self._curve.set_data(np.arange(hd.n_lines), at)
            self._goal_line.set_data(np.arange(hd.n_lines), goal)
        q = quality_now(view)
        if self._number is not None and q is not None:
            self.texts["quality_value"] = f"{quality_value(q):.2f}"
            self._number.set_text(self.texts["quality_value"])

    # ---- layout 2: first and last scan side by side
    def _build_compare(self, session, i, phase, note):
        last = len(session.views) - 1
        pair = (0, last)
        for k in pair:
            if k not in self._rows:
                self._rows[k] = _Rows(session.views[k])
            self._rows[k].update(session.views[k], self.limits)
        a, b = (session.views[k] for k in pair)
        self._header(session, "Before and after", "the same area, scanned twice", "compare")
        rows_told = {r["row"]: r for r in story(session, self.words)}
        goal = rows_told["goal"]["main"]
        if goal:
            self._text("goal_main", 40, 122, "Goal: " + " ".join(self._wrap(goal, 18, W - 160, 1)), 18)
        zoom = self._zoom_box(a, b, self._rows[0].z, self._rows[last].z)
        for view, k, x in ((a, 0, 40), (b, last, 980)):
            changed = bool(view.events)
            title = f"Scan {k + 1}: " + (("second tip found" if view.events[-1].source == SECOND_TIP else "tip change detected")
                                          + f" at line {view.events[-1].line}" if changed else
                                         "fresh tip, no tip change detected" if k else "first tip")
            self._text(f"compare_title_{k}", x, 166, title, 20, weight="semibold")
            ax, box = self._image_axes(view, x, 194, 590, 590)
            self._show_rows(ax, self._rows[k])
            for ev in view.events:
                self._mark_event(ax, ev, view.header.n_px, moving=False)
            if view.lines_done < 0.7 * view.header.n_lines:
                mid = (view.lines_done + view.header.n_lines) / 2
                ax.text(view.header.n_px / 2, mid, {"tip_exchange": "Stopped here for the tip exchange"}.get(
                    view.end.reason if view.end else "", "Not scanned"), fontsize=17, ha="center", va="center", color=_INK2)
            xn = x + box[2] + 26
            tip, tip_tag = tip_shown(view)
            radius = None if tip is None else tip_radius(tip)
            q = quality_now(view)
            value = None if q is None else quality_value(q)
            tag = "demo value" if truth_known(view) else "estimate"
            shown = (("Quality", "none" if value is None else f"{value:.2f}",
                      "no number after the" if value is None and changed else tag,
                      "tip change" if value is None and changed else ""),
                     ("Tip radius", "unknown" if radius is None else f"{radius:.0f} nm",
                      "no estimate after the" if tip is None and changed else "true, demo value" if truth_known(view) else
                      "as delivered" if tip_tag.startswith("as delivered") else "estimate", "tip change" if tip is None and changed else ""),
                     ("Lines", f"{view.lines_done}", f"of {view.header.n_lines}", ""))
            for j, (name, number, line1, line2) in enumerate(shown):
                y = 212 + 168 * j
                self._text("", xn, y, name, 16, colour=_INK2)
                self._text(f"compare_{name.split()[0].lower()}_{k}", xn, y + 42, number, 28, weight="semibold")
                self._text("", xn, y + 80, line1, 14.5, colour=_INK2)
                self._text("", xn, y + 103, line2, 14.5, colour=_INK2)
            if zoom is not None:
                x0, y0, nx, ny = zoom
                for c, lw in (("white", 5), (_BLUE, 2.4)):
                    ax.add_patch(Rectangle((x0, y0), nx, ny, fill=False, ec=c, lw=lw, zorder=6))
                self._text("", x, 808, f"Enlarged: lines {y0} to {y0 + ny - 1}, the same spot in both scans", 15, colour=_INK2)
                big = self.fig.add_axes(_px(x, 826, 900, 900 * ny / nx), label=f"zoom_{k}")
                z = self._rows[k].rgba[y0:y0 + ny, x0:x0 + nx]
                big.imshow(z, extent=(x0, x0 + nx, y0 + ny, y0), aspect="auto", interpolation="nearest")
                big.set(xticks=[], yticks=[])
                for s in big.spines.values():
                    s.set(edgecolor=_BLUE, linewidth=2.4)
        self._sources(b, 40, 1048, 900)
        quote = rows_told["result"]["quote"]
        if quote:
            for k, line in enumerate(self._wrap("The agent's words: " + quote, 14, 900, 2)):
                self._text("", 980, 1036 + 25 * k, line, 14)
            self.texts["result_quote"] = quote

    @staticmethod
    def _zoom_box(a, b, za, zb):
        """(x0, y0, nx, ny): the last lines (up to 44) of the first scan, at the columns where the two scans differ most.
        None if they cannot be compared line by line."""
        if za.shape != zb.shape or a.header.pixel_size_nm != b.header.pixel_size_nm:
            return None
        ny = min(44, a.lines_done, b.lines_done, za.shape[1] * 185 // 900)
        nx = min(int(round(ny * 900 / 185)), za.shape[1])
        if ny < 8 or 900 * ny / nx > 190:
            return None
        y0 = min(a.lines_done, b.lines_done) - ny
        diff = np.nan_to_num(np.abs(za[y0:y0 + ny] - zb[y0:y0 + ny])).sum(axis=0)
        total = np.concatenate([[0.0], np.cumsum(diff)])
        return int(np.argmax(total[nx:] - total[:-nx])), y0, nx, ny


def _tips_at_end(pic, view, truth, n) -> None:
    """The estimated tip of the last line beside the true tip, the same 3D view, on the right of the truth page (users, 2026-12-17)."""
    est, true = estimate_at(view, n - 1), truth.tip(n - 1)
    x0, y0, w, h = 1190, 836, 330, 168                     # drawn as in the tip panel (590 x 300 px), shown smaller
    big = (590, 300)
    pic._text("tips_title", x0, 800, "Tip at the end", 18, weight="semibold")
    for k, (tip, colour, label) in enumerate(((est, None, "estimated"), (true, _DELIVERED_RGB, "true (simulation only)"))):
        if tip is None:
            continue
        body = TipBody()
        body.main = colour
        body.aim(tip, view.header.nominal_tip, est.valid_depth_nm if isinstance(est, TipMap) else None)
        body.advance(math.inf)
        ax = pic.fig.add_axes(_px(x0 + k * (w + 20), y0, w, h), label=f"tip_end_{k}")
        ax.set(xlim=(0, w), ylim=(0, h))
        ax.set_axis_off()
        ax.imshow(body.picture(*big), extent=(0, w, 0, h), aspect="auto", interpolation="antialiased")
        pic._text(f"tip_end_{label.split()[0]}", x0 + k * (w + 20) + w / 2, y0 + h + 16, label, 14.5, ha="center", colour=_BLUE if k == 0 else _INK2)
    bar = 10 * PX_PER_NM * w / big[0]
    pic._rule(x0 + 2 * w + 20 - bar, x0 + 2 * w + 20, y0 - 10, colour=_INK, lw=3)
    pic._text("", x0 + 2 * w + 20 - bar - 10, y0 - 10, "10 nm", 13.5, ha="right")


# ----------------------------------------------------------------------------------------------------------
# check against the truth: a page of its own, never part of the live picture
# ----------------------------------------------------------------------------------------------------------
def truth_frame(session: Session, truth, *, scan: int = 0, limits=None) -> SessionFigure:
    """The page as `.fig`, its numbers as `.numbers`: scan as recorded, with the estimated tip removed, the true surface, and the tip error over the
    scan with "still the fresh tip" as reference. truth: `tip_compare.read_truth`."""
    view = session.views[scan]
    pic = SessionFigure(limits=limits)
    n = view.lines_done
    first = truth.tips[1][0] if len(truth.tips) > 1 else 0
    with matplotlib.rc_context({"font.family": [_font()], "text.color": _INK, "axes.edgecolor": _AXIS, "axes.linewidth": 1.0,
                                "text.parse_math": False}):
        pic.fig.set_facecolor("white")
        rows, removed, true = _Rows(view), _Removed(view), _Removed(view)
        rows.update(view, limits)
        removed.update(view, rows.limits)
        lo, hi = rows.limits
        z = truth.surface[:n] - np.median(truth.surface[:n]) + np.nanmedian(removed.z[:n])
        true.rgba[:n] = _LUT[np.clip((z - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)]
        numbers = {"first": first, "last": n, "recorded_nm": image_error_nm(rows.z, truth.surface, first, n),
                   "removed_nm": image_error_nm(removed.z, truth.surface, first, n)}
        curve = error_curve(view, truth)
        est, nominal = curve["estimate"][first:n], curve["nominal"][first:n]
        second = second_tip_event(view)                   # before it nothing is claimed: count the estimate from there on
        if second is not None:
            est = curve["estimate"][second.line:n]
        numbers |= {"tip_nm": float(np.nanmedian(est)) if np.isfinite(est).any() else math.nan, "tip_nominal_nm": float(np.nanmedian(nominal))}
        pic._text("title", 40, 50, "Check against the truth", 29, weight="bold")
        x = pic._chip("truth", W - 40, 50, "TRUE TIP KNOWN IN SIMULATION ONLY", fill=("white", _ALERT), ink=_INK) - 14
        pic._chip("simulated", x, 50, "SIMULATED SCAN", fill=("white", _INK), ink=_INK)
        pic._rule(40, W - 40, 92)
        side, span = 580, f"lines {first} to {n - 1}"
        for k, (name, title, r, value) in enumerate((("recorded", "As recorded", rows, numbers["recorded_nm"]),
                                                     ("removed", "Estimated tip removed", removed, numbers["removed_nm"]),
                                                     ("true", "True surface", true, None))):
            x = 40 + k * (side + 50)
            pic._text(f"{name}_title", x, 122, title, 18, weight="semibold")
            if value is not None:
                pic._text(f"{name}_error", x + side, 122, f"error {value:.2f} nm rms", 18, weight="semibold", ha="right", colour=_BLUE)
            ax, _ = pic._image_axes(view, x, 148, side, side)
            pic._show_rows(ax, r)
            if len(truth.tips) > 1 and value is not None:
                ax.plot([0, view.header.n_px], [first] * 2, color="white", lw=1.6, ls=(0, (5, 4)), zorder=5, scalex=False, scaley=False)
        pic._scale_strip(view, rows.limits, 40, 756, side / view.header.n_px)
        pic._text("image_note", W - 40, 756, f"Image error: {span}, after the tip change (dashed line)", 14.5, ha="right", colour=_INK2)
        pic._text("curve_title", 40, 800, "Tip estimation accuracy", 18, weight="semibold")
        pic._text("curve_note", 40 + pic._width("Tip estimation accuracy", 18, "semibold") + 16, 801,
                  f"rms height difference to the true tip, apex on apex, down to {truth.depth_nm:.0f} nm", 14.5, colour=_INK2)
        ax = pic.fig.add_axes(_px(84, 826, 700, 186), label="tip_error")
        line = np.arange(view.header.n_lines)
        ax.plot(line, curve["nominal"], color=_GREY, lw=2.4, ls=(0, (5, 3)), gid="tip_error_nominal")
        ax.plot(line, curve["estimate"], color=_BLUE, lw=3.2, gid="tip_error_estimate")
        for ev in view.events:
            ax.axvline(ev.line, color=_ALERT, lw=2.2, gid="event_marker")
        ax.set(xlim=(0, view.header.n_lines), ylim=(0, 1.12 * max(np.nanmax(curve["nominal"]), np.nanmax(np.nan_to_num(curve["estimate"])), 1.0)))
        ax.set_xticks([0, view.header.n_lines // 2, view.header.n_lines], ["0", str(view.header.n_lines // 2), f"line {view.header.n_lines}"])
        ax.tick_params(labelsize=13.5, colors=_INK2, length=0)
        ax.grid(True, axis="y", color=_LINE, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        for k, (name, colour, text, value) in enumerate((("tip_nm", _BLUE, "estimated tip, median after the change" if second is None else f"estimated tip, from line {second.line} on", numbers["tip_nm"]),
                                                        ("tip_nominal_nm", _GREY, "fresh tip assumed, median after the change", numbers["tip_nominal_nm"]))):
            y = 846 + 84 * k
            pic._rule(810, 850, y, colour=colour, lw=3.2)
            pic._text(name, 864, y, "no estimate" if math.isnan(value) else f"{value:.1f} nm", 24, weight="semibold")
            for j, part in enumerate(pic._wrap(text, 14.5, 300, 2)):
                pic._text("", 864, y + 30 + 21 * j, part, 14.5, colour=_INK2)
        _tips_at_end(pic, view, truth, n)
        if view.events:
            pic._rule(810, 850, 1008, colour=_ALERT, lw=2.2)
            pic._text("event_note", 864, 1008, "tip change detected" if second is None else "second tip found" if view.events[0] is second else "tip change detected; then second tip found", 14.5, colour=_INK2)
        pic._text("sources", 40, 1054, "One simulated scan. The scan process, the estimates and the agent never read the true tip or surface."
                  + ("" if second is None else " The true second tip has the sharp shape that the check assumes; with a blunter one the error is larger."), 13.5,
                  colour=_INK2)
        pic.fig.canvas.draw()
    pic.numbers = numbers
    return pic
