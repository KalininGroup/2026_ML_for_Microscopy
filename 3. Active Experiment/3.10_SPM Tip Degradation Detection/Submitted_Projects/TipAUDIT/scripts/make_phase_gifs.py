"""Four explainer animations, one per phase of the method, on validation scans.

    .\\py.cmd scripts\\make_phase_gifs.py                  # all four phases on scan_val_007
    .\\py.cmd scripts\\make_phase_gifs.py 4 scan_val_029   # phase 4 on a grating, where the correction is easier to see
    .\\py.cmd scripts\\make_phase_gifs.py 2 3              # only phases 2 and 3
    .\\py.cmd scripts\\make_phase_gifs.py dark             # for GitHub's dark theme (..._dark.gif)

They illustrate the four phases with real data:

    1 baseline     TipNet's score on the first 10 % of lines, and the start-up correction
    2 detect       line by line up to the alarm: TipNet's layers, the spike check, the OR
    3 classify     the wait for EventNet's window, then EventNet layer by layer
    4 reconstruct  the rest of the scan, the radius fit, the estimated tip, then flattening and erosion

The scan is streamed through CombinedDetector exactly as in scoring (tipdet.demo.stream),
and every number, curve and picture comes from that run: scores, thresholds, the alarm
line, the damage type, the radius curve and the surface. What the detector does not keep
is recomputed with the same weights and formulas, only to be drawn, and compared with the
detector's own results first: the activations inside the two networks, the height jump
along a line, the curves the radius fit tries, and the image that is eroded. Block faces
show the average of a layer's channels. The true onset and damage type (from the label)
are drawn but never given to the detector. Texts, close-ups and timings are written for
scan_val_007 (debris pickup at line 318, alarm at line 319). The phase 4 close-up sits on the
edge of the DNA network. Phase 4 also has a close-up for scan_val_029 (abrupt fracture at
line 185 on a grating), where step edges make the correction clearer and an earlier line of
the same grating serves as a check.

Writes results/figures/method_phase<N>_<name>_<scan>.gif: 1280 x 636, 19 to 36 seconds,
under 2 MB each. Takes about a minute and a half.
"""

import sys
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.demo import stream
from tipdet.detectors import SpikeDetector, combined_settings
from tipdet.io import CLASS_NAMES, load_manifest
from tipdet.model import (EVENT_AFTER, EVENT_BEFORE, LAYERS, event_window, load_event_net, load_net, prepare,
                          prepare_event)
from tipdet.reconstruct import NOMINAL_RADIUS_NM, RADIUS_GRID, RAMP_LENGTHS, combine_channels, erode_rows, flatten

W, H, DPI = 1280, 720, 100
TITLE_STRIP = 84                  # rows at the top that are left out of the saved GIF
PT = 72.0 / DPI                                     # pixels -> points

# Shared colors for the four phase animations.
INK, MUTED, WIRE, RULE, GRID = "#162e43", "#486175", "#597185", "#cfdae1", "#e6ecf0"
TIP_TEXT, TIP, TIP_FILL, TIP_BRIGHT = "#006d68", "#007b72", "#bcf1e5", "#13c7ac"
EVENT_TEXT, EVENT, EVENT_FILL, EVENT_MID, EVENT_DARK = "#5345ad", "#5948b0", "#e3defe", "#d4ccfc", "#6553c6"
ALARM_TEXT, ALARM, ALARM_MARK = "#b03a12", "#b83d10", "#c44719"
EMPTY, PANEL = "#eef2f5", "#f4f7f9"                  # not scanned yet; quiet background
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.88}   # behind labels inside a plot
UP, DOWN, CALM = "#ee8a55", "#8ea0ae", "#cdd6dd"     # height jumps: up, down, within the noise
GUESS, IDLE = "#58bdae", "#c3bbee"                   # TipNet's raw guesses; a wire that carries nothing yet
CARD, CARD_SHADE, TIP_SHADE, AXIS = "#e4eaee", "#d3dce3", "#8fd6c9", "#b9c6cf"   # input data; a block's side; an axis
DORMANT, DORMANT_TEXT = "#e7ecf0", "#93a6b5"         # the alarm before it is raised
TIP_RAMP = LinearSegmentedColormap.from_list("tip", ["#f5fbfa", "#bcf1e5", "#58bdae", "#007b72", "#003f3b"])
EVENT_RAMP = LinearSegmentedColormap.from_list("event", ["#f7f5ff", "#e3defe", "#9387d7", "#5948b0", "#2c2269"])
BG, ON_IMAGE, ON_ALARM, ONSET = "#ffffff", "#ffffff", "#ffffff", INK   # page; marks on the grey image; text on the alarm; true onset

DARK = "dark" in sys.argv[1:]
if DARK:   # GitHub's dark page, with the IBM colour-blind-safe palette: 648FFF 785EF0 DC267F FE6100 FFB000
    BG, ON_IMAGE, ON_ALARM, ONSET = "#0d1117", "#ffffff", "#ffffff", "#ffb000"
    INK, MUTED, WIRE, RULE, GRID = "#e6edf3", "#9da7b3", "#8b949e", "#30363d", "#21262d"
    TIP_TEXT, TIP, TIP_FILL, TIP_BRIGHT = "#8caeff", "#648fff", "#1b2c57", "#648fff"
    EVENT_TEXT, EVENT, EVENT_FILL, EVENT_MID, EVENT_DARK = "#a998ff", "#785ef0", "#241c4d", "#4b3aa0", "#a998ff"
    ALARM_TEXT, ALARM, ALARM_MARK = "#ff6aa9", "#dc267f", "#dc267f"
    EMPTY, PANEL = "#161b22", "#131920"
    LABEL_BOX = dict(LABEL_BOX, facecolor=BG)
    UP, DOWN, CALM = "#fe6100", "#6e7681", "#3d444d"
    GUESS, IDLE = "#4668c4", "#3a3360"
    CARD, CARD_SHADE, TIP_SHADE, AXIS = "#2a313a", "#1f252d", "#142142", "#484f58"
    DORMANT, DORMANT_TEXT = "#21262d", "#6e7681"
    TIP_RAMP = LinearSegmentedColormap.from_list("tip", ["#101827", "#1b2c57", "#3f66d6", "#648fff", "#d3dfff"])
    EVENT_RAMP = LinearSegmentedColormap.from_list("event", ["#15122b", "#2c2168", "#5a44c8", "#785ef0", "#ddd5ff"])
DRAWN = (BG, ON_IMAGE, ONSET, INK, MUTED, WIRE, RULE, GRID, TIP_TEXT, TIP, TIP_FILL, TIP_BRIGHT, EVENT_TEXT, EVENT, EVENT_FILL,
         EVENT_MID, EVENT_DARK, ALARM_TEXT, ALARM, ALARM_MARK, EMPTY, PANEL, UP, DOWN, CALM, GUESS, IDLE, CARD,
         CARD_SHADE, TIP_SHADE, AXIS, DORMANT, DORMANT_TEXT)        # kept exact in the gif palette


def _font(family, weight):
    try:
        font_manager.findfont(font_manager.FontProperties(family=family, weight=weight), fallback_to_default=False)
        return family, weight
    except ValueError:
        return "DejaVu Sans", "bold" if weight == "bold" or "Semibold" in family else "normal"


FONTS = {"regular": _font("Segoe UI", "normal"), "semibold": _font("Segoe UI Semibold", "normal"),
         "bold": _font("Segoe UI", "bold")}
plt.rcParams["lines.scale_dashes"] = False


# --- the real run ---------------------------------------------------------------------------

class Run:
    """One scan streamed through the detector, and what the animations need from it."""

    def __init__(self, scan_id):
        entry = next(e for split in ("val", "train") for e in load_manifest(split) if e["scan_id"] == scan_id)
        label = entry["label"]
        self.entry, self.scan_id = entry, scan_id
        self.n, self.m, self.pixel = entry["n_lines"], entry["n_columns"], float(entry["pixel_size_nm"])
        self.onset, self.true_class = int(label["onset_line"]), int(label["degradation_class"])
        self.seconds_per_line = 1.0 / float(label["line_rate_hz"])
        self.event_line, self.event_probs = None, None
        seconds, types = [], []
        for step in stream(entry):
            detector = step["detector"]
            seconds.append(step["seconds"])
            damaged = np.asarray(step["class_probs"], dtype=np.float64)[1:]
            types.append(damaged / max(float(damaged.sum()), 1e-12))
            if self.event_probs is None and detector.type_probs is not None:
                self.event_line, self.event_probs = step["y"], detector.type_probs.copy()
        self.detector, self.ms_per_line = detector, 1000.0 * float(np.median(seconds))
        self.types = np.array(types)                              # per line: the reported shares of the four types
        self.trace, self.retrace = np.stack(detector.traces), np.stack(detector.retraces)
        self.out = np.array(detector.cnn.outputs)                 # per line: damage, 5 classes, log radius
        self.spike = np.array(detector.spike.explain)             # per line: up, down, score, ratio
        self.evidence = np.array(detector.explain)                # per line: spike, network (alarm above 0)
        self.start, self.context, self.k = detector.start, detector.context, detector.k
        self.excess, self.t_cnn, self.t_spike = detector.excess, detector.t_cnn, detector.t_spike
        self.typical, self.startup = detector.typical_startup, np.array(detector.startup)
        self.score = self.out[:, 0] - self.excess                 # what is compared with t_cnn
        self.fired_by, self.alarm = detector.fired_by if detector.fired_by else (None, None)
        final = detector.finalize()
        self.radius, self.surface = final["tip_radius_per_line"].astype(np.float64), final["surface"]
        live = self.trace - np.median(self.trace, axis=1, keepdims=True)
        self.live, self.live_limits = live, tuple(np.percentile(live, [1, 99.5]))

    def clock(self, y):
        """Time since the scan started when line y is finished, as m:ss."""
        seconds = int(round((y + 1) * self.seconds_per_line))
        return f"{seconds // 60}:{seconds % 60:02d}"


def gray(image, limits):
    low, high = limits
    return np.clip(255.0 * (image - low) / max(high - low, 1e-9), 0, 255).astype(np.uint8)


def shrink(image, width, height):
    """Area-average a float image down to (height, width)."""
    return np.asarray(Image.fromarray(np.asarray(image, dtype=np.float32)).resize((width, height), Image.BOX))


# --- drawing toolkit: one 1280 x 720 surface in pixel coordinates, y down ------------------

class Stage:
    def __init__(self):
        self.fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, W), ylim=(H, 0))
        self.ax.set_autoscale_on(False)
        self.ax.axis("off")
        self.frames, self.durations = [], []           # zlib-packed RGB frames and their times in ms
        self.record = None                             # a list here collects everything drawn meanwhile

    def _keep(self, artist):
        if self.record is not None:
            self.record.append(artist)
        return artist

    def text(self, x, y, s, size=19, weight="regular", color=INK, ha="left", va="baseline", z=6, **kw):
        family, face = FONTS[weight]
        return self._keep(self.ax.text(x, y, s, fontsize=size * PT, family=family, weight=face, color=color, ha=ha,
                                       va=va, zorder=z, **kw))

    def line(self, xs, ys, color=INK, width=2.0, z=4, dash=None, cap="round"):
        style = (0, tuple(d * PT for d in dash)) if dash else "-"
        return self._keep(self.ax.plot(xs, ys, color=color, lw=width * PT, ls=style, zorder=z, solid_capstyle=cap,
                                       solid_joinstyle="round", dash_capstyle="butt")[0])

    def _add(self, patch, fill, edge, width, z, alpha):
        patch.set(facecolor=fill or "none", edgecolor=edge or "none", linewidth=width * PT, zorder=z, alpha=alpha,
                  joinstyle="round")
        return self._keep(self.ax.add_patch(patch))

    def rect(self, x, y, w, h, fill=None, edge=None, width=1.5, radius=0, z=3, alpha=None):
        patch = (FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}") if radius
                 else Rectangle((x, y), w, h))
        return self._add(patch, fill, edge, width, z, alpha)

    def poly(self, points, fill=None, edge=None, width=1.5, z=3, alpha=None, closed=True):
        return self._add(Polygon(np.asarray(points, dtype=float), closed=closed), fill, edge, width, z, alpha)

    def circle(self, x, y, r, fill=None, edge=None, width=1.5, z=5, alpha=None):
        return self._add(Circle((x, y), r), fill, edge, width, z, alpha)

    def image(self, array, x, y, w, h, z=2, **kw):
        return self._keep(self.ax.imshow(array, extent=(x, x + w, y + h, y), aspect="auto", interpolation="nearest",
                                         zorder=z, **kw))

    def arrow(self, x0, y0, x1, y1, color=WIRE, width=2.4, z=4, head=9.0):
        """A straight arrow; returns (shaft, head) so both can be recoloured."""
        d = np.array([x1 - x0, y1 - y0], dtype=float)
        d /= np.hypot(*d)
        tip, back = np.array([x1, y1]), np.array([x1, y1]) - head * d
        side = 0.55 * head * np.array([-d[1], d[0]])
        shaft = self.line([x0, back[0]], [y0, back[1]], color, width, z, cap="butt")
        return shaft, self.poly([tip, back + side, back - side], fill=color, z=z)

    def snap(self, ms):
        """Record the picture as it is now and show it for `ms` milliseconds."""
        self.fig.canvas.draw()
        frame = zlib.compress(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].tobytes(), 1)
        if self.frames and frame == self.frames[-1]:
            self.durations[-1] += ms
        else:
            self.frames.append(frame)
            self.durations.append(ms)

    def frame(self, i):
        return np.frombuffer(zlib.decompress(self.frames[i]), dtype=np.uint8).reshape(H, W, 3)

    def close(self):
        plt.close(self.fig)


def header(st, number, title, timing):
    """Only the rule above the caption: the phase title is the README heading above each GIF,
    and the strip where it used to be drawn (the top TITLE_STRIP rows) is cut off on saving."""
    st.line([40, 1240], [646, 646], RULE, 1.6, z=1)


def pair(st, x, y, lead, rest, size=17, color=INK, rest_color=MUTED, rest_size=None, gap=8):
    """A bold lead-in and plain text after it, on one line."""
    first = st.text(x, y, lead, size, "bold", color)
    width = first.get_window_extent(st.fig.canvas.get_renderer()).width
    return first, st.text(x + width + gap, y, rest, rest_size or size, color=rest_color)


def show(artists, on=True):
    for artist in artists:
        artist.set_visible(on)


class Caption:
    """One sentence under the picture: a bold lead-in, then plain text."""

    def __init__(self, st, y=690):
        self.st, self.x = st, 40
        self.lead, self.rest = st.text(self.x, y, "", 22, "bold"), st.text(self.x, y, "", 22)

    def set(self, lead, rest="", color=INK):
        self.lead.set(text=lead, color=color)
        width = self.lead.get_window_extent(self.st.fig.canvas.get_renderer()).width if lead else 0.0
        self.rest.set(text=rest, x=self.x + width + (8 if lead and rest else 0))


class ScanPanel:
    """The image so far: lines appear from the top as they are scanned."""

    def __init__(self, st, run, x, y, size, title="Scan so far", image=None, limits=None, stacked=False):
        self.st, self.run, self.x, self.y, self.size, self.stacked = st, run, x, y, size, stacked
        self.full = self.picture_of(run.live if image is None else image, run.live_limits if limits is None else limits)
        self.empty = np.array(matplotlib.colors.to_rgb(EMPTY)) * 255
        self.buffer = np.empty((size, size, 3), dtype=np.uint8)
        self.title = st.text(x, y - 14, title, 20, "bold")
        self.picture = st.image(self.buffer, x, y, size, size, z=2)
        st.rect(x, y, size, size, edge=RULE, width=1.5, z=3)
        self.front = st.line([x, x + size], [y, y], INK, 1.5, z=4, cap="butt")
        self.status = st.text(x, y + size + 28, "", 19, "semibold")
        self.clock = st.text(x, y + size + (54 if stacked else 28), "", 17 if stacked else 19, color=MUTED)
        self.show(-1)

    def picture_of(self, image, limits):
        """An image of the whole scan as grey levels at the size of the panel."""
        return gray(shrink(image, self.size, self.size), limits)

    def row(self, line):
        """Vertical pixel position of the top of scan line `line`."""
        return self.y + line * self.size / self.run.n

    def show(self, line, front=True):
        rows = int((line + 1) * self.size / self.run.n)
        self.buffer[:rows] = self.full[:rows, :, None]
        self.buffer[rows:] = self.empty
        self.picture.set_data(self.buffer)
        self.front.set(ydata=[self.y + rows, self.y + rows], visible=front and 0 < rows < self.size)
        done = line >= self.run.n - 1
        self.status.set_text("" if line < 0 else f"All {self.run.n:,} lines scanned" if done else
                             f"Line {line:,} of {self.run.n:,}")
        time = "" if line < 0 else f"in {self.run.clock(line)}" if done else f"{self.run.clock(line)} into the scan"
        if self.stacked:
            self.clock.set_text(time)
            return
        width = self.status.get_window_extent(self.st.fig.canvas.get_renderer()).width
        self.clock.set(text=f"·  {time}" if time else "", x=self.x + width + 10)

    def wipe(self, picture, rows):
        """Show another picture of the scan in the top `rows` pixel rows; the rule marks how far it has come."""
        self.buffer[:rows] = picture[:rows, :, None]
        self.picture.set_data(self.buffer)
        self.front.set(ydata=[self.y + rows, self.y + rows], visible=0 < rows < self.size)

    def band(self, first, last, fill=None, edge=None, width=2.0, alpha=None, z=4):
        """A rectangle over scan lines first..last (inclusive); move it with place()."""
        patch = self.st.rect(self.x, self.row(first), self.size, self.row(last + 1) - self.row(first), fill, edge,
                             width, z=z, alpha=alpha)
        return patch

    def place(self, patch, first, last):
        patch.set_bounds(self.x, self.row(first), self.size, self.row(last + 1) - self.row(first))

    def mark(self, line, color, dash=None):
        """A rule across the image at one scan line."""
        y = self.row(line + 0.5)
        return self.st.line([self.x, self.x + self.size], [y, y], color, 2.0, z=6.5, dash=dash, cap="butt")

    def note(self, y, text, color, dash=None, ink=INK):
        """What a rule means: a sample of it and a few words, at height y inside the panel."""
        key = self.st.line([self.x + 8, self.x + 30], [y - 5, y - 5], color, 2.0, z=7, dash=dash, cap="butt")
        return key, self.st.text(self.x + 37, y, text, 16, "semibold", ink, z=7)


class Chart:
    """A plot area in stage pixels with hairline grid; data are placed with px() and py()."""

    def __init__(self, st, x, y, w, h, xlim, ylim):
        self.st, self.x, self.y, self.w, self.h = st, x, y, w, h
        self.xlim, self.ylim = xlim, ylim
        st.line([x, x + w], [y + h, y + h], AXIS, 1.0, z=2, cap="butt")

    def px(self, v):
        return self.x + (np.asarray(v, dtype=float) - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def py(self, v):
        return self.y + self.h - (np.asarray(v, dtype=float) - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def yticks(self, values, fmt="{:g}", size=16):
        for v in values:
            self.st.line([self.x, self.x + self.w], [self.py(v)] * 2, GRID, 1.0, z=1, cap="butt")
            self.st.text(self.x - 8, self.py(v), fmt.format(v).replace("-", "−"), size, color=MUTED, ha="right",
                         va="center")

    def xticks(self, values, fmt="{:g}", size=16):
        return [self.st.text(self.px(v), self.y + self.h + 22, fmt.format(v), size, color=MUTED, ha="center")
                for v in values]


class Block:
    """A stack of feature maps drawn as a box. The front face is a picture that can change;
    the lines on the top and side stand for the other channels."""

    def __init__(self, st, x, y, w, h, slabs, edge, fill, shade, dx=9, dy=-8):
        st.poly([(x, y), (x + dx, y + dy), (x + w + dx, y + dy), (x + w, y)], fill=fill, edge=edge, z=3)
        st.poly([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], fill=shade, edge=edge,
                z=3)
        for k in range(1, slabs):
            f = k / slabs
            st.line([x + f * dx, x + w + f * dx, x + w + f * dx], [y + f * dy, y + f * dy, y + h + f * dy], edge, 1.0,
                    z=4, cap="butt")
        self.face = st.image(blank(h, w), x, y, w, h, z=4)
        self.outline = st.rect(x, y, w, h, edge=edge, width=1.5, z=5)

    def glow(self, on):
        self.outline.set_linewidth((3.5 if on else 1.5) * PT)


def route(*corners, radius=10.0):
    """Points of a wire of level and upright runs through the given corners, each corner rounded."""
    points = [np.array(corner, dtype=float) for corner in corners]
    path, turn = [points[0]], np.linspace(0.0, 1.0, 9)[:, None]
    for before, corner, after in zip(points, points[1:], points[2:]):
        start = corner + radius * np.sign(before - corner)
        end = corner + radius * np.sign(after - corner)
        path.extend((1 - turn) ** 2 * start + 2 * (1 - turn) * turn * corner + turn ** 2 * end)
    path.append(points[-1])
    return np.array(path)[:, 0], np.array(path)[:, 1]


def levels(values, top, steps=9):
    """Values in 0..top as whole steps 0..steps-1 (a few flat shades keep the gif small)."""
    return np.clip(np.rint(np.asarray(values) / top * (steps - 1)), 0, steps - 1).astype(np.uint8)


def shades(ramp, steps=9):
    return (ramp(np.linspace(0.0, 1.0, steps))[:, :3] * 255).astype(np.uint8)


# --- phase 1: learn the sample's baseline -------------------------------------------------

def phase1(run):
    st = Stage()
    header(st, 1, "Learn the sample’s baseline", "First 10% of the scan")
    caption = Caption(st)
    panel = ScanPanel(st, run, 40, 140, 420)
    last = run.start - 1                                             # last line of the first 10 %
    panel.band(0, last, fill=TIP_BRIGHT, alpha=0.20, z=3)
    panel.band(0, last, edge=TIP_TEXT, width=2.0, z=5)
    st.text(52, panel.row(run.start) + 30, "First 10%: the tip is always healthy here", 17, "bold", TIP_TEXT)
    window = panel.band(0, 0, edge=TIP_TEXT, width=1.5, z=6)
    window.set_visible(False)

    # TipNet's score on every line of the first 10 %
    left, top, width, height = 600, 156, 640, 236
    low, high = np.floor(run.out[run.context:run.start, 0].min() * 2) / 2, -0.5
    chart = Chart(st, left, top, width, height, (0, last), (low - 0.25, high))
    st.text(520, 126, "TipNet’s damage score for each new line", 20, "bold")
    chart.yticks(np.arange(low, high + 0.01, 0.5), "{:.1f}")
    chart.xticks([0, 20, 40, 60, 80, 100])
    st.text(left + width, top + height + 46, "scan line", 16, color=MUTED, ha="right")
    first = chart.px(run.context)
    st.rect(left, top, first - left, height, fill=PANEL, z=1)
    st.text((left + first) / 2, top + height / 2, f"TipNet needs\n{run.context} lines first", 17, color=MUTED,
            ha="center", va="center", linespacing=1.5)
    trace = st.line([], [], TIP, 2.0, z=5)
    dot = st.circle(0, 0, 5.5, fill=TIP, edge=BG, width=2.0, z=7)
    dot.set_visible(False)
    median = float(np.median(run.startup))
    typical_line = st.line([first, left + width], [chart.py(run.typical)] * 2, MUTED, 1.5, z=4, dash=(6, 4), cap="butt")
    median_line = st.line([first, first], [chart.py(median)] * 2, TIP_TEXT, 2.5, z=6, cap="butt")
    typical_line.set_visible(False)
    median_line.set_visible(False)

    # the sum under the chart: this scan - typical clean scan = correction
    groups = []

    def tile(x, name, note, value, key=None):
        parts = [st.text(x + (40 if key else 0), 462, name, 20, "bold"), st.text(x, 490, note, 16, color=MUTED),
                 st.text(x, 548, value, 44, "bold")]
        if key:
            parts.append(st.line([x, x + 30], [455, 455], z=6, cap="butt", **key))
        groups.append(parts)

    number = "{:.3f}".format
    tile(520, "This scan", f"median of its {run.startup.size} healthy lines", number(median).replace("-", "−"),
         {"color": TIP_TEXT, "width": 2.5})
    groups.append([st.text(752, 544, "−", 40, color=MUTED, ha="center")])
    tile(778, "Typical clean scan", "median of the clean training scans", f"({number(run.typical)})".replace("-", "−"),
         {"color": MUTED, "width": 1.5, "dash": (6, 4)})
    groups.append([st.text(1040, 544, "=", 40, color=MUTED, ha="center")])
    tile(1066, "Correction", "taken off later scores", number(run.excess))
    for group in groups:
        for part in group:
            part.set_visible(False)

    def reveal(*which):
        for i in which:
            for part in groups[i]:
                part.set_visible(True)

    # the film
    caption.set("The tip starts healthy.", "Damage never begins in the first 10% of a scan.")
    st.snap(2200)
    caption.set(f"Lines 0 to {run.context - 1}:", f"TipNet needs {run.context} lines before it can score one.")
    for y in range(run.context):
        panel.show(y)
        if y % 3 == 2 or y == run.context - 1:
            st.snap(90)
    st.snap(700)
    caption.set(f"From line {run.context} on,",
                f"TipNet reads the newest {run.context} lines (the box) and scores the newest one.")
    window.set_visible(True)
    for y in range(run.context, run.start):
        panel.show(y)
        panel.place(window, y - run.context + 1, y)
        lines = np.arange(run.context, y + 1)
        trace.set_data(chart.px(lines), chart.py(run.out[lines, 0]))
        dot.set(center=(chart.px(y), chart.py(run.out[y, 0])), visible=True)
        st.snap(70)
    st.snap(900)
    dot.set_visible(False)
    window.set_visible(False)
    caption.set("This scan’s healthy level", f"is the median of those {run.startup.size} scores.")
    median_line.set_visible(True)
    for step in range(1, 7):
        median_line.set_xdata([first, first + (left + width - first) * step / 6])
        st.snap(60)
    reveal(0)
    st.snap(2000)
    caption.set("A typical clean scan", "scores about the same.")
    typical_line.set_visible(True)
    reveal(1, 2)
    st.snap(2200)
    caption.set(f"The extra, {number(run.excess)}, is taken off every later score.",
                "Here the two nearly match, so the correction is tiny.")
    reveal(3, 4)
    st.snap(4500)
    return st


# --- phase 2: detect damage ------------------------------------------------------------------

WHAT = {1: "the tip starts to go blunt", 2: "the tip breaks", 3: "the tip grows a second point",
        4: "debris sticks to the tip"}                               # the true event, by damage class
CLOSE_UP = (560, 616)        # columns shown on the block faces, one per pixel
SPAN = 24                    # lines shown in the two score charts


def tipnet_views(run):
    """Inside TipNet: the average activation of each convolution layer (lines x columns) and
    the pooled numbers per line. Same weights as the detector, whole image in one pass."""
    net = load_net(combined_settings()["model"])
    x = prepare(torch.from_numpy(run.trace), torch.from_numpy(run.retrace), run.pixel).unsqueeze(0)
    maps = []
    with torch.no_grad():
        for conv, (_, ky, _, _, dy) in zip(net.convs, LAYERS):
            x = F.relu(conv(F.pad(x, (0, 0, (ky - 1) * dy, 0))))          # as TipNet.forward
            maps.append(x[0].mean(dim=0).numpy())
        pooled = torch.cat([x.amax(dim=-1), x.mean(dim=-1)], dim=1)
        out = net.head(pooled)[0].T.numpy()
    if not np.allclose(out[:, 0], run.out[:, 0], atol=1e-3):
        raise RuntimeError("the offline pass through TipNet does not reproduce the detector's scores")
    return maps, pooled[0].T.numpy()


def jump_profile(run, y):
    """What the spike check looks at once line y is in: how far line y-1 rises above its two
    neighbours, per column (nm), and the half-width of its noise band. Same formula as SpikeDetector."""
    lines, sigmas = [], []
    for row in range(y - 3, y + 1):
        trace, retrace = run.trace[row].astype(np.float64), run.retrace[row].astype(np.float64)
        offset = np.median(trace - retrace)
        sigmas.append(1.4826 * np.median(np.abs(trace - retrace - offset)) / np.sqrt(2.0) + 1e-6)
        lines.append(np.minimum(trace, retrace + offset))
    z0, z1, z2, z3 = lines
    jump = (z2 - z1) - 0.5 * ((z1 - z0) + (z3 - z2))
    jump -= np.median(jump)
    noise = np.sqrt(5.0) * float(np.mean(sigmas))
    up = float(jump[jump > SpikeDetector.K * noise].sum() / noise)
    if abs(up - run.spike[y, 0]) > 1e-6 * max(1.0, up):
        raise RuntimeError("the redrawn height jump does not match the spike detector")
    return jump, SpikeDetector.K * noise


def phase2(run):
    if run.fired_by != "spike" or run.alarm is None:
        raise SystemExit("phase 2 is written for a scan whose alarm is raised by the spike check")
    st = Stage()
    header(st, 2, "Detect damage", "Every new line until the alarm")
    caption = Caption(st)
    panel = ScanPanel(st, run, 40, 140, 300, stacked=True)
    st.text(40, 540, f"One line takes {run.seconds_per_line:.2f} s to scan.", 16, color=MUTED)
    st.text(40, 564, f"Both checks need about {run.ms_per_line:.0f} ms.", 16, color=MUTED)
    c0, c1 = CLOSE_UP
    window = panel.band(0, 0, edge=TIP_TEXT, width=1.5, z=6)
    scale = panel.size / run.m
    spot = st.rect(0, 0, 1, 1, edge=ON_IMAGE, width=1.5, z=7)
    wedge = st.poly([(0, 0)] * 4, fill=TIP_BRIGHT, alpha=0.16, z=5)
    wedge_edges = [st.line([], [], TIP_TEXT, 1.0, z=6), st.line([], [], TIP_TEXT, 1.0, z=6)]

    # ---- lane 1: TipNet
    pair(st, 384, 126, "CNN 1 · TipNet", f"reads the newest line and the {run.context - 1} before it", 24, TIP_TEXT, INK,
         19, gap=10)
    fx, fy, fw, fh, rows = 384, 204, 56, 99, 3                      # face size; one scan line = 3 px
    mid = fy + fh / 2
    card = Block(st, fx, fy, fw, fh, 4, WIRE, CARD, CARD_SHADE, dx=15, dy=-15)
    st.text(fx + 36, 330, "33 lines", 16, "semibold", ha="center")
    st.text(fx + 36, 351, "4 channels", 16, "semibold", ha="center")
    st.arrow(460, mid, 477, mid)
    maps, pooled = tipnet_views(run)
    strides = np.cumprod([sx for _, _, _, sx, _ in LAYERS])
    first, last = run.start, run.alarm + 12
    blocks, faces = [], []
    for k, (channels, *_rest) in enumerate(LAYERS):
        x = 482 + 71 * k
        blocks.append(Block(st, x, fy, fw, fh, (1, 2, 2, 3, 3)[k], TIP, TIP_FILL, TIP_SHADE))
        st.text(x + fw / 2 + 4, 330, str(channels), 17, "semibold", ha="center")
        if k:
            st.line([x - 6, x - 1], [mid, mid], TIP, 2.0, z=4, cap="butt")
        part = maps[k][:, c0 // strides[k]:c1 // strides[k]]
        top = np.percentile(part[first:last + 1], 99.5)
        faces.append(np.repeat(levels(part, top), fw // part.shape[1], axis=1))
    st.text(482 + 71 * 2 + fw / 2 + 4, 178, "5 causal convolutions", 19, "bold", TIP_TEXT, ha="center")
    st.text(482 + 71 * 2 + fw / 2 + 4, 351, "live activations, averaged over each layer’s channels", 15, color=MUTED,
            ha="center")
    tip_shades = shades(TIP_RAMP)
    close = gray(run.live[:, c0:c1], run.live_limits)                # the close-up of the image itself
    st.arrow(835, mid, 850, mid)
    pool_x = 853
    pool_face = st.image(blank(96, 12), pool_x, mid - 48, 12, 96, z=4)
    st.rect(pool_x, mid - 48, 12, 96, edge=TIP, width=1.5, z=5)
    st.text(pool_x + 6, 330, "max +", 16, "semibold", ha="center")
    st.text(pool_x + 6, 351, "mean", 16, "semibold", ha="center")
    half = pooled.shape[1] // 2
    pool_levels = np.concatenate([levels(pooled[:, :half], np.percentile(pooled[first:last + 1, :half], 99.5)),
                                  levels(pooled[:, half:], np.percentile(pooled[first:last + 1, half:], 99.5))], axis=1)
    st.arrow(869, mid, 884, mid)

    cx, cw = 912, 168                                               # both charts share this x range
    tip_chart = Chart(st, cx, 200, cw, 110, (0, 1), (-3.0, 9.0))
    tip_chart.yticks([0, 4, 8], size=15)
    st.text(cx, 178, "Damage score", 17, "bold")
    tip_value = st.text(cx + cw, 178, "", 19, "bold", ha="right")
    st.line([cx, cx + cw], [tip_chart.py(run.t_cnn)] * 2, MUTED, 1.5, z=4, dash=(6, 4), cap="butt")
    st.text(cx + 3, tip_chart.py(run.t_cnn) - 6, f"high: above {run.t_cnn:.1f}", 14, color=MUTED, bbox=LABEL_BOX)
    tip_trace = st.line([], [], TIP, 2.0, z=5)
    tip_high = st.ax.plot([], [], "o", ms=9.5 * PT, mfc=TIP, mec=BG, mew=1.6 * PT, zorder=7)[0]
    st.text(cx, 332, f"{SPAN} lines ago", 14, color=MUTED)
    st.text(cx + cw, 332, "now", 14, color=MUTED, ha="right")
    st.text(cx + cw - 52, 356, "High scores in a row", 15, color=MUTED, ha="right")
    lamps = [st.circle(cx + cw - 40 + 17 * i, 351, 6, fill=BG, edge=TIP, width=1.5, z=6) for i in range(3)]

    # ---- lane 2: the spike check
    st.line([384, cx + cw], [376, 376], RULE, 1.6, z=1, dash=(5, 5), cap="butt")
    pair(st, 384, 410, "Spike check", "no neural network", 24, INK, MUTED, 19, gap=10)
    jx, jy, jw, jh = 420, 452, 420, 144
    jump_chart = Chart(st, jx, jy, jw, jh, (0, run.m - 1), (-2.5, 4.5))
    jump_chart.yticks([-2, 0, 2, 4], size=15)
    jump_title = st.text(jx, 438, "", 17, "bold")
    st.rect(jx + jw - 130, 427, 11, 11, fill=UP, z=5)
    st.text(jx + jw - 114, 438, "up", 15, color=MUTED)
    st.rect(jx + jw - 62, 427, 11, 11, fill=DOWN, z=5)
    st.text(jx + jw - 46, 438, "down", 15, color=MUTED)
    st.text(jx, jy + jh + 21, "0", 14, color=MUTED)
    st.text(jx + jw / 2, jy + jh + 21, "position along the line", 14, color=MUTED, ha="center")
    st.text(jx + jw, jy + jh + 21, f"{run.m * run.pixel:,.0f} nm", 14, color=MUTED, ha="right")
    fills = [st.poly([(0, 0)] * 3, fill=color, z=3) for color in (CALM, UP, DOWN)]
    columns = jump_chart.px(np.arange(run.m))
    st.arrow(848, jy + jh / 2, 884, jy + jh / 2)

    spike_chart = Chart(st, cx, jy, cw, jh, (0, 1), (0.0, 13.0))
    spike_chart.yticks([0, 4, 8, 12], size=15)
    st.text(cx, 438, "Jump score", 17, "bold")
    spike_value = st.text(cx + cw, 438, "", 19, "bold", ha="right")
    st.line([cx, cx + cw], [spike_chart.py(run.t_spike)] * 2, MUTED, 1.5, z=4, dash=(6, 4), cap="butt")
    st.text(cx + 3, spike_chart.py(run.t_spike) - 6, f"alarm above {run.t_spike:.1f}", 14, color=MUTED,
            bbox=LABEL_BOX)
    spike_trace = st.line([], [], MUTED, 2.0, z=5)
    spike_high = st.ax.plot([], [], "o", ms=10.5 * PT, mfc=ALARM_MARK, mec=BG, mew=1.6 * PT, zorder=7)[0]
    st.text(cx, jy + jh + 21, f"{SPAN} lines ago", 14, color=MUTED)
    st.text(cx + cw, jy + jh + 21, "now", 14, color=MUTED, ha="right")
    onset_marks = [st.line([], [], ONSET, 1.5, z=3, dash=(3, 3), cap="butt") for _ in range(2)]
    onset_notes = [st.text(0, chart.y + 3, "damage starts", 14, ha="right", va="top", bbox=LABEL_BOX, visible=False)
                   for chart in (tip_chart, spike_chart)]

    # ---- either check raises the alarm
    ox, oy = 1108, 392
    wires = [st.line(*route((cx + cw + 4, mid), (ox, mid), (ox, oy - 21)), WIRE, 2.4, z=4),
             st.line(*route((cx + cw + 4, jy + jh / 2), (ox, jy + jh / 2), (ox, oy + 21)), WIRE, 2.4, z=4)]
    gate = st.circle(ox, oy, 21, fill=BG, edge=WIRE, width=2.4, z=6)
    st.text(ox, oy + 6, "OR", 17, "bold", ha="center", z=7)
    out_arrow = st.arrow(ox + 21, oy, 1146, oy)
    alarm_box = st.rect(1148, oy - 21, 92, 42, fill=DORMANT, radius=8, z=5)
    alarm_text = st.text(1194, oy + 7, "ALARM", 19, "bold", DORMANT_TEXT, ha="center", z=7)
    alarm_note = st.text(1194, oy + 46, "no alarm", 16, color=MUTED, ha="center")
    network_line = next((y for y in range(run.start, run.n) if run.evidence[y, 1] > 0), None)

    def feed(y):
        """Line y arrives: the image, TipNet's window, the close-up and the height jump."""
        panel.show(y, front=False)
        top = y - run.context + 1
        panel.place(window, top, y)
        x0, x1, y0, y1 = panel.x + c0 * scale, panel.x + c1 * scale, panel.row(top), panel.row(y + 1)
        spot.set_bounds(x0, y0, x1 - x0, y1 - y0)
        wedge.set_xy([(x1, y0), (fx, fy), (fx, fy + fh), (x1, y1)])
        wedge_edges[0].set_data([x1, fx], [y0, fy])
        wedge_edges[1].set_data([x1, fx], [y1, fy + fh])
        card.face.set_data(np.repeat(close[top:y + 1], rows, axis=0)[:, :, None].repeat(3, axis=2))
        jump, band = jump_profile(run, y)
        jump = np.clip(jump, *jump_chart.ylim)
        parts = ((0.0, np.clip(jump, -band, band)), (band, np.maximum(jump, band)), (-band, np.minimum(jump, -band)))
        for fill, (level, values) in zip(fills, parts):               # within the noise, above it, below it
            base = jump_chart.py(level)
            fill.set_xy([(jx, base), *zip(columns, jump_chart.py(values)), (jx + jw, base)])
        jump_title.set_text(f"Height jump along line {y - 1} (nm)")

    def think(y, upto=5):
        """TipNet's layers answer for line y (the first `upto` of them)."""
        top = y - run.context + 1
        for k in range(upto):
            blocks[k].face.set_data(tip_shades[np.repeat(faces[k][top:y + 1], rows, axis=0)])

    def glow(which=None):
        for k, block in enumerate(blocks):
            block.glow(k == which)

    def score(y):
        """Both scores for line y join their charts."""
        cells = pool_levels[y].reshape(2, half).T                     # 48 rows: max | mean
        pool_face.set_data(tip_shades[np.repeat(np.repeat(cells, 2, axis=0), 6, axis=1)])
        tip_chart.xlim = spike_chart.xlim = (y - SPAN + 1, y)
        lines = np.arange(max(y - SPAN + 1, run.context), y + 1)
        values = run.score[lines]
        tip_trace.set_data(tip_chart.px(lines), tip_chart.py(np.clip(values, *tip_chart.ylim)))
        high = values > run.t_cnn
        tip_high.set_data(tip_chart.px(lines[high]), tip_chart.py(values[high]))
        tip_value.set_text(f"{values[-1]:.1f}".replace("-", "−"))
        streak = 0
        while streak < len(high) and high[-1 - streak]:
            streak += 1
        for i, lamp in enumerate(lamps):
            lamp.set_facecolor(TIP if i < min(streak, 3) else BG)
        lines = np.arange(max(y - SPAN + 1, run.start + 1), y + 1)
        ratio = run.spike[lines, 3]
        spike_trace.set_data(spike_chart.px(lines), spike_chart.py(np.clip(ratio, *spike_chart.ylim)))
        fired = ratio > run.t_spike
        spike_high.set_data(spike_chart.px(lines[fired]), spike_chart.py(ratio[fired]))
        spike_value.set_text(f"{ratio[-1]:.1f}" if ratio.size else "")
        for mark, note, chart in zip(onset_marks, onset_notes, (tip_chart, spike_chart)):
            shown = y - SPAN + 1 <= run.onset <= y
            mark.set_data([chart.px(run.onset)] * 2, [chart.y, chart.y + chart.h])
            mark.set_visible(shown)
            note.set(x=chart.px(run.onset) - 5, visible=shown)

    def light(which):
        """Check 0 (TipNet) or 1 (spike) has fired: its wire, the gate and the alarm turn on."""
        wires[which].set(color=ALARM, linewidth=3.2 * PT)
        gate.set_edgecolor(ALARM)
        for part in out_arrow:
            part.set(color=ALARM)
        alarm_box.set_facecolor(ALARM)
        alarm_text.set_color(ON_ALARM)
        alarm_note.set_text("stays on")

    def step(y, ms):
        feed(y)
        think(y)
        score(y)
        st.snap(ms)

    def wave(y, ms=70):
        """One line, slowly: it arrives, runs through the five layers, then both scores appear."""
        feed(y)
        st.snap(ms)
        for k in range(len(blocks)):
            think(y, k + 1)
            glow(k)
            st.snap(ms)
        glow()
        score(y)

    # the film
    slow = run.onset - 14
    feed(run.start)
    think(run.start)
    score(run.start)
    caption.set("Two checks look at every new line.", "Either one can raise the alarm.")
    st.snap(2600)
    caption.set(f"Lines {run.start} to {slow - 1}:", "both scores stay below their thresholds, so no alarm.")
    for y in range(run.start + 5, slow, 6):
        step(y, 80)
    caption.set("Slower now:", "one line at a time.")
    for y in range(slow, run.onset):
        step(y, 190)
    notes = panel.row((network_line or run.alarm) + 1) + 30          # below the image for the rest of the film
    panel.mark(run.onset, ONSET, dash=(4, 3))
    panel.note(notes, f"damage starts: line {run.onset}", ONSET, dash=(4, 3))
    caption.set(f"Line {run.onset}: {WHAT[run.true_class]}.",
                "The detector is not told. The spike check judges a line once the next one is in.")
    wave(run.onset)
    st.snap(3200)
    for y in range(run.onset + 1, run.alarm):
        step(y, 400)
    caption.set(f"Line {run.alarm}:",
                f"many points of line {run.alarm - 1} jumped up at once, far more than on any line before.")
    wave(run.alarm)
    st.snap(2400)
    caption.set("The spike check fires.", "One unusually large upward jump is enough.")
    wires[1].set(color=ALARM, linewidth=3.2 * PT)
    st.snap(1300)
    light(1)
    panel.mark(run.alarm, ALARM)
    panel.note(notes + 23, f"alarm: line {run.alarm}", ALARM, ink=ALARM_TEXT)
    caption.set(f"ALARM at line {run.alarm},", f"{run.alarm - run.onset} line after the damage. It stays on.",
                color=ALARM_TEXT)
    st.snap(3400)
    if network_line is not None and network_line - run.alarm <= 30:
        caption.set("TipNet reacts too:", "its score climbs as damaged lines fill its window.")
        for y in range(run.alarm + 1, network_line):
            wave(y, 60)
            st.snap(260)
        wave(network_line, 60)
        caption.set(f"Line {network_line}: three high scores in a row.",
                    "TipNet alone would have raised the alarm here.")
        st.snap(900)
        light(0)
        st.snap(4500)
    return st


# --- phase 3: classify the damage ------------------------------------------------------------

TYPES = ("Gradual blunting", "Abrupt fracture", "Double tip", "Debris pickup")
VIEWS = ("height", "slope", "trace − retrace", "pixel size", "line-to-line change", "line exists")


def eventnet_views(run):
    """Inside EventNet, for the window around the alarm: its six input pictures, the average
    activation of each convolution layer (with its number of channels), the pooled numbers
    (line steps x channels) and the hidden layer. Same weights as the detector."""
    net = load_event_net(combined_settings()["event_model"])
    trace, retrace, exists = event_window(run.trace, run.retrace, run.alarm)
    layers = []
    with torch.no_grad():
        x = prepare_event(torch.from_numpy(trace)[None], torch.from_numpy(retrace)[None],
                          torch.from_numpy(exists)[None], run.pixel)
        inputs = x[0].numpy()
        for layer in net.convs:
            x = layer(x)
            if isinstance(layer, torch.nn.ReLU):
                layers.append((x.shape[1], x[0].mean(dim=0).numpy()))
        pooled = torch.cat([x.amax(dim=-1), x.mean(dim=-1)], dim=1)       # as EventNet.forward
        hidden = net.head[1](net.head[0](pooled.flatten(1)))
        logits = net.head[3](hidden)[0].numpy().astype(np.float64)        # head[2] is dropout: off here
    probs = np.exp(logits - logits.max())
    if not np.allclose(probs / probs.sum(), run.event_probs, atol=1e-4):
        raise RuntimeError("the offline pass through EventNet does not reproduce the detector's answer")
    return inputs, layers, pooled[0].numpy().T, hidden[0].numpy()


def blank(height, width):
    face = np.empty((height, width, 3), dtype=np.uint8)
    face[:] = [int(round(255 * part)) for part in matplotlib.colors.to_rgb(BG)]
    return face


def phase3(run):
    first, last = (run.alarm or 0) - EVENT_BEFORE, (run.alarm or 0) + EVENT_AFTER - 1      # EventNet's window
    if run.event_probs is None or first < 0 or last >= run.n:
        raise SystemExit("phase 3 is written for an alarm whose 224-line window lies inside the scan")
    st = Stage()
    header(st, 3, "Classify the damage", "After the alarm")
    caption = Caption(st)
    inputs, layers, pooled, hidden = eventnet_views(run)
    total = EVENT_BEFORE + EVENT_AFTER

    # ---- the scan, and EventNet's window on it
    panel = ScanPanel(st, run, 40, 140, 300, stacked=True)
    panel.mark(run.alarm, ALARM)
    notes = panel.row(last + 1) + 32                                 # this part of the panel stays empty
    panel.note(notes, f"alarm: line {run.alarm}", ALARM, ink=ALARM_TEXT)
    st.record = before = []
    panel.band(first, run.alarm - 1, fill=EVENT_MID, alpha=0.55, z=3.5)
    panel.band(first, run.alarm - 1, edge=EVENT, width=1.5, z=5)
    st.rect(panel.x + 8, notes + 13, 22, 12, fill=EVENT_MID, edge=EVENT, width=1.2, z=7)
    st.text(panel.x + 37, notes + 24, f"{EVENT_BEFORE} lines before it", 16, "semibold", z=7)
    st.record = after = []
    grown = [panel.band(run.alarm, run.alarm, fill=EVENT_DARK, alpha=0.55, z=3.5),
             panel.band(run.alarm, run.alarm, edge=EVENT_DARK, width=1.5, z=5)]
    st.rect(panel.x + 8, notes + 37, 22, 12, fill=EVENT_DARK, z=7)
    st.text(panel.x + 37, notes + 48, f"{EVENT_AFTER} lines from it on", 16, "semibold", z=7)
    st.record = None
    show(before + after, False)
    st.text(40, 540, "Lines from the alarm on", 16, color=MUTED)
    count = st.text(340, 540, "", 16, "semibold", ha="right")
    st.rect(40, 550, 300, 8, fill=EMPTY, z=3)
    progress = st.rect(40, 550, 1, 8, fill=EVENT_DARK, z=4)
    wedge = st.poly([(0, 0)] * 4, fill=EVENT, alpha=0.13, z=5)
    wedge_edges = [st.line([], [], EVENT, 1.0, z=6) for _ in range(2)]

    # ---- row 1: the six pictures EventNet reads
    pair(st, 384, 126, "CNN 2 · EventNet", f"reads {total} lines around the alarm, as six pictures", 24, EVENT_TEXT,
         INK, 19, gap=10)
    vx, vy, vw, vh, pitch = 384, 150, 128, 56, 144                    # a picture is 4 lines by 8 columns per pixel
    views = []
    same = {"pixel size": f": {run.pixel:g} nm", "line exists": ": yes"}     # two pictures are one value all over
    for k, name in enumerate(VIEWS):
        x = vx + pitch * k
        small = shrink(inputs[k], vw, vh)
        low, high = np.percentile(small, [1, 99])
        flat = high - low < 1e-6
        picture = np.full((vh, vw), 150, dtype=np.uint8) if flat else gray(small, (low, high))
        name += same.get(name, "") if flat else ""
        buffer = np.empty((vh, vw, 3), dtype=np.uint8)
        buffer[:] = panel.empty
        views.append((picture, buffer, st.image(buffer, x, vy, vw, vh, z=2)))
        st.rect(x, vy, vw, vh, edge=WIRE, width=1.5, z=3)
        st.line([x - 7, x - 1], [vy + EVENT_BEFORE * vh / total] * 2, ALARM, 2.0, z=6, cap="butt")
        st.text(x + vw / 2, vy + vh + 20, name, 14, color=MUTED, ha="center")
    right, by = vx + 5 * pitch + vw, 290
    feed = [st.line(*route((vx, 232), (vx, 238), (right, 238), (right, 232), radius=4), IDLE, 2.0, z=4),
            *st.arrow(vx + vw / 2, 238, vx + vw / 2, by - 10, IDLE, 2.0)]

    # ---- row 2: the convolutions
    pair(st, 470, 268, "5 convolutions", "each layer keeps a coarser picture of a wider area", 17, EVENT_TEXT, MUTED, 15)
    tones = shades(EVENT_RAMP)
    blocks, faces, links = [], [], []
    for k, (channels, layer) in enumerate(layers):
        x = vx + pitch * k
        blocks.append(Block(st, x, by, vw, vh, (2, 2, 3, 4, 4)[k], EVENT, EVENT_FILL, EVENT_MID))
        if k:
            links.append(st.line([x - 6, x - 1], [by + vh / 2] * 2, IDLE, 2.0, z=4, cap="butt"))
        rows, columns = layer.shape
        st.text(x + vw / 2 + 4, by + vh + 22, f"{channels} maps · {rows} × {columns}", 14, color=MUTED, ha="center")
        face = (shrink(layer, vw, vh) if columns >= vw else
                np.repeat(np.repeat(layer, vh // rows, axis=0), vw // columns, axis=1))
        faces.append(levels(face, np.percentile(layer, 99.5)))
    end = vx + 4 * pitch + vw + 9
    back = [st.line(*route((end + 3, by + 24), (end + 28, by + 24), (end + 28, 388), (vx + vw / 2, 388),
                           (vx + vw / 2, 424)), IDLE, 2.0, z=4),
            *st.arrow(vx + vw / 2, 424, vx + vw / 2, 438, IDLE, 2.0)]

    # ---- row 3: pooling, the dense layers and the answer
    pair(st, 470, 418, "Pooling and 2 dense layers", "give each damage type a score", 17, EVENT_TEXT, MUTED, 15)
    top = 440
    pool_face = st.image(blank(vh, vw), vx, top, vw, vh, z=4)
    st.rect(vx, top, vw, vh, edge=EVENT, width=1.5, z=5)
    st.line([vx - 7, vx - 1], [top + EVENT_BEFORE * vh / total] * 2, ALARM, 2.0, z=6, cap="butt")
    st.text(vx + vw / 2, top + vh + 20, "Max + mean pooling", 14, "semibold", ha="center")
    st.text(vx + vw / 2, top + vh + 38, f"{pooled.shape[0]} × {pooled.shape[1]} numbers", 14, color=MUTED, ha="center")
    half = pooled.shape[1] // 2                                       # per line step: 64 maxima, then 64 means
    pool_levels = np.concatenate([levels(pooled[:, :half], np.percentile(pooled[:, :half], 99.5)),
                                  levels(pooled[:, half:], np.percentile(pooled[:, half:], 99.5))], axis=1)
    pool_levels = np.repeat(np.repeat(pool_levels, vh // pooled.shape[0], axis=0), vw // pooled.shape[1], axis=1)
    cell, grid_x, grid_y = 9, 568, 432
    units = hidden.reshape(8, -1)
    grid_w, grid_h = units.shape[1] * cell, units.shape[0] * cell
    dense_face = st.image(blank(grid_h, grid_w), grid_x, grid_y, grid_w, grid_h, z=4)
    st.rect(grid_x, grid_y, grid_w, grid_h, edge=EVENT, width=1.5, z=5)
    st.text(grid_x + grid_w / 2, grid_y + grid_h + 20, "Dense layer", 14, "semibold", ha="center")
    st.text(grid_x + grid_w / 2, grid_y + grid_h + 38, f"{hidden.size} units", 14, color=MUTED, ha="center")
    dense_levels = np.repeat(np.repeat(levels(units, hidden.max()), cell, axis=0), cell, axis=1)
    to_dense = st.arrow(vx + vw + 8, top + vh / 2, grid_x - 8, top + vh / 2, IDLE, 2.0)
    to_bars = st.arrow(grid_x + grid_w + 8, top + vh / 2, 736, top + vh / 2, IDLE, 2.0)
    bars_x, bar_w = 896, 240
    names, bars, values = [], [], []
    for i, name in enumerate(TYPES):
        y = 426 + 32 * i
        names.append(st.text(bars_x - 12, y + 17, name, 17, "semibold", ha="right"))
        st.rect(bars_x, y, bar_w, 22, fill=EMPTY, z=3)
        bars.append(st.rect(bars_x, y, 1, 22, fill=TIP, z=4))
        values.append(st.text(bars_x + 8, y + 17, "", 17, "semibold"))
    chip = st.rect(bars_x, 563, 12, 12, fill=TIP, z=4)
    source = st.text(bars_x + 20, 574, "", 15, color=MUTED)
    truth = st.text(bars_x, 606, "", 16, "semibold")

    def report(shares, color, who):
        """The four bars: whose answer they show, and the answer."""
        for bar, value, share in zip(bars, values, shares):
            bar.set(width=max(bar_w * share, 1), facecolor=color)
            value.set(text=f"{100 * share:.0f}%", x=bars_x + bar_w * share + 8)
        chip.set_facecolor(color)
        source.set_text(who)

    def scan(y):
        """Line y is in: the image, the wait for EventNet, and TipNet's own guess of the type."""
        panel.show(y, front=False)
        since = y - run.alarm + 1
        count.set_text(f"{since} of {EVENT_AFTER}")
        progress.set_width(300 * since / EVENT_AFTER)
        guess = run.types[min(y, last - 1)]                            # on the window's last line EventNet takes over
        report(guess, TIP, "TipNet’s own guess, averaged since the alarm")

    def reach(y):
        """EventNet's window as far as line y: on the image and in the six pictures."""
        for patch in grown:
            panel.place(patch, run.alarm, y)
        rows = (y - first + 1) * vh // total
        for picture, buffer, shown in views:
            buffer[:rows] = picture[:rows, :, None]
            shown.set_data(buffer)
        edge, high, low = panel.x + panel.size, panel.row(first), panel.row(y + 1)
        wedge.set_xy([(edge, high), (vx, vy), (vx, vy + rows), (edge, low)])
        wedge_edges[0].set_data([edge, vx], [high, vy])
        wedge_edges[1].set_data([edge, vx], [low, vy + rows])

    def light(*parts):
        """These wires carry data now."""
        for part in parts:
            part.set(color=EVENT)
            if isinstance(part, matplotlib.lines.Line2D):
                part.set_linewidth(3.0 * PT)

    def glow(which=None):
        for k, block in enumerate(blocks):
            block.glow(k == which)

    # the film
    scan(run.alarm)
    caption.set("The alarm says that the tip changed,", "but not what happened to it.")
    st.snap(2600)
    show(before)
    reach(run.alarm - 1)
    caption.set("A second network, EventNet, names the damage.",
                f"It reads {total} lines: the {EVENT_BEFORE} before the alarm …")
    st.snap(2800)
    show(after)
    unsure = run.types[last - 1].max() < 0.5
    caption.set(f"… and {EVENT_AFTER} from the alarm on.",
                f"It waits {(EVENT_AFTER - 1) * run.seconds_per_line:.0f} seconds for them. "
                + ("Meanwhile TipNet’s own guess stays unsure." if unsure else "Meanwhile TipNet gives its own guess."))
    for y in range(run.alarm, last + 1):
        if (y - run.alarm) % 4 == 3 or y == last:
            scan(y)
            reach(y)
            st.snap(110)
    caption.set(f"Line {last}: the window is complete.", "EventNet runs once, on all six pictures.")
    light(*feed)
    st.snap(2000)
    caption.set("Five convolutions:", "each layer looks at a wider area and keeps a coarser picture.")
    for k, block in enumerate(blocks):
        block.face.set_data(tones[faces[k]])
        glow(k)
        if k:
            light(links[k - 1])
        st.snap(560)
    glow()
    caption.set("Pooling keeps the order of the lines:",
                f"{EVENT_BEFORE * pooled.shape[0] // total} steps before the alarm, "
                f"{EVENT_AFTER * pooled.shape[0] // total} after it.")
    light(*back)
    pool_face.set_data(tones[pool_levels])
    st.snap(2200)
    caption.set("Two dense layers", "turn those numbers into a score for each of the four damage types.")
    light(*to_dense)
    dense_face.set_data(tones[dense_levels])
    st.snap(1800)
    light(*to_bars)
    interim, final = run.types[last - 1], run.event_probs
    for f in 1.0 - (1.0 - np.linspace(0.0, 1.0, 9)[1:]) ** 2:          # ease out
        report(interim + (final - interim) * f, EVENT, "EventNet’s answer")
        st.snap(70)
    winner = int(np.argmax(final))
    for i, name in enumerate(names):
        name.set(color=INK if i == winner else MUTED)
        values[i].set(color=INK if i == winner else MUTED)
    kind = CLASS_NAMES[run.true_class].replace("_", " ")
    truth.set_text(f"True type, from the label: {kind}")
    right_type = winner + 1 == run.true_class
    caption.set(f"{TYPES[winner]}, {100 * final[winner]:.0f}%.",
                (f"Correct: that is what happened to this tip at line {run.onset}." if right_type else
                 f"The label says {kind}."), color=EVENT_TEXT)
    st.snap(5000)
    return st


# --- phase 4: estimate the tip and surface -----------------------------------------------

# Phase 4, per scan: the close-up (scan line, columns, screen pixels per image pixel) and, where
# the sample is the same along the slow-scan axis, an earlier line of the same structure that the
# still-sharp tip drew, with the closing captions that compare the result with it.
CLOSE_UPS_4 = {
    # on the lower right edge of the DNA network: the network on the left, bare substrate on the right
    "scan_val_007": {"line": 828, "columns": (800, 1000), "zoom": 2, "healthy": None},
    "scan_val_023": {"line": 880, "columns": (530, 670), "zoom": 3, "healthy": None},
    "scan_val_029": {"line": 517, "columns": (50, 190), "zoom": 3, "healthy": 126, "closing": (
        ("Check:", "before the damage, the sharp tip drew the same trench (dotted, line {healthy}). "
                   "Its upper edges are back in place.", 4400),
        ("A limit:", "the bottom corners of the trench, which the blunt tip never touched, cannot be recovered.", 4000),
        ("Result:", "a tip radius for every line, and a trench {eroded:.0f} nm wide at half depth instead of "
                    "{recorded:.0f} nm (sharp tip: {sharp:.0f} nm).", 5600))},
}
DEFAULT_SCAN = {1: "scan_val_007", 2: "scan_val_007", 3: "scan_val_007", 4: "scan_val_007"}


def radius_fit(run):
    """The search of fit_radius_curve again, to draw some of the curves it tries. Returns the
    guesses it fits, curve(y0, length, radius) -> (radius per line, mean error in nm), the
    number of curves it tries and the (y0, length, radius) it keeps."""
    nominal = NOMINAL_RADIUS_NM
    guess = np.exp(run.out[:, 6].astype(np.float64))
    if run.start > run.context + 5:
        guess = guess * np.clip(nominal / np.median(guess[run.context:run.start]), 0.3, 1.5)
    guess = np.clip(guess, nominal, RADIUS_GRID[-1])
    lines, target = np.arange(run.start, run.n), guess[run.start:]

    def curve(y0, length, radius):
        out = np.full(run.n, nominal)
        out[run.start:] = nominal + (radius - nominal) * np.clip((lines - y0 + 1) / length, 0.0, 1.0)
        return out, float(np.abs(out[run.start:] - target).mean())

    starts = sorted(set(range(run.start, run.alarm + 1, 8)) | {run.alarm, max(run.start, run.alarm - 1)})
    tried = [(curve(y0, length, radius)[1], y0, length, radius)
             for y0 in starts for length in RAMP_LENGTHS for radius in RADIUS_GRID]
    best = min(tried)[1:]
    if not np.allclose(curve(*best)[0], run.radius, atol=1e-4):
        raise RuntimeError("the redone radius fit does not match the detector's")
    return guess, curve, len(tried), best


def surface_stages(run):
    """The pictures on the way to the detector's surface, redone with its own steps: the raw
    heights (both scan directions combined) and the flattened, lightly denoised image that
    is then eroded."""
    from scipy.ndimage import median_filter
    raw = combine_channels(run.trace, run.retrace)
    flat = median_filter(flatten(raw), size=3, mode="nearest")
    if not np.allclose(erode_rows(flat, run.radius, run.pixel), run.surface, atol=1e-4):
        raise RuntimeError("the redone surface does not match the detector's")
    return raw - np.median(raw), flat


def tip_outline(radius, pixel, reach=9):
    """Height of the organizers' tip above its apex along a scan line (nm), at -reach..reach
    pixels, and its radius: the one erode_rows uses for a line with this fitted radius."""
    from simulator.tips import TipState, tip_kernel
    steps = np.geomspace(NOMINAL_RADIUS_NM, 45.0, 24)                 # as in erode_rows: rounded down
    used = float(steps[np.clip(np.searchsorted(steps, radius + 1e-9, side="right") - 1, 0, steps.size - 1)])
    return -tip_kernel(TipState(radius_nm=used, half_angle_deg=15.0), float(pixel), reach)[reach], used


def true_radius(run):
    """The simulated tip's apex radius after the damage (nm), from the label, where the damage is
    simply a rounder apex. Drawn as a check; the detector never sees it."""
    tip = run.entry["label"].get("tip_params", {})
    if run.true_class == 2 and not tip.get("plateau_radius_nm"):
        return float(tip["radius_nm"])
    return None


def phase4(run):
    if run.alarm is None:
        raise SystemExit("phase 4 is written for a scan with an alarm")
    if run.scan_id not in CLOSE_UPS_4:
        raise SystemExit(f"phase 4 has no close-up for {run.scan_id}: add one to CLOSE_UPS_4")
    shot = CLOSE_UPS_4[run.scan_id]
    line, (c0, c1), zoom, healthy = shot["line"], shot["columns"], shot["zoom"], shot["healthy"]
    st = Stage()
    header(st, 4, "Estimate the tip and surface", "After the last line")
    caption = Caption(st)
    raw, flat = surface_stages(run)
    guess, curve, tried, best = radius_fit(run)
    ghosts = run.true_class in (3, 4)                                 # damage that erosion cannot undo
    known = true_radius(run)

    # ---- the image
    panel = ScanPanel(st, run, 40, 140, 400, "Raw heights", raw, tuple(np.percentile(raw, [1, 99.5])))
    limits = tuple(np.percentile(flat, [1, 99.5]))
    flat_picture, final_picture = panel.picture_of(flat, limits), panel.picture_of(run.surface, limits)
    panel.mark(run.alarm, ALARM)
    st.text(panel.x + panel.size + 6, panel.row(run.alarm + 0.5), "alarm", 14, "semibold", ALARM_TEXT, va="center")

    # ---- the tip radius
    pair(st, 520, 126, "Fit the tip radius", "to TipNet’s guess on every line", 22, INK, INK, 17)
    chart = Chart(st, 560, 170, 400, 140, (0, run.n - 1), (0.0, max(20.0, 4.0 * np.ceil(guess.max() / 4.0))))
    chart.yticks(np.arange(0.0, chart.ylim[1], 10.0), size=15)
    chart.xticks(np.arange(0, run.n, 200), size=15)
    st.text(chart.x, 154, "Tip radius (nm)", 16, "bold")
    readout = st.text(chart.x + chart.w, 154, "", 15, color=MUTED, ha="right")
    st.text(chart.x + chart.w, 352, "scan line", 14, color=MUTED, ha="right")
    st.line([chart.x, chart.x + 24], [347, 347], GUESS, 1.5, z=5, cap="butt")
    st.text(chart.x + 31, 352, "TipNet’s guess", 14, color=MUTED)
    st.record = legend = [st.line([chart.x + 150, chart.x + 174], [347, 347], TIP_TEXT, 3.0, z=5, cap="butt")]
    st.text(chart.x + 181, 352, "fitted curve", 14, color=MUTED)
    st.record = None
    show(legend, False)
    mark = chart.px(run.alarm)
    st.line([mark, mark], [chart.y, chart.y + chart.h], ALARM, 1.5, z=3, dash=(6, 4), cap="butt")
    before = mark - chart.x > 60                                      # room for the word left of the line
    st.text(mark - 5 if before else mark + 5, chart.y + 3, "alarm", 14, "semibold", ALARM_TEXT,
            ha="right" if before else "left", va="top")
    guesses = st.line([], [], GUESS, 1.2, z=4)
    trial = st.line([], [], TIP, 2.5, z=6)
    fit = st.line([], [], TIP_TEXT, 3.0, z=7)
    roomy = mark - chart.px(run.context) > 110                        # the long label fits before the curve rises
    sharp = st.text(chart.px(run.context), chart.py(NOMINAL_RADIUS_NM) - 14,
                    f"sharp: {NOMINAL_RADIUS_NM:g} nm" if roomy else f"{NOMINAL_RADIUS_NM:g} nm", 15,
                    "semibold", bbox=LABEL_BOX, visible=False)
    blunt = st.text(chart.x + chart.w + 8, chart.py(best[2]), f"{best[2]:.1f} nm", 16, "bold", va="center",
                    visible=False)

    # ---- the estimated tip: the shape that erode_rows uses, drawn to scale (shown after the fit)
    st.record = estimate = []
    tx, ty, tw, th, per_nm = 1040, 170, 200, 120, 3.0
    st.text(tx, 154, "Estimated tip shape", 16, "bold")
    st.rect(tx, ty, tw, th, fill=PANEL, z=1)
    frame = Rectangle((tx, ty), tw, th, transform=st.ax.transData)
    wide = int(np.ceil(tw / (2 * per_nm) / run.pixel)) + 1            # pixels from the apex to past the panel's edge
    across = np.arange(-wide, wide + 1) * run.pixel                   # nm from the apex
    ax0, ay0 = tx + tw / 2, ty + th - 9                               # the apex on screen

    def cross_section(radius):
        heights = tip_outline(radius, run.pixel, wide)[0]
        return [(ax0 + per_nm * u, ay0 - per_nm * h) for u, h in zip(across, heights)]

    blunt_tip, sharp_tip = cross_section(run.radius[-1]), cross_section(NOMINAL_RADIUS_NM)
    body = st.poly([(blunt_tip[0][0], ty - 900)] + blunt_tip + [(blunt_tip[-1][0], ty - 900)], fill=CARD, edge=INK,
                   width=1.6, z=3)
    needle = st.line(*zip(*sharp_tip), MUTED, 1.6, z=4, dash=(4, 3), cap="butt")
    for artist in (body, needle):
        artist.set_clip_path(frame)
    for v in (-20, 0, 20):
        st.line([ax0 + per_nm * v] * 2, [ty + th, ty + th + 5], AXIS, 1.0, z=2, cap="butt")
        st.text(ax0 + per_nm * v, ty + th + 20, f"{v:g}".replace("-", "−"), 13, color=MUTED, ha="center")
    st.text(ax0 + per_nm * 20 + 14, ty + th + 20, "nm", 13, color=MUTED)
    st.line([tx, tx + 24], [329, 329], MUTED, 1.6, z=5, dash=(4, 3), cap="butt")
    st.text(tx + 31, 334, f"sharp tip, {NOMINAL_RADIUS_NM:g} nm", 14, color=MUTED)
    st.rect(tx + 4, 342, 16, 12, fill=CARD, edge=INK, width=1.4, z=5)
    st.text(tx + 31, 353, f"fitted tip at the end, {run.radius[-1]:.1f} nm", 14, color=MUTED)
    st.record = None
    show(estimate, False)

    # ---- the surface (drawn now, shown later)
    st.record = second = []
    pair(st, 520, 384, "Reconstruct the surface", "flatten the image, then erode it with the fitted tip", 22, INK, INK, 17)
    half = 52 // (2 * zoom)                                           # image lines above and below the profile line
    sx, sw, sh = 560, zoom * (c1 - c0), 2 * half * zoom
    lines = slice(line - half, line + half)
    centre = zoom * (line - lines.start) + zoom / 2                   # the profile line inside a strip
    strips = []
    for i, (name, note, image) in enumerate((("Flattened", "tilt, bow and line offsets removed", flat),
                                             ("Reconstructed", "eroded with the fitted tip", run.surface))):
        y = 398 + 58 * i
        crop = gray(image[lines, c0:c1], limits).repeat(zoom, axis=0).repeat(zoom, axis=1)
        buffer = np.empty((sh, sw, 3), dtype=np.uint8)
        buffer[:] = crop[:, :, None] if i == 0 else panel.empty
        strips.append((crop, buffer, st.image(buffer, sx, y, sw, sh, z=2)))
        st.rect(sx, y, sw, sh, edge=RULE, width=1.5, z=3)
        for x in (sx - 9, sx + sw + 2):
            st.line([x, x + 7], [y + centre] * 2, INK, 1.5, z=4, cap="butt")
        st.text(sx + sw + 20, y + 22, name, 16, "semibold")
        st.text(sx + sw + 20, y + 41, note, 14, color=MUTED)
    recorded, surface = flat[line, c0:c1].astype(np.float64), run.surface[line, c0:c1].astype(np.float64)
    relief, height = recorded.max() - surface.min(), 86
    to_scale = height * run.pixel / zoom                              # nm the chart spans if heights are not stretched
    if 1.15 * relief <= to_scale <= 2.5 * relief:
        ylim = (surface.min() - 1.0, surface.min() - 1.0 + to_scale)
    else:
        low = np.floor(2.0 * surface.min()) / 2.0 - 0.25
        ylim = (low, recorded.max() + 1.2)
    profile = Chart(st, sx, 528, sw, height, (c0 - 0.5, c1 - 0.5), ylim)
    step = 1.0 if ylim[1] - ylim[0] < 6 else 10.0
    profile.yticks([v for v in np.arange(np.ceil(ylim[0] / step) * step, ylim[1], step)
                    if ylim[0] < v < ylim[1] - 0.15 * (ylim[1] - ylim[0])], "{:g} nm", size=14)
    st.text(sx, 634, "0", 14, color=MUTED)
    st.text(sx + sw / 2, 634, f"position along line {line}", 14, color=MUTED, ha="center")
    st.text(sx + sw, 634, f"{(c1 - c0) * run.pixel:.0f} nm", 14, color=MUTED, ha="right")
    columns, floor = profile.px(np.arange(c0, c1)), profile.y + profile.h
    solid = st.poly([(0, 0)] * 3, fill=TIP_FILL, z=3)
    skin = st.line([], [], TIP, 2.0, z=5)
    st.line(columns, profile.py(recorded), MUTED, 1.5, z=4)
    stretch = (profile.h / (ylim[1] - ylim[0])) / (zoom / run.pixel)
    reach = 9 if stretch > 1.5 else int(np.ceil(30.0 / run.pixel))    # a tip drawn to scale is shown wider
    outline, used = tip_outline(run.radius[line], run.pixel, reach)
    offsets = np.arange(-reach, reach + 1)
    window = Rectangle((profile.x, profile.y), profile.w, profile.h, transform=st.ax.transData)
    tip = st.poly([(0, 0)] * 3, fill=CARD, edge=INK, width=1.2, z=6)
    tip.set_clip_path(window)
    lx = sx + sw + 20
    st.line([lx, lx + 24], [545, 545], MUTED, 1.5, z=5, cap="butt")
    st.text(lx + 31, 550, "recorded height (tip apex)", 14, color=MUTED)
    st.rect(lx, 562, 24, 11, fill=TIP_FILL, edge=TIP, width=1.5, z=5)
    st.text(lx + 31, 572, "surface estimate", 14, color=MUTED)
    small = int(np.ceil(22.0 / run.pixel))
    st.poly([(lx + 12 + 0.5 * u * run.pixel, 604 - min(0.5 * h, 15))
             for u, h in zip(np.arange(-small, small + 1), tip_outline(run.radius[line], run.pixel, small)[0])],
            fill=CARD, edge=INK, width=1.2, z=5)
    st.text(lx + 31, 594, f"fitted tip, radius about {used:.0f} nm", 14, color=MUTED)
    st.text(lx + 31, 614, "heights drawn to scale" if abs(stretch - 1.0) < 0.1 else f"heights stretched {stretch:.0f}×",
            14, color=MUTED)
    scale = panel.size / run.m
    box = (panel.x + c0 * scale, panel.row(lines.start), (c1 - c0) * scale, panel.row(lines.stop) - panel.row(lines.start))
    st.rect(*box, edge=ON_IMAGE, width=1.5, z=7)
    st.poly([(box[0] + box[2], box[1]), (sx, 398), (sx, 398 + sh), (box[0] + box[2], box[1] + box[3])], fill=INK,
            alpha=0.07, z=5)
    for y0, y1 in ((box[1], 398), (box[1] + box[3], 398 + sh)):
        st.line([box[0] + box[2], sx], [y0, y1], WIRE, 1.0, z=6)
    st.record = check = []
    if healthy is not None:                     # the same structure, drawn by the sharp tip before the damage
        earlier = flat[healthy, c0:c1].astype(np.float64)
        st.line(columns, profile.py(earlier), INK, 1.8, z=7, dash=(2, 3), cap="butt")
        st.line([lx, lx + 24], [629, 629], INK, 1.8, z=5, dash=(2, 3), cap="butt")
        st.text(lx + 31, 634, f"line {healthy}, drawn by the sharp tip", 14, color=MUTED)
    st.record = None
    show(second + check, False)

    def scan(y):
        """Line y is in, and with it TipNet's guess of the radius."""
        panel.show(y)
        known_lines = np.arange(run.context, y + 1)
        guesses.set_data(chart.px(known_lines), chart.py(guess[known_lines]))

    def slide(column):
        """The tip stands on the recorded line at this column; the surface is known up to there."""
        k = column - c0
        tip.set_xy(list(zip(profile.px(column + offsets), profile.py(recorded[k] + outline))))
        solid.set_xy([(columns[0], floor), *zip(columns[:k + 1], profile.py(surface[:k + 1])), (columns[k], floor)])
        skin.set_data(columns[:k + 1], profile.py(surface[:k + 1]))
        crop, buffer, shown = strips[1]
        buffer[:, :zoom * (k + 1)] = crop[:, :zoom * (k + 1), None]
        shown.set_data(buffer)

    # the film
    begin = run.event_line if run.event_line is not None else run.alarm
    scan(begin)
    caption.set("The scan runs on to its last line.", "On every line, TipNet also guesses the tip radius.")
    st.snap(2600)
    for y in range(begin + 12, run.n - 1, 12):
        scan(y)
        st.snap(60)
    scan(run.n - 1)
    caption.set("Last line.", "This is the only phase that looks at the whole image.")
    st.snap(2400)
    caption.set("The guesses are noisy,",
                f"so the detector tries {tried:,} simple curves: sharp, then growing, then steady.")
    grid, slow = RADIUS_GRID, RAMP_LENGTHS[-1]
    trials = [curve(*t) for t in ((run.start, 1, grid[0]), (run.alarm, 1, grid[20]), (run.start, slow, grid[14]),
                                  (run.alarm, slow, grid[16]), (run.alarm, 1, grid[8]))]
    for radius, miss in sorted(trials, key=lambda t: -t[1]):
        trial.set_data(chart.px(np.arange(run.n)), chart.py(np.minimum(radius, chart.ylim[1])))
        readout.set_text(f"This curve is off by {miss:.1f} nm on average")
        st.snap(800)
    radius, miss = curve(*best)
    trial.set_data([], [])
    fit.set_data(chart.px(np.arange(run.n)), chart.py(radius))
    readout.set_text(f"Best of {tried:,} curves: off by {miss:.1f} nm")
    show(legend + [sharp, blunt])
    y0, length, final = best
    shape = (f"jumps to {final:.1f} nm at line {y0}" if length == 1 else
             f"grows from line {y0} and levels off at {final:.1f} nm at line {y0 + length - 1}")
    caption.set("The closest curve:", f"the tip radius stays at {NOMINAL_RADIUS_NM:g} nm, then {shape}.")
    st.snap(3800)
    show(estimate)
    caption.set("The estimated tip:", "a 15° cone with a rounded apex of the fitted radius. This shape is used to "
                "correct the image.")
    st.snap(3800)
    if known is not None:
        caption.set("Check against the label:", f"the simulated tip really broke to a radius of {known:.1f} nm. "
                    "The detector never sees this number.")
        st.snap(3800)
    if ghosts:
        caption.set("A caution:", f"{'debris' if run.true_class == 4 else 'a second point'} does not simply round "
                    "the tip, so here the radius only measures the blur.")
        st.snap(3800)
    caption.set("Flatten:", "remove the tilt, the bow and the line offsets that the microscope adds.")
    panel.title.set_text("Raw heights → flattened")
    for rows in np.linspace(0, panel.size, 17)[1:].astype(int):
        panel.wipe(flat_picture, rows)
        st.snap(70)
    panel.title.set_text("Flattened")
    st.snap(2200)
    show(second)
    show([tip, solid, skin], False)
    caption.set("Erode:", "slide the fitted tip along every line. The surface can only be where the tip never was.")
    st.snap(2600)
    show([tip, solid, skin])
    for column in range(c0, c1, max(1, (c1 - c0) // 50)):
        slide(column)
        st.snap(60)
    slide(c1 - 1)
    tip.set_visible(False)
    st.snap(2200)
    panel.title.set_text("Flattened → reconstructed")
    for rows in np.linspace(0, panel.size, 9)[1:].astype(int):
        panel.wipe(final_picture, rows)
        st.snap(70)
    panel.title.set_text("Reconstructed surface")
    if healthy is not None:
        level = 0.5 * (earlier.max() + earlier.min())                 # half depth of the structure
        widths = {name: float(np.count_nonzero(p < level) * run.pixel)
                  for name, p in (("recorded", recorded), ("eroded", surface), ("sharp", earlier))}
        print(f"phase 4 check, width below half depth (nm): {widths}", flush=True)
        show(check)
        for lead, text, ms in shot["closing"]:
            caption.set(lead, text.format(healthy=healthy, **widths))
            st.snap(ms)
    else:
        caption.set("Result: a tip radius for every line and a slightly sharper surface.",
                    "Ghost shapes drawn by the debris remain." if run.true_class == 4 else
                    "Ghost copies from the second point remain." if run.true_class == 3 else "")
        st.snap(5200)
    return st


# --- writing the gif ---------------------------------------------------------------------------

def save_gif(st, path):
    """One palette of 255 colours for all frames: the colours of the drawing itself, exact, and
    the most useful others (median cut over every frame). No dithering, so that flat areas stay
    flat and a frame only stores the pixels that changed."""
    count = len(st.frames)
    exact = {tuple(int(round(255 * part)) for part in matplotlib.colors.to_rgb(colour)) for colour in DRAWN}
    exact |= {tuple(int(part) for part in shade) for ramp in (TIP_RAMP, EVENT_RAMP) for shade in shades(ramp)}
    others = 255 - len(exact)
    sample = Image.fromarray(np.concatenate([st.frame(i)[TITLE_STRIP::4, ::4] for i in range(count)]))
    cut = sample.quantize(colors=others, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    palette = np.array(cut.getpalette()[:3 * others] + [part for colour in sorted(exact) for part in colour],
                       dtype=np.int32).reshape(-1, 3)
    # Every pixel gets the nearest palette colour (Pillow's own mapping is too coarse to keep
    # white white). The answer is remembered per colour, so only new colours cost anything.
    entry, known = np.zeros(1 << 24, dtype=np.uint8), np.zeros(1 << 24, dtype=bool)
    frames = []
    for i in range(count):
        rgb = st.frame(i)[TITLE_STRIP:].astype(np.int32)
        codes = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        new = np.unique(codes[~known[codes]])
        for part in np.array_split(new, max(1, new.size // 4096)):
            parts = np.stack([part >> 16, (part >> 8) & 255, part & 255], axis=1)
            entry[part] = ((parts[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        known[new] = True
        frame = Image.frombytes("P", (W, H - TITLE_STRIP), entry[codes].tobytes())
        frame.putpalette(palette.astype(np.uint8).tobytes())
        frames.append(frame)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=st.durations, loop=0, optimize=True,
                   disposal=1)
    return frames


PHASES = {1: ("baseline", phase1), 2: ("detect", phase2), 3: ("classify", phase3), 4: ("reconstruct", phase4)}


def main():
    wanted = [int(a) for a in sys.argv[1:] if a.isdigit()] or sorted(PHASES)
    given = next((a for a in sys.argv[1:] if a.startswith("scan_")), None)
    runs = {}
    for number in wanted:
        scan_id = given or DEFAULT_SCAN[number]
        if scan_id not in runs:
            print(f"streaming {scan_id} through the detector ...", flush=True)
            runs[scan_id] = run = Run(scan_id)
            kind = CLASS_NAMES[run.true_class].replace("_", " ")
            print(f"{kind}, onset line {run.onset}; alarm line {run.alarm} ({run.fired_by})", flush=True)
        run = runs[scan_id]
        name, build = PHASES[number]
        st = build(run)
        out = paths.FIGURES / f"method_phase{number}_{name}_{scan_id.replace('scan_', '')}{'_dark' if DARK else ''}.gif"
        save_gif(st, out)
        seconds = sum(st.durations) / 1000.0
        print(f"saved {out}  ({len(st.frames)} frames, {seconds:.0f} s, {out.stat().st_size / 1e6:.1f} MB)", flush=True)
        st.close()


if __name__ == "__main__":
    main()
