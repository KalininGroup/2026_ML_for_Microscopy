"""Live demo: stream one scan line by line and watch the alarm fire.

Used by notebooks/demo.ipynb and scripts/make_demo_gif.py.

    for step in stream(entry):          # one dict per scan line, in scan order
        view.add(step)

stream() uses the organizers' gated streamer: line y+1 is only decrypted after the
detector has handed in its answer for line y, so nothing here can look ahead. The true
onset (from the label) is only drawn; the detector never receives it.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

from . import paths
from .detectors import CombinedDetector
from .io import CLASS_NAMES, public_entry
from evaluation.row_container import open_rows  # organizers' streamer

SPIKE, NETWORK = "#f47230", "#00b894"            # same colours as the Phase 3 figures
ONSET, ALARM = "#257de0", "#ec4647"
INK, INK2, GRID, EMPTY = "#191919", "#666666", "#e4e4e4", "#f3f3f3"
FLOOR = -6.0                                      # the evidence axis is clipped here
ALARM_NAMES = {"spike": "spike alarm (sudden jump)", "network": "network (blurred look)"}
TYPE_LABELS = [name.replace("_", " ") for name in CLASS_NAMES[1:]]


def stream(entry, factory=CombinedDetector):
    """Yield one dict per scan line: y, trace, p_deg, class_probs, detector, seconds."""
    path = paths.CHALLENGE / "data" / "gated" / entry["split"] / entry["file"]
    with open_rows(path, public_entry(entry)) as rows:
        detector = factory(dict(rows.info))
        for _ in range(entry["n_lines"]):
            y, trace, retrace = rows.next_line()
            started = time.perf_counter()
            answer = detector.step(y, trace, retrace)
            seconds = time.perf_counter() - started
            p_deg, probs = rows.submit(y, answer)          # unlocks the next line
            yield {"y": y, "trace": np.array(trace), "p_deg": float(p_deg),
                   "class_probs": np.array(probs), "detector": detector, "seconds": seconds}


class LiveView:
    """The picture that grows while the scan comes in.

    Left: the image so far. Top right: the two evidences the detector keeps per line and
    the alarm threshold. Bottom right: the damage type, once the alarm has fired.
    """

    def __init__(self, entry, tau, show_truth=True, figsize=(11, 5.6), dpi=None):
        self.entry, self.tau = entry, float(tau)
        self.threshold = float(np.log(tau / (1.0 - tau)))   # p_deg = sigmoid(evidence)
        self.n, self.m = entry["n_lines"], entry["n_columns"]
        label = entry.get("label", {}) if show_truth else {}
        self.onset = int(label.get("onset_line", -1))
        self.true_class = label.get("degradation_class")
        self.image = np.full((self.n, self.m), np.nan, dtype=np.float32)
        self.evidence = np.full((self.n, 2), np.nan)
        self.y, self.alarm, self.fired_by, self.type_probs = -1, None, None, None
        self.first_possible = None
        self.seconds = []

        self.fig = plt.figure(figsize=figsize, dpi=dpi)
        grid = self.fig.add_gridspec(2, 2, width_ratios=[1, 1.3], height_ratios=[1.7, 1],
                                     left=0.06, right=0.98, top=0.81, bottom=0.09, wspace=0.36, hspace=0.5)
        self.ax_image = self.fig.add_subplot(grid[:, 0])
        self.ax_evidence = self.fig.add_subplot(grid[0, 1])
        self.ax_type = self.fig.add_subplot(grid[1, 1])
        self.title = self.fig.text(0.06, 0.955, "", fontsize=13, color=INK, va="center")
        self.subtitle = self.fig.text(0.06, 0.905, "", fontsize=10, color=INK2, va="center")

        cmap = plt.get_cmap("gray").copy()
        cmap.set_bad(EMPTY)
        ax = self.ax_image
        self.picture = ax.imshow(self.image, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        self.onset_image = ax.axhline(0, color=ONSET, lw=1.5, visible=False)
        self.alarm_image = ax.axhline(0, color=ALARM, lw=1.5, ls=(0, (4, 3)), visible=False)
        box = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
        self.onset_text = ax.text(8, 0, "", color=ONSET, fontsize=9, va="bottom", bbox=box, visible=False)
        self.alarm_text = ax.text(self.m - 8, 0, "", color=ALARM, fontsize=9, va="top", ha="right", bbox=box,
                                  visible=False)
        ax.set_ylabel("scan line", color=INK2)
        ax.set_title(f"image so far  ({entry['scan_id']}, {entry['pixel_size_nm']:g} nm per pixel)",
                     loc="left", fontsize=10, color=INK)
        ax.tick_params(colors=INK2, length=0, labelbottom=False)

        ax = self.ax_evidence
        lines = np.arange(self.n)
        self.network_line, = ax.plot(lines, self.evidence[:, 1], color=NETWORK, lw=2, label="network evidence")
        self.spike_line, = ax.plot(lines, self.evidence[:, 0], color=SPIKE, lw=1.2, label="spike evidence")
        ax.axhline(self.threshold, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(8, self.threshold + 0.2, "alarm threshold", color=INK2, fontsize=9, ha="left", va="bottom")
        self.alarm_dot, = ax.plot([], [], "o", ms=9, mec="white", mew=2, zorder=5)
        self.onset_evidence = ax.axvline(0, color=ONSET, lw=1.5, visible=False)
        self.alarm_evidence = ax.axvline(0, color=ALARM, lw=1.5, ls=(0, (4, 3)), visible=False)
        ax.set_xlim(0, self.n - 1)
        ax.set_ylim(FLOOR, 4.0)
        ax.set_xlabel("scan line", color=INK2)
        ax.set_title("evidence of damage", loc="left", fontsize=10, color=INK)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right", bbox_to_anchor=(1.0, 0.99), ncol=2,
                  borderaxespad=0, handlelength=1.6, columnspacing=1.2)
        ax.grid(axis="y", color=GRID, lw=0.8)

        ax = self.ax_type
        self.bars = ax.barh(np.arange(4), np.zeros(4), color=INK2, height=0.62)
        self.bar_texts = [ax.text(0, i, "", color=INK, fontsize=9, va="center") for i in range(4)]
        self.type_note = ax.text(0.5, 1.5, "no alarm so far", color=INK2, fontsize=10, ha="center", va="center")
        ax.set_yticks(np.arange(4), TYPE_LABELS)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
        ax.set_title("damage type", loc="left", fontsize=10, color=INK)
        for ax in (self.ax_evidence, self.ax_type):
            ax.tick_params(colors=INK2, length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
        self.handle = None

    # ---- data in -----------------------------------------------------------------
    def add(self, step):
        """Take in one scan line. Returns True on the line where the alarm fires."""
        y, detector = step["y"], step["detector"]
        self.y = y
        self.first_possible = detector.start
        self.image[y] = step["trace"] - np.median(step["trace"])
        self.evidence[y] = np.clip(detector.explain[-1], FLOOR, None)
        self.seconds.append(step["seconds"])
        fired = self.alarm is None and step["p_deg"] >= self.tau
        if fired:
            self.alarm = y
            self.fired_by = detector.fired_by[0] if detector.fired_by else None
        if self.alarm is not None:
            damaged = step["class_probs"][1:]
            self.type_probs = damaged / damaged.sum()
        return fired

    # ---- drawing -----------------------------------------------------------------
    def status(self):
        y = self.y
        if self.alarm is not None:
            best = TYPE_LABELS[int(np.argmax(self.type_probs))]
            title = f"ALARM at line {self.alarm}  ·  raised by the {ALARM_NAMES.get(self.fired_by, 'detector')}"
            note = f"line {y + 1} of {self.n}  ·  damage type: {best}"
            if self.onset >= 0:
                delay = self.alarm - self.onset
                note += (f"  ·  true onset was line {self.onset}: caught {delay} line{'s' if delay != 1 else ''} later"
                         if delay >= 0 else f"  ·  true onset is line {self.onset}: this alarm is {-delay} lines early")
            elif self.true_class == 0:
                note += "  ·  this scan is clean: false alarm"
            return title, note
        if y < (self.first_possible or 0):
            return (f"Line {y + 1} of {self.n}  ·  getting to know this scan",
                    "damage cannot start in the first 10% of a scan, so these lines show what a healthy tip sees here")
        note = "watching every new line with two alarms"
        if 0 <= self.onset <= y:
            note = f"true onset was line {self.onset}: not caught so far ({y - self.onset} lines)"
        elif y == self.n - 1 and self.true_class == 0:
            note = "scan finished without an alarm, and the scan is indeed clean"
        return f"Line {y + 1} of {self.n}  ·  tip looks healthy", note

    def draw(self):
        y = self.y
        seen = self.image[: y + 1]
        low, high = np.percentile(seen, [1, 99.5])
        self.picture.set_data(self.image)
        self.picture.set_clim(low, max(high, low + 1e-6))
        self.spike_line.set_ydata(self.evidence[:, 0])
        self.network_line.set_ydata(self.evidence[:, 1])
        top = np.nanmax(self.evidence[: y + 1])
        self.ax_evidence.set_ylim(FLOOR, max(4.0, float(top) + 1.5))
        if 0 <= self.onset <= y:
            for artist in (self.onset_image, self.onset_evidence):
                artist.set_visible(True)
            self.onset_image.set_ydata([self.onset, self.onset])
            self.onset_evidence.set_xdata([self.onset, self.onset])
            self.onset_text.set(visible=True, y=self.onset - 8, text=f"true onset: line {self.onset}")
        if self.alarm is not None:
            for artist in (self.alarm_image, self.alarm_evidence):
                artist.set_visible(True)
            self.alarm_image.set_ydata([self.alarm, self.alarm])
            self.alarm_evidence.set_xdata([self.alarm, self.alarm])
            self.alarm_text.set(visible=True, y=self.alarm + 8, text=f"alarm: line {self.alarm}")
            which = 0 if self.fired_by == "spike" else 1
            self.alarm_dot.set_data([self.alarm], [self.evidence[self.alarm, which]])
            self.alarm_dot.set_color(SPIKE if which == 0 else NETWORK)
            self.type_note.set_visible(False)
            for bar, text, value in zip(self.bars, self.bar_texts, self.type_probs):
                bar.set_width(float(value))
                text.set(x=min(float(value) + 0.015, 0.9), text=f"{100 * value:.0f}%")
        title, note = self.status()
        self.title.set_text(title)
        self.title.set_color(ALARM if self.alarm is not None else INK)
        self.subtitle.set_text(note)

    def show(self):
        """Draw, and in a notebook replace the previous picture in place."""
        from IPython.display import display
        self.draw()
        if self.handle is None:
            self.handle = display(self.fig, display_id=True)
        else:
            self.handle.update(self.fig)

    def close(self):
        plt.close(self.fig)

    def verdict(self):
        """One-paragraph result of the finished scan, in plain words."""
        ms = 1000 * float(np.mean(self.seconds))
        speed = f"The detector needed {ms:.1f} ms per line on average."
        if self.alarm is None:
            what = "No alarm." + (" Correct: the scan is clean." if self.true_class == 0 else
                                  f" Missed: the tip changed at line {self.onset}." if self.onset >= 0 else "")
            return f"{what} {speed}"
        kind = TYPE_LABELS[int(np.argmax(self.type_probs))]
        what = f"Alarm at line {self.alarm}, raised by the {ALARM_NAMES.get(self.fired_by, 'detector')}."
        if self.onset >= 0:
            delay = self.alarm - self.onset
            what += (f" The tip really changed at line {self.onset}, so the alarm came {delay} line(s) after it."
                     if delay >= 0 else f" The tip only changed at line {self.onset}: the alarm was {-delay} lines early.")
            what += (f" Named type: {kind}; true type: {CLASS_NAMES[self.true_class].replace('_', ' ')}.")
        elif self.true_class == 0:
            what += " False alarm: the scan is clean."
        return f"{what} {speed}"


def run_live(entry, tau, every=16, show_truth=True):
    """Stream one scan in a notebook, redrawing every `every` lines and when the alarm fires."""
    view = LiveView(entry, tau, show_truth=show_truth)
    detector = None
    for step in stream(entry):
        fired = view.add(step)
        detector = step["detector"]
        if fired or step["y"] % every == every - 1 or step["y"] == view.n - 1:
            view.show()
    view.close()
    print(view.verdict())
    return view, detector


def plot_radius(entry, detector, view):
    """After the scan: our tip radius per line, next to the true one where the label has it."""
    from .evaluation import true_radius
    radius = detector.finalize()["tip_radius_per_line"]
    truth = true_radius(entry) if "label" in entry else None
    fig, ax = plt.subplots(figsize=(8, 3.2))
    lines = np.arange(radius.size)
    if truth is not None:
        ax.plot(lines, truth, color=ONSET, lw=2, label="true tip radius (from the label)")
    ax.plot(lines, radius, color=ALARM, lw=2, ls=(0, (4, 3)), label="our estimate")
    ax.set_xlim(0, radius.size - 1)
    ax.set_ylim(0, max(float(radius.max()), float(truth.max()) if truth is not None else 0.0) * 1.15 + 1)
    ax.set_xlabel("scan line", color=INK2)
    ax.set_ylabel("tip radius (nm)", color=INK2)
    ax.set_title("tip radius per line, estimated after the scan", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=INK2, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.tight_layout()
    return fig
