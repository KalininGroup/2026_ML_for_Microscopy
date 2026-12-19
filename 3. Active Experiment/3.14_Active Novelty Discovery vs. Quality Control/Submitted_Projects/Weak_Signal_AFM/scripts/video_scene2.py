"""Scene 2 of the video: one real run of the checked loop, drawn measurement by measurement.

    pip install -r scripts/requirements-video.txt
    python scripts/video_scene2.py results/video/scene2.mp4               # silent, 20 s, 1920 x 1080
    python scripts/video_scene2.py preview.mp4 --audio docs/voiceover-preview.m4a
    python scripts/video_scene2.py frame.png --at 11.5                    # one still picture

Every number on screen comes from the run. We picked this run because it shows each check in the order of the
voice-over and has no mistake in its first 26 measurements; it is an example, not a typical result. Times follow the
audio preview (0 here = 8.5 s there). If the voice is recorded again, change the times in this first block.
"""
import argparse
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import novelty
import threshold_sweep
import video_tools
from sampling import GPModel
from twin import ArrayTwin
from video_tools import FPS, GRID, INK, MUTED, RATE, place

STRATEGY, SEED, LAST, BUDGET = "spread", 114, 26, 50
AUDIO_START = 8.5  # where this scene begins in docs/voiceover-preview.m4a
VOICE_END, LENGTH = 15.86, 20.0  # the orange stars stay from 15.3 to the end, so the cut can come late

MEASURED_AT = {n: 0.5 + 0.16 * (n - 1) for n in range(1, 11)}  # "From ten measurements"
MEASURED_AT.update({11: 6.9, 12: 7.3, 13: 7.7})  # "and compare it with the prediction"
MEASURED_AT.update({14: 8.95})  # "If a reading looks odd"
MEASURED_AT.update({15: 10.55, 16: 11.1})  # "we test nearby points"
MEASURED_AT.update({17: 13.75})  # "we measure the original point again"
MEASURED_AT.update({n: 14.65 + 0.04 * (n - 18) for n in range(18, 24)})
MEASURED_AT.update({24: 14.95, 25: 15.15, 26: 15.3})
FIRST_MAP, SHAPE_AT = 2.5, 5.3  # "a Gaussian process predicts the current"; "We check each curve's shape"
FADE = 0.2
JUDGED_AT = {3: SHAPE_AT, 14: MEASURED_AT[17], 24: MEASURED_AT[26], 25: MEASURED_AT[26], 26: MEASURED_AT[26]}

COLOUR = {"normal": "#ffffff", "artifact": novelty.MARKS["artifact"][1], "novelty": novelty.MARKS["novelty"][1],
          "odd": novelty.MARKS["unconfirmed"][1]}
CHECKS = ("1  Shape", "2  Prediction", "3  Neighbors", "4  Measure again")


class RecordingModel(GPModel):
    """The normal model; it also keeps every prediction it made, with the number of measurements taken by then."""

    def __init__(self, twin, history):
        super().__init__()
        self.twin, self.history = twin, history

    def predict(self, x):
        mean, std = super().predict(x)
        self.history.append((len(self.twin.log), mean, std))
        return mean, std


@lru_cache(None)
def example_run():
    """steps: the first LAST measurements. maps: measurements taken -> the map predicted from them.

    The last map is the one the checks used for measurements 24 to 26; the loop makes its next one only after them.
    """
    image, curves, voltage, _ = threshold_sweep.sample()
    band = (voltage >= 1.0) & (voltage <= 1.25)

    def mean_current(curve):
        return float(np.log10(max(curve[band].mean(), 1e-13)))

    seen = []

    class Twin(novelty.ArtifactTwin):
        def measure(self, row, col):
            seen.append(super().measure(row, col))
            return seen[-1]

    twin, history = Twin(ArrayTwin(image, curves, voltage), rate=0.05, seed=SEED), []
    run = novelty.run_checked(twin, mean_current, STRATEGY, n_seed=10, budget=BUDGET - 10, seed=SEED,
                              make_model=lambda: RecordingModel(twin, history))
    index_of = {(int(r), int(c)): i for i, (r, c) in enumerate(run.coords)}
    steps = []
    for k in range(LAST):
        pixel = (int(run.measured[k][0]), int(run.measured[k][1]))
        before = [(mean, std) for taken, mean, std in history if taken <= k]  # predicted before this measurement
        low = high = np.nan
        if before:
            mean, std = (values[index_of[pixel]] for values in before[-1])
            low, high = mean - 3 * std, mean + 3 * std
        steps.append(SimpleNamespace(pixel=pixel, value=run.values[k], low=low, high=high, role=run.roles[k],
                                     decision=run.decisions[k], reason=run.reasons[k], added=twin.log[k][2], curve=seen[k]))
    rows, cols = run.coords.max(axis=0) - run.coords.min(axis=0) + 1
    maps = {taken: mean.reshape(rows, cols) for taken, mean, _ in history if taken < LAST}
    return SimpleNamespace(steps=steps, maps=maps, image=image, voltage=voltage, origin=tuple(run.coords.min(axis=0)))


def shown(t):
    """How many measurements are on screen at time t."""
    return sum(at <= t for at in MEASURED_AT.values())


def map_at(n):
    return FIRST_MAP if n == 10 else MEASURED_AT[n]


def map_number(run, t):
    """How many measurements the map on screen was predicted from; 0 while there is no map yet."""
    return max((n for n in run.maps if map_at(n) <= t), default=0)


def still_from():
    """After this moment nothing moves."""
    return MEASURED_AT[LAST] + FADE


def mark(run, n, t):
    """What the viewer may already know about measurement n at time t: normal, odd, artifact or novelty."""
    step = run.steps[n - 1]
    if step.decision == "normal" or t >= JUDGED_AT[n]:
        return step.decision
    return "normal" if n <= 10 else "odd"


def panel(t):
    """(active check or None, kind of chart, measurements in it, title, verdict, verdict's mark) at time t."""
    if t < SHAPE_AT:
        n = max(shown(t), 1)
        words = "Our number: the mean current\nin the shaded part" if t < FIRST_MAP else "The model predicts this number\nfor every other place"
        return None, "curve", [n], "One measurement = one curve", words, None
    if t < MEASURED_AT[11]:
        return 0, "curve", [3], "Measurement 3", "Noisy curve: artifact,\nleft out of the map", "artifact"
    if t < MEASURED_AT[14]:
        return 1, "range", list(range(11, shown(t) + 1)), "Measured vs. predicted", "Inside the range:\nnormal", "normal"
    if t < MEASURED_AT[15]:
        return 1, "range", [14], "Measured vs. predicted", "Far outside the range:\nodd", "odd"
    if t < MEASURED_AT[16]:
        return 2, "range", [14, 15], "Ask the neighbors", "", None
    if t < MEASURED_AT[17]:
        return 2, "range", [14, 15, 16], "Ask the neighbors", "The neighbors are normal:\nthey disagree", "odd"
    if t < MEASURED_AT[18]:
        return 3, "range", [14, 17], "Same place, second reading", "It does not repeat:\nartifact", "artifact"
    if t < MEASURED_AT[24]:
        return None, "range", [14, 17], "Same place, second reading", "It does not repeat:\nartifact", "artifact"
    rows = list(range(24, shown(t) + 1))
    if t < MEASURED_AT[26]:
        return 2, "range", rows, "Ask the neighbors", "Far outside the range:\nodd", "odd"
    return 2, "range", rows, "Ask the neighbors", "The neighbors agree:\nnovelty", "novelty"


ROW_NAME = {14: "Odd point", 15: "Neighbor", 16: "Neighbor", 17: "Again", 24: "Odd point", 25: "Neighbor", 26: "Neighbor"}


def draw_mark(ax, x, y, kind, size):
    """One marker; every kind has its own shape, so colour is never the only cue. `size` in points."""
    if kind == "odd":
        ax.plot(x, y, "o", ms=size * 1.15, mfc=COLOUR["odd"], mec="white", mew=2, zorder=6, clip_on=False)
        ax.text(x, y, "?", color="white", fontsize=size * 0.85, fontweight="bold", ha="center", va="center_baseline", zorder=7)
        return
    marker, _ = novelty.MARKS[kind]
    scale = {"normal": 0.8, "artifact": 1.15, "novelty": 1.6}[kind]
    ax.plot(x, y, marker, ms=size * scale, mfc=COLOUR[kind], mec=INK if kind == "normal" else "white", mew=2,
            zorder=6, clip_on=False)


def draw(run, t):
    """The whole picture at time t as a matplotlib figure of 1920 x 1080 pixels."""
    from matplotlib.patches import ConnectionPatch, FancyBboxPatch, Rectangle

    fig, page = video_tools.new_page()
    count = shown(t)
    active, chart, rows, title, verdict, verdict_mark = panel(t)

    # the four checks, across the top
    for i, name in enumerate(CHECKS):
        on = i == active
        page.add_patch(FancyBboxPatch((70 + i * 450, 34), 430, 84, boxstyle="round,pad=0,rounding_size=16",
                                      fc=INK if on else "#eef3f5", ec="none"))
        page.text(70 + i * 450 + 215, 77, name, ha="center", va="center", fontsize=29,
                  color="white" if on else MUTED, fontweight="bold" if on else "normal")

    # left: the map and every measurement so far
    page.text(70, 176, f"Measurement {count} of {BUDGET}" if count else "Overview image", fontsize=31, fontweight="bold", va="center")
    ax = fig.add_axes(place(70, 212, 780, 780))
    top, left = run.origin
    number = map_number(run, t)
    size = next(iter(run.maps.values())).shape
    extent = (left - 0.5, left + size[1] - 0.5, top + size[0] - 0.5, top - 0.5)
    ax.imshow(run.image[top:top + size[0], left:left + size[1]], cmap="gray", extent=extent)
    look = dict(cmap="viridis", vmin=-11.2, vmax=-9.5, extent=extent)
    if number:
        earlier = [n for n in run.maps if n < number]
        blend = min((t - map_at(number)) / (0.8 if number == 10 else FADE), 1.0)
        if earlier:
            ax.imshow(run.maps[max(earlier)], **look)
        shown_map = ax.imshow(run.maps[number], alpha=blend, **look)
        bar_ax = fig.add_axes(place(872, 300, 26, 604))
        shown_map.set_alpha(1.0); bar = fig.colorbar(shown_map, cax=bar_ax); shown_map.set_alpha(blend)
        bar.set_ticks([np.log10(v * 1e-12) for v in (10, 30, 100, 300)], labels=["10", "30", "100", "300"])
        bar.ax.tick_params(labelsize=26, length=0); bar.outline.set_visible(False)
        page.text(872, 248, "Predicted\npA", fontsize=26, va="center", linespacing=1.1)
    ax.set(xticks=[], yticks=[], xlim=extent[:2], ylim=extent[2:])
    focus = [n for n in rows if n > 10 or (active == 0 and n == 3)]
    zoom = [n for n in focus if n in (14, 15, 16, 17, 24, 25, 26)]
    for n in range(1, count + 1):
        row, col = run.steps[n - 1].pixel
        if n == 17 or n in zoom[1:]:  # 17 is the same place as 14; the neighbours are in the close-up
            continue
        if n == count and t - MEASURED_AT[n] < FADE:  # a ring that closes on the newest point
            ax.plot(col, row, "o", ms=22 + 90 * (1 - (t - MEASURED_AT[n]) / FADE), mfc="none", mec="white", mew=3, zorder=5)
        size_now = 24 if n in focus else 10 if run.steps[n - 1].role == "neighbour" else 17
        draw_mark(ax, col, row, mark(run, n, t), size_now)
    if zoom:  # a close-up: the neighbours are the pixels right next to the odd point
        row, col = run.steps[zoom[0] - 1].pixel
        x0, y0 = np.clip(col - 2.5, extent[0], extent[1] - 5), np.clip(row - 1.5, extent[3], extent[2] - 3)
        below = row < 30  # put the close-up where the map has room
        x, y = (190, 660) if below else (300, 560)
        ax.add_patch(Rectangle((x0, y0), 5, 3, fill=False, ec="white", lw=3, zorder=4))
        near = fig.add_axes(place(x, y, 450, 270), zorder=5)
        near.imshow(run.maps[number], **look)
        near.set(xticks=[], yticks=[], xlim=(x0, x0 + 5), ylim=(y0 + 3, y0))
        for side in near.spines.values():
            side.set(color="white", linewidth=4)
        for corner in (0, 1):
            fig.add_artist(ConnectionPatch((corner, 1 if below else 0), (x0 + 5 * corner, y0 + 3 if below else y0),
                                           "axes fraction", "data", axesA=near, axesB=ax, color="white", lw=2, zorder=4))
        for n in [n for n in zoom if n != 17]:
            r, c = run.steps[n - 1].pixel
            draw_mark(near, c, r, mark(run, n, t), 36)

    # right: one chart at a time
    page.text(1080, 176, title, fontsize=31, fontweight="bold", va="center")
    if chart == "curve" and count:
        side = fig.add_axes(place(1190, 230, 650, 520))
        curve = run.steps[rows[0] - 1].curve * 1e12
        kind = mark(run, rows[0], t)
        side.axvspan(1.0, 1.25, color="#e3ecef", lw=0)
        side.plot(run.voltage, curve, color=COLOUR["artifact"] if kind == "artifact" else INK, lw=5)
        side.set(xlim=(0, 1.25), xlabel="Voltage (V)", ylabel="Current (pA)", xticks=[0, 0.5, 1.0])
        side.set_ylim(min(0, curve.min() * 1.1), max(curve.max() * 1.12, 40))
        side.grid(axis="y", color=GRID, lw=1.5); side.spines[["top", "right"]].set_visible(False)
    if chart == "range":
        side = fig.add_axes(place(1290, 230, 560, 440))
        for i, n in enumerate(rows):
            step = run.steps[n - 1]
            low, high, value = (10 ** v * 1e12 for v in (step.low, step.high, step.value))
            side.barh(i, high - low, left=low, height=0.5, color="#c9d8de", lw=0)
            draw_mark(side, value, i, mark(run, n, t), 26)
            side.annotate(ROW_NAME.get(n, f"No. {n}"), (0, i), xycoords=("axes fraction", "data"), xytext=(-12, 0),
                          textcoords="offset points", ha="right", va="center", fontsize=27)
        side.set(xscale="log", xlim=(0.05, 2000), ylim=(2.6, -0.6), yticks=[], xlabel="Mean current (pA)")
        side.set_xticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1000"]); side.minorticks_off()
        side.grid(axis="x", color=GRID, lw=1.5); side.set_axisbelow(True); side.spines[["top", "right", "left"]].set_visible(False)
        page.add_patch(Rectangle((1290, 792), 44, 28, fc="#c9d8de", ec="none"))
        page.text(1350, 806, "expected range", fontsize=26, va="center")
    if verdict:
        if verdict_mark:
            spot = fig.add_axes(place(1080, 868, 110, 110), xlim=(-1, 1), ylim=(-1, 1)); spot.axis("off")
            draw_mark(spot, 0, 0, verdict_mark, 44)
        page.text(1200 if verdict_mark else 1080, 922, verdict, fontsize=33 if verdict_mark else 29, linespacing=1.25,
                  fontweight="bold" if verdict_mark else "normal", va="center")
    page.text(70, 1036, f"Example run, chosen to show each check. First {LAST} of {BUDGET} measurements.", fontsize=26, color=MUTED, va="center")
    return fig


def picture(run, t):
    return video_tools.pixels(draw(run, t))


def moving(run, t):
    """True while something fades or a ring closes, so this frame differs from the one before."""
    starts = list(MEASURED_AT.values()) + [map_at(n) for n in run.maps] + [SHAPE_AT]
    return any(0 <= t - s <= (0.85 if s == FIRST_MAP else FADE) + 1.5 / FPS for s in starts)


def voice(path):
    """This scene's part of a recording."""
    return video_tools.voice(path, AUDIO_START, LENGTH)


def frames(run, length=LENGTH):
    """The scene's pictures, one per frame; a picture is drawn again only while something moves."""
    frame = None
    for k in range(round(length * FPS)):
        if frame is None or moving(run, k / FPS):
            frame = picture(run, k / FPS)
        yield frame


def film(path, audio=None):
    """Write the scene as H.264. With `audio`, add the matching part of that recording (for checking the timing)."""
    video_tools.write_film(path, frames(example_run()), voice(audio) if audio else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path"); parser.add_argument("--audio"); parser.add_argument("--at", type=float)
    args = parser.parse_args()
    if args.at is None:
        film(args.path, args.audio)
    else:
        import matplotlib.image
        matplotlib.image.imsave(args.path, picture(example_run(), args.at))
