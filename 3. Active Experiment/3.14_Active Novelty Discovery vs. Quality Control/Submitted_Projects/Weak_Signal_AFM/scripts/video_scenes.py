"""The title card, scenes 1 and 3 to 7, the AI agent and the closing card of the video. Scene 2 is in video_scene2.py.

    pip install -r scripts/requirements-video.txt
    python scripts/video_scenes.py results/video                          # one silent film per scene, 1920 x 1080
    python scripts/video_scenes.py results/video --only scene5
    python scripts/video_scenes.py preview.mp4 --joined --audio docs/voiceover-preview.m4a
    python scripts/video_scenes.py frame.png --at 64                      # one still picture, at 64 s of the voice

Every number on screen is read from results/*.csv or comes from a replay; the two that no file holds are in
WITHOUT_REPEAT and the README. All times are seconds of docs/voiceover-preview.m4a. If the voice is recorded again,
change the times in SCENES at the end of this file. The agent scene was added later and has its own recording: its times
count from its own start, and --joined leaves it out.
"""
import argparse
import csv
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import agent_microscope
import agent_report
import novelty
import regions_and_new_kinds
import transfer
import transfer_benchmark
import video_scene2
import video_tools
from twin import ArrayTwin, MexpsimuTwin
from video_tools import FPS, GRID, INK, MUTED, PAPER, place

TAIL = 2.0  # seconds the last picture stays after the cut, so that the cut can be moved
LINK = "github.com/en-shuo-zhang/mic-hackathon-3"
WITHOUT_REPEAT = {"thrown_before": 180, "caught_before": 1041}  # the same 400 scans without "measure again" (README)
PALE, MIDDLE = "#c9d8de", "#8199a6"  # bars that are not the point; bars we compare with
RED = novelty.MARKS["artifact"][1]
AGENT_SCAN = 28  # healthy tip, six artifacts; in 11 of the 12 scans like this the agent threw away exactly the artifacts
MAP = dict(cmap="viridis", vmin=-12, vmax=-9.8)  # log10 of the current in A, as in results/summary-maps.png


# ---------------------------------------------------------------------------------------------------- the numbers

def rows_of(name):
    with (ROOT / "results" / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@lru_cache(None)
def numbers():
    """Every result shown in the video, counted again from the files in results/."""
    total = lambda rows, *keys: sum(int(row[key]) for row in rows for key in keys)
    sweep = [row for row in rows_of("threshold.csv") if int(row["seed"]) >= 100]
    at = {z: [row for row in sweep if float(row["z"]) == z] for z in (2.0, 2.5, 3.0, 3.5, 4.0)}
    added = total(at[3.0], "injected")
    scans = lambda name, question, method: [row for row in rows_of(name) if (row["question"], row["method"]) == (question, method)
                                            and 100 <= int(row["seed"]) < 200]
    weak = scans("robustness.csv", "weak readings", "four checks")
    earlier = scans("robustness.csv", "four kinds", "surprise rule, 1.96")  # Ahmed et al.; our limit of 3 catches a little less
    other = scans("regions-and-new-kinds.csv", "new kinds", "four checks")
    step = [row for row in rows_of("step.csv") if row["sample"] == "recording"]
    pick = lambda gain, method: [row for row in step if float(row["gain"]) == gain and row["method"] == method]
    pto = {method: [row for row in rows_of("transfer.csv") if row["dataset"] in transfer_benchmark.PTO and row["method"] == method]
           for method in ("original", "cyclic")}
    agent, rules = (agent_report.pick(rows_of("agent.csv"), who, agent_report.NEW) for who in agent_report.NAMES)
    return {
        "caught": total(at[3.0], "caught"), "added": added, "thrown": total(at[3.0], "false_alarms"),
        "normal": 50 * len(at[3.0]) - added, **WITHOUT_REPEAT,
        "normal_shape_caught": total(weak, "caught"), "normal_shape_added": total(weak, "injected"),
        "earlier_caught": total(earlier, "caught"), "earlier_added": total(earlier, "injected"),
        "other_caught": total(other, "caught"), "other_added": total(other, "injected"),
        "confirmed": {z: total(rows, "confirmed_given", "confirmed_conducting", "confirmed_insulating") for z, rows in at.items()},
        "elsewhere": {z: total(rows, "novel_outside") for z, rows in at.items()},
        "error": {(gain, method): float(np.mean([float(row["relative_rmse"]) for row in pick(gain, method)]))
                  for gain in (0.7, 0.1) for method in ("local", "adaptive")},
        "scans": len(pick(0.7, "adaptive")),
        "warned": sum(bool(row["signal"]) and not row["stop"] for row in pick(0.7, "adaptive")),
        "stopped": sum(bool(row["stop"]) for row in pick(0.1, "adaptive")),
        "pto_before": total(pto["original"], "clean_reject"), "pto_after": total(pto["cyclic"], "clean_reject"),
        "pto_normal": total(pto["cyclic"], "measurements") - total(pto["cyclic"], "injected"),
        "agent_caught": total(agent, "other_caught"), "agent_added": total(agent, "other"), "agent_scans": len(agent),
        "rules_caught": total(rules, "other_caught"), "rules_added": total(rules, "other"),
    }


@lru_cache(None)
def afm():
    """(image, curves with our two added regions, voltage, the part of the voltage we average over)."""
    image, curves, voltage = transfer_benchmark.data(transfer_benchmark.CAFM)
    return image, curves, voltage, (voltage >= 1.0) & (voltage <= 1.25)


def log_current(curve):
    return float(np.log10(max(curve[afm()[3]].mean(), 1e-13)))


@lru_cache(None)
def low_curves():
    """A typical place, the middle of the insulating region, and the typical place read with a tip at 10%. In pA."""
    _, curves, _, band = afm()
    current = curves[..., band].mean(axis=-1)
    typical = curves[np.unravel_index(np.argmin(np.abs(current - np.median(current))), current.shape)]
    return {"typical": typical * 1e12, "insulating": curves[12, 18] * 1e12, "weak": typical * 0.1 * 1e12}


def low_currents():
    return {name: float(curve[afm()[3]].mean()) for name, curve in low_curves().items()}


@lru_cache(None)
def weak_tip():
    """The replay of results/summary-maps.png: the tip drops to 10% at measurement 15. (four checks, with visits, guard)"""
    image, curves, voltage, _ = afm()

    def replay(guard):
        tip = transfer.TipReplay(ArrayTwin(image, curves, voltage), onset=15, gain=0.1, seed=0, jitter=0.05)
        return novelty.run_checked(tip, log_current, "spread", seed=0, guard=guard)

    guard = transfer.ReferenceGuard(interval=8)
    return replay(None), replay(guard), guard


def site_readings():
    """[(pixel, first log current, log current at the visit)] for the two sites."""
    _, run, guard = weak_tip()
    pixels = [tuple(int(v) for v in p) for p in run.measured]
    visits = {pixels[k]: run.values[k] for k, role in enumerate(run.roles) if role == "reference"}
    return [(pixels[k], run.values[k], visits[pixels[k]]) for k in guard.references]


@lru_cache(None)
def cycles():
    """(voltage, curve, points per cycle): a PTO curve the old shape check threw away, though its three cycles repeat well."""
    _, curves, voltage = transfer_benchmark.data(transfer_benchmark.PTO[2])
    period = next(p for p in range(2, len(voltage) // 3 + 1) if len(voltage) % p == 0 and np.allclose(voltage[:-p], voltage[p:]))
    flat = curves.reshape(-1, curves.shape[-1])
    span = np.subtract(*np.percentile(flat, [95, 5], axis=1))
    folded = flat.reshape(len(flat), -1, period)
    spread = np.abs(folded - np.median(folded, axis=1, keepdims=True)).max(axis=(1, 2)) / np.maximum(span, 1e-30)
    for k in np.argsort(np.where(span >= np.median(span), spread, np.inf)):
        if novelty.check_shape(flat[k]) is not None:
            return voltage, flat[k], period


@lru_cache(None)
def agent_scan():
    """(log current of the sample, its edges, sites, the agent's mark of each reading, the artifact added to it or None)."""
    scan = agent_microscope.Scan(AGENT_SCAN)
    (top, left), (bottom, right) = scan.coords.min(axis=0), scan.coords.max(axis=0)
    spectra = scan.twin.full_spectra_for_scoring()
    image = np.array([[scan.prop(spectra[r, c]) for c in range(left, right + 1)] for r in range(top, bottom + 1)])
    marks = [scan.label(k) for k in range(len(scan.values))]
    return image, (left - 0.5, right + 0.5, bottom + 0.5, top - 0.5), scan.state["sites"], marks, [kind for *_, kind in scan.twin.log]


# ---------------------------------------------------------------------------------------------------- the pictures
# Each takes `on`: the name of a moment -> 0 before it, 1 when it is over, in between while it happens.

def heading(page, words, alpha=1.0):
    page.text(70, 84, words, fontsize=38, fontweight="bold", va="center", alpha=alpha)


def footnote(page, words, alpha=1.0, color=MUTED):
    page.text(70, 1030, words, fontsize=26, color=color, va="center", alpha=alpha)


def two_bars(page, names, values, shown, colours, left, width, top=330, most=None, step=230, height=96):
    """Two horizontal bars from zero, each with its name above it and its number at its end."""
    from matplotlib.patches import Rectangle

    for i, (name, value, alpha, colour) in enumerate(zip(names, values, shown, colours)):
        y, long = top + i * step, width * value / (most or max(values))
        page.text(left, y - 32, name, fontsize=29, va="center", alpha=alpha)
        page.add_patch(Rectangle((left, y), long * alpha, height, fc=colour, ec="none", alpha=min(1, 4 * alpha)))
        page.text(left + long + 24, y + height / 2, f"{value:,}", fontsize=52, fontweight="bold", va="center", alpha=alpha)


def draw_title(on):
    fig, page = video_tools.new_page(INK)
    a = on["words"]
    page.text(90, 330, "When a weak signal\nfollows the tip", fontsize=62, fontweight="bold", color="white", va="center", linespacing=1.25, alpha=a)
    page.text(90, 515, "in conductive AFM", fontsize=44, color="white", va="center", alpha=a)
    page.text(90, 660, "Challenge 3.14: novelty or artifact?", fontsize=31, color=PALE, va="center", alpha=a)
    page.text(90, 800, "En-Shuo Zhang and Amine Ait Elamiri", fontsize=31, color="white", va="center", alpha=a)
    page.text(90, 856, "University of Cincinnati", fontsize=31, color=PALE, va="center", alpha=a)
    raw = MexpsimuTwin(transfer_benchmark.CAFM)
    current = raw.full_spectra_for_scoring()[..., (raw.energy >= 1.0) & (raw.energy <= 1.25)].mean(axis=-1)
    ax = fig.add_axes(place(1140, 190, 660, 660)); ax.axis("off")
    ax.imshow(np.log10(np.maximum(current, 1e-13)), alpha=a, **MAP)
    page.text(1470, 896, "Current map from the challenge data", fontsize=27, color=PALE, ha="center", va="center", alpha=a)
    return fig


def draw_scene1(on):
    fig, page = video_tools.new_page()
    heading(page, "A low current: is it the sample or the tip?", on["normal"])
    curves, currents, voltage = low_curves(), low_currents(), afm()[2]
    sides = (("left", 190, "insulating", "Insulating spot, good tip"), ("right", 1150, "weak", "Normal spot, weak tip"))
    for moment, x, key, name in sides:
        ax = fig.add_axes(place(x, 260, 680, 460))
        ax.plot(voltage, curves["typical"], color=MIDDLE, lw=4, ls=(0, (4, 2)), alpha=on["normal"])
        ax.text(0.8, 12.5, f"normal: {currents['typical']:.0f} pA", fontsize=27, color=MUTED, ha="right", alpha=on["normal"])
        seen = max(int(on[moment] * len(voltage)), 1)
        ax.plot(voltage[:seen], curves[key][:seen], color=INK, lw=7)
        ax.set(xlim=(0, 1.25), ylim=(-1.5, 34), xticks=[0, 0.5, 1.0], yticks=[0, 10, 20, 30], xlabel="Voltage (V)", ylabel="Current (pA)")
        ax.grid(axis="y", color=GRID, lw=1.5); ax.spines[["top", "right"]].set_visible(False)
        late = max(0.0, 2 * on[moment] - 1)
        page.text(x + 340, 206, name, fontsize=33, fontweight="bold", ha="center", va="center", alpha=min(1, 4 * on[moment]))
        page.text(x + 340, 900, f"{currents[key]:.1f} pA", fontsize=56, fontweight="bold", ha="center", va="center", alpha=late)
    page.text(1010, 900, "Which one is it?", fontsize=36, color=RED, fontweight="bold", ha="center", va="center", alpha=on["question"])
    footnote(page, "Recorded curves. Both low currents are our simulation: an added region and a tip at 10%.", on["normal"])
    return fig


def draw_scene3(on):
    from matplotlib.patches import Rectangle

    fig, page = video_tools.new_page()
    n = numbers()
    stage = [on["kinds"] * (1 - on["caught"]), on["caught"] * (1 - on["repeat"]), on["repeat"] * (1 - on["trade"]), on["trade"]]
    if stage[0]:
        heading(page, "We added four kinds of false signal", stage[0])
        curve, voltage = low_curves()["typical"], afm()[2]
        for i, kind in enumerate(novelty.ARTIFACT_KINDS):
            ax = fig.add_axes(place(90 + 450 * i, 300, 390, 380))
            bad = novelty.corrupt(curve, kind, np.random.default_rng(3))
            ax.plot(voltage, curve, color=MIDDLE, lw=4, ls=(0, (4, 2)), alpha=stage[0])
            ax.plot(voltage, bad, color=RED, lw=5, alpha=stage[0])
            ax.set(xticks=[], yticks=[]); ax.spines[["top", "right"]].set_visible(False)
            for side in ax.spines.values():
                side.set_alpha(stage[0])
            page.text(285 + 450 * i, 240, kind.capitalize(), fontsize=33, fontweight="bold", ha="center", va="center", alpha=stage[0])
        page.text(90, 830, "400 simulated scans", fontsize=44, fontweight="bold", va="center", alpha=stage[0])
        page.text(90, 900, "100 runs × 4 strategies, 50 measurements per scan", fontsize=31, va="center", alpha=stage[0])
        footnote(page, "Gray: the recorded curve. Red: the same curve with the false signal. Each chart has its own scale.", stage[0])
    if stage[1]:
        heading(page, "How many of them did we catch?", stage[1])
        share = n["caught"] / n["added"]
        page.text(90, 350, f"{share:.0%}", fontsize=190, fontweight="bold", va="center", alpha=stage[1])
        page.text(830, 300, "of the four kinds\nof artifact we added", fontsize=44, va="center", linespacing=1.3, alpha=stage[1])
        page.text(830, 440, f"{n['caught']:,} of {n['added']:,}", fontsize=44, fontweight="bold", va="center", alpha=stage[1])
        earlier = n["earlier_caught"] / n["earlier_added"]
        for y, name, part, colour in ((600, "Our four checks", share, INK),
                                      (740, "Closest earlier rule (Ahmed et al., 2021), our version", earlier, MIDDLE)):
            page.text(90, y - 30, name, fontsize=29, va="center", alpha=stage[1])
            page.add_patch(Rectangle((90, y), 1560, 64, fc=PALE, ec="none", alpha=stage[1]))
            page.add_patch(Rectangle((90, y), 1560 * part * stage[1], 64, fc=colour, ec="none", alpha=stage[1]))
            page.text(1680, y + 32, f"{part:.0%}", fontsize=44, fontweight="bold", va="center", alpha=stage[1])
        page.text(90, 880, f"Five other kinds of artifact: {n['other_caught'] / n['other_added']:.0%} caught", fontsize=31, va="center", alpha=stage[1])
        page.text(90, 945, f"Bad readings with a normal shape: {n['normal_shape_caught'] / n['normal_shape_added']:.0%} caught",
                  fontsize=31, va="center", alpha=stage[1])
    if stage[2]:
        heading(page, "Normal readings thrown away", stage[2])
        two_bars(page, ("Without measuring again", "With measuring again"), (n["thrown_before"], n["thrown"]),
                 (stage[2], stage[2] * on["three"]), (MIDDLE, INK), 90, 1100)
        fewer = 1 - n["thrown"] / n["thrown_before"]
        page.text(90, 830, f"{fewer:.0%} fewer", fontsize=56, fontweight="bold", va="center", alpha=stage[2] * on["three"])
        page.text(90, 900, f"{n['thrown']} of {n['normal']:,} normal readings", fontsize=31, va="center", alpha=stage[2] * on["three"])
    if stage[3]:
        heading(page, "The trade-off: artifacts caught", stage[3])
        two_bars(page, ("Without measuring again", "With measuring again"), (n["caught_before"], n["caught"]), (stage[3], stage[3]),
                 (MIDDLE, INK), 90, 1400)
        page.text(90, 830, f"{n['caught_before'] - n['caught']} fewer", fontsize=56, fontweight="bold", va="center", alpha=stage[3])
        page.text(90, 900, "If the second reading does not settle it, we keep the point.", fontsize=31, va="center", alpha=stage[3])
    return fig


def draw_scene4(on):
    fig, page = video_tools.new_page()
    n = numbers()
    heading(page, "How odd must a reading be before we check it?", on["confirmed"])
    for moment, change, x, name, counts in (("confirmed", "more", 90, "Known regions confirmed", n["confirmed"]),
                                            ("elsewhere", "cost", 1030, "Flags elsewhere, not verified", n["elsewhere"])):
        a = on[moment]
        ax = fig.add_axes(place(x, 270, 800, 450))
        for i, (z, count) in enumerate(counts.items()):
            used, lower = z == 3.0, z == 2.5
            colour = INK if used else MIDDLE if lower and on[change] > 0.5 else PALE
            ax.bar(i, count * a, width=0.72, color=colour, lw=0)
            strong = used or (lower and on[change] > 0.5)
            ax.text(i, count * a + 8, str(count), fontsize=33 if strong else 27, fontweight="bold" if strong else "normal",
                    ha="center", va="bottom", alpha=a)
        ax.set(xlim=(-0.5, 4.5), ylim=(0, 480), yticks=[])
        ax.set_xticks(range(5), [f"{z:g}" for z in counts]); ax.tick_params(length=0, labelsize=29)
        ax.set_xlabel("Threshold (standard deviations)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        for label in [*ax.get_xticklabels(), ax.xaxis.label]:
            label.set_alpha(a)
        ax.spines["bottom"].set_alpha(a)
        page.text(x, 206, name, fontsize=33, fontweight="bold", va="center", alpha=a)
        page.text(x, 880, f"From 3 to 2.5:  {counts[3.0]} → {counts[2.5]}", fontsize=36, fontweight="bold", va="center",
                  alpha=on[change] * (1 - on["keep"]))
    page.text(960, 890, "We kept 3", fontsize=56, fontweight="bold", ha="center", va="center", alpha=on["keep"])
    footnote(page, "Totals of 400 simulated scans per threshold. Each scan has three known regions.", on["confirmed"])
    return fig


def draw_scene5(on):
    from matplotlib.patches import Rectangle

    fig, page = video_tools.new_page()
    local, checked, guard = weak_tip()
    image = afm()[0]
    heading(page, "One scan: the tip drops to 10% at measurement 15", on["sample"])
    top, left = local.coords.min(axis=0)
    shape = tuple(np.ptp(local.coords, axis=0) + 1)
    extent = (left - 0.5, left + shape[1] - 0.5, top + shape[0] - 0.5, top - 0.5)
    panels = []
    for x, name, moment in ((70, "The sample", "sample"), (648, "Four checks only", "sample"), (1226, "With the tip check", "sites")):
        ax = fig.add_axes(place(x, 226, 530, 530))
        ax.imshow(image[top:top + shape[0], left:left + shape[1]], cmap="gray", extent=extent, alpha=on[moment])
        ax.set(xticks=[], yticks=[], xlim=extent[:2], ylim=extent[2:])
        for side in ax.spines.values():
            side.set_visible(False)
        page.text(x, 180, name, fontsize=31, fontweight="bold", va="center", alpha=on[moment])
        panels.append(ax)
    show = lambda ax, values, alpha: ax.imshow(np.asarray(values).reshape(shape), extent=extent, alpha=alpha, **MAP)
    picture = show(panels[0], local.truth, on["sample"])
    bar_ax = fig.add_axes(place(1776, 226, 22, 530)); picture.set_alpha(1.0)
    bar = fig.colorbar(picture, cax=bar_ax); picture.set_alpha(on["sample"])
    bar.set_ticks([-12, -11, -10], labels=["1", "10", "100"]); bar.ax.tick_params(labelsize=26, length=0, pad=4); bar.outline.set_visible(False)
    page.text(1776, 184, "pA", fontsize=26, va="center")

    # the middle: what the four checks did
    scan = on["scan"] * 14 + on["neighbors"] * 3 + on["rest"] * 33
    if on["look"] < 1:
        for k in range(int(round(scan))):
            row, col = local.measured[k]
            kind = "novelty" if local.decisions[k] == "novelty" else "normal"
            panels[1].plot(col, row, "o", ms=17, mfc=video_color(local.values[k]), mec="white", mew=2, zorder=5, alpha=1 - on["look"], clip_on=False)
            if kind == "novelty":
                video_scene2.draw_mark(panels[1], col, row, "novelty", 17)
    if on["look"]:
        show(panels[1], local.prediction, on["look"]).set_zorder(6)
        panels[1].add_patch(Rectangle((extent[0], extent[3]), shape[1], shape[0], fill=False, ec=RED, lw=14, zorder=8,
                                      alpha=on["look"] * (1 - on["sites"])))
    first = [10 ** local.values[k] * 1e12 for k in (14, 15, 16)]
    page.text(648, 826, "Measurements 15 to 17:\n" + ", ".join(f"{v:.1f}" for v in first) + " pA", fontsize=28, va="center",
              alpha=on["neighbors"] * (1 - on["look"]), linespacing=1.3)
    page.text(648, 936, "The neighbors agree,\nso it is called novelty", fontsize=28, fontweight="bold", va="center",
              alpha=on["neighbors"] * (1 - on["look"]), linespacing=1.3)
    page.text(648, 826, f"All {int(local.used[14:].sum())} weak readings\nstayed in the map", fontsize=28, fontweight="bold", va="center",
              alpha=on["look"], linespacing=1.3)

    # the right: the same scan with visits to two sites
    if on["sites"]:
        ax = panels[2]
        if on["rebuilt"]:
            show(ax, checked.prediction, on["rebuilt"])
        for k in range(guard.alarm - 2):
            row, col = checked.measured[k]
            if checked.used[k]:
                video_scene2.draw_mark(ax, col, row, "normal", 15)
            elif on["rebuilt"] < 0.5:
                if on["stopped"] > 0.5:
                    video_scene2.draw_mark(ax, col, row, "artifact", 15)
                else:
                    ax.plot(col, row, "o", ms=12, mfc="white", mec=INK, mew=2, zorder=6, clip_on=False)
        for i, ((row, col), before, after) in enumerate(site_readings()):
            ax.plot(col, row, "o", ms=40, mfc="none", mec=RED, mew=5, zorder=7, alpha=on["sites"], clip_on=False)
            ax.text(col + 3.2, row, "AB"[i], color="white", fontsize=31, fontweight="bold", va="center", zorder=8, alpha=on["sites"],
                    bbox=dict(boxstyle="round,pad=0.15", fc=RED, ec="none", alpha=on["sites"]))
            y = 802 + 54 * i
            page.text(1226, y, f"{'AB'[i]}: {10 ** before * 1e12:.0f} pA", fontsize=28, va="center", alpha=on["sites"])
            page.text(1406, y, f"→ {10 ** after * 1e12:.1f} pA ({10 ** (after - before):.0%})", fontsize=28, fontweight="bold",
                      va="center", alpha=on["readings"])
        page.text(1226, 920, f"Stopped at measurement {guard.alarm}", fontsize=28, fontweight="bold", va="center", alpha=on["stopped"])
    footnote(page, "One replay, simulated loss. The readings that are left are too few to show the regions.", on["rebuilt"])
    page.text(70, 826, "Recorded data, with two\nregions added by us", fontsize=28, va="center", linespacing=1.3, alpha=on["sample"])
    return fig


def video_color(value):
    """The map's colour for one measured value."""
    import matplotlib

    return matplotlib.colormaps[MAP["cmap"]](np.clip((value - MAP["vmin"]) / (MAP["vmax"] - MAP["vmin"]), 0, 1))


def draw_scene6(on):
    fig, page = video_tools.new_page()
    n = numbers()
    heading(page, "When does the tip check help?", on["thirty"])
    sides = ((90, 0.7, "thirty", "error30", "warned", "The tip loses 30%", f"{n['warned']} of {n['scans']} scans: warned", "stay",
              "The readings stay in the map"),
             (1030, 0.1, "ninety", "error90", "stopped", "The tip loses 90%", f"{n['stopped']} of {n['scans']} scans: stopped", "stopped",
              "The suspect readings are removed"))
    for x, gain, shown, after, told, name, verdict, then, words in sides:
        ax = fig.add_axes(place(x, 250, 800, 440))
        pair = ((n["error"][gain, "local"], on[shown], MIDDLE, "Four checks only"), (n["error"][gain, "adaptive"], on[after], INK, "With the tip check"))
        for i, (value, a, colour, label) in enumerate(pair):
            ax.bar(i, value * a, width=0.6, color=colour, lw=0)
            ax.text(i, value * a + 0.04, f"{value:.3f}", fontsize=40, fontweight="bold", ha="center", va="bottom", alpha=a)
            ax.text(i, -0.1, label, fontsize=28, ha="center", va="top", alpha=on[shown])
        ax.set(xlim=(-0.5, 1.5), ylim=(0, 2.5), xticks=[], yticks=[]); ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_alpha(on[shown])
        page.text(x, 190, name, fontsize=36, fontweight="bold", va="center", alpha=on[shown])
        page.text(x, 840, verdict, fontsize=38, fontweight="bold", va="center", alpha=on[told])
        page.text(x, 910, words, fontsize=31, va="center", alpha=on[then])
    footnote(page, f"Bars: average map error of {n['scans']} scans, lower is better. Recorded data, simulated loss.", on["thirty"])
    return fig


def draw_scene7(on):
    fig, page = video_tools.new_page()
    n = numbers()
    heading(page, "Three other scans: the voltage goes up and down in cycles", on["cycles"])
    _, curve, period = cycles()
    folded = curve.reshape(-1, period) * 1e4
    ax = fig.add_axes(place(170, 270, 760, 470))
    width = 3 - 2 * on["slide"]  # cycles on the axis: three side by side, then one on top of the other
    for i, (part, colour) in enumerate(zip(folded, ("#a3b8c3", "#5f7f90", INK))):
        ax.plot(np.arange(period) / period + i * (1 - on["slide"]), part, color=colour, lw=6, alpha=on["cycles"])
    room = np.ptp(folded) * 0.1
    ax.set(xlim=(0, width), ylim=(folded.min() - room, folded.max() + room), xticks=[], yticks=[], ylabel="Response")
    ax.set_xlabel("Cycle 1, 2, 3" if on["slide"] < 0.5 else "The three cycles on top of each other")
    ax.spines[["top", "right"]].set_visible(False)
    for item in (ax.xaxis.label, ax.yaxis.label, *ax.spines.values()):
        item.set_alpha(on["cycles"])
    page.text(170, 206, "One place, three voltage cycles", fontsize=31, fontweight="bold", va="center", alpha=on["cycles"])
    page.text(170, 880, "We compare the same moment\nof each cycle.", fontsize=31, va="center", linespacing=1.3, alpha=on["slide"])
    page.text(1060, 206, "Normal readings thrown away", fontsize=31, fontweight="bold", va="center", alpha=on["before"])
    two_bars(page, ("Our first shape check", "Comparing the cycles"), (n["pto_before"], n["pto_after"]), (on["before"], on["after"]),
             (MIDDLE, INK), 1060, 560, top=390, step=210)
    page.text(1060, 264, f"of {n['pto_normal']:,} in all", fontsize=31, va="center", alpha=on["before"])
    page.text(1060, 880, "The map is no better than\nwith no checks at all.", fontsize=31, va="center", linespacing=1.3, alpha=on["after"])
    footnote(page, "Three recorded PTO scans, 20 simulated runs on each.", on["cycles"])
    return fig


def draw_agent(on):
    from matplotlib.patches import Rectangle

    fig, page = video_tools.new_page()
    n, first = numbers(), on["kinds"] * (1 - on["agent"])
    if first:
        heading(page, "Five kinds of false signal we did not plan for", first)
        curve, voltage = low_curves()["typical"], afm()[2]
        for i, kind in enumerate(regions_and_new_kinds.NEW_KINDS):
            ax = fig.add_axes(place(80 + 360 * i, 330, 310, 360))
            ax.plot(voltage, curve, color=MIDDLE, lw=4, ls=(0, (4, 2)), alpha=first)
            ax.plot(voltage, regions_and_new_kinds.corrupt_new(curve, kind, np.random.default_rng(3)), color=RED, lw=5, alpha=first)
            ax.set(xticks=[], yticks=[]); ax.spines[["top", "right"]].set_visible(False)
            for side in ax.spines.values():
                side.set_alpha(first)
            page.text(235 + 360 * i, 250, kind.capitalize().replace("lost ", "lost\n"), fontsize=31, fontweight="bold", ha="center", va="center", alpha=first)
        page.text(90, 850, f"In 400 scans, our fixed rules caught {n['other_caught'] / n['other_added']:.0%} of them", fontsize=44, fontweight="bold", va="center", alpha=first)
        footnote(page, "Gray: the recorded curve. Red: the same curve with the false signal. Each chart has its own scale.", first)
    a = on["agent"]
    if a:
        heading(page, "Claude, an AI agent, runs the scan", a)
        page.text(90, 235, "It chooses each point, reads every curve\nand decides what to throw away.", fontsize=36, va="center", linespacing=1.35, alpha=a)
        page.text(90, 400, "Caught, of the five kinds we did not plan for", fontsize=33, fontweight="bold", va="center", alpha=on["caught"])
        for y, name, who, colour, moment in ((510, "AI agent", "agent", INK, "caught"), (690, "Our fixed rules", "rules", MIDDLE, "rules")):
            caught, added, b = n[f"{who}_caught"], n[f"{who}_added"], on[moment]
            page.text(90, y - 32, name, fontsize=29, va="center", alpha=b)
            page.add_patch(Rectangle((90, y), 780, 86, fc=PALE, ec="none", alpha=b))
            page.add_patch(Rectangle((90, y), 780 * caught / added * b, 86, fc=colour, ec="none", alpha=b))
            page.text(900, y + 43, f"{caught} of {added}", fontsize=52, fontweight="bold", va="center", alpha=b)
        page.text(90, 890, "The final map is not clearly better.", fontsize=31, va="center", alpha=on["rules"])
        image, extent, sites, marks, _ = agent_scan()
        ax = fig.add_axes(place(1330, 200, 520, 520))
        ax.imshow(image, extent=extent, alpha=a, **MAP)
        ax.set(xticks=[], yticks=[], xlim=extent[:2], ylim=extent[2:])
        for side in ax.spines.values():
            side.set_visible(False)
        seen = round(on["scan"] * len(sites))
        legend = {"normal": (1345, 775, "normal"), "artifact": (1345, 840, "artifact, thrown away"), "novelty": (1600, 775, "novelty")}
        for level, (mark, (x, y, name)) in enumerate(legend.items()):
            shape, colour = ("o", "white") if mark == "normal" else novelty.MARKS[mark]
            look = dict(marker=shape, c=colour, s={"normal": 110, "artifact": 260, "novelty": 420}[mark], edgecolors=INK if mark == "normal" else "white",
                        linewidths=1.5, alpha=a)
            spots = [site for site, given in zip(sites[:seen], marks) if given == mark]
            if spots:
                ax.scatter([c for _, c in spots], [r for r, _ in spots], zorder=3 + (mark == "artifact") * 2 + level * 0.1, clip_on=False, **look)
            page.scatter([x], [y], **look)
            page.text(x + 32, y, name, fontsize=27, va="center", alpha=a)
        page.text(1590, 160, "One of its scans", fontsize=31, fontweight="bold", ha="center", va="center", alpha=a)
        footnote(page, f"{n['agent_scans']} new simulated scans of one recorded sample; the map shows scan {AGENT_SCAN}. Claude Sonnet 5.5.", a)
    return fig


def draw_closing(on):
    fig, page = video_tools.new_page(INK)
    a = on["words"]
    page.text(90, 140, "Asking the neighbors is a known idea. We add:", fontsize=36, color=PALE, va="center", alpha=a)
    for i, (name, why) in enumerate((("Check the curve's shape", "catches most of the added artifacts"),
                                     ("Measure again", "keeps real readings"), ("Revisit two sites", "notices a weak tip"))):
        page.text(90, 235 + 85 * i, name, fontsize=42, fontweight="bold", color="white", va="center", alpha=a)
        page.text(950, 235 + 85 * i, why, fontsize=33, color=PALE, va="center", alpha=a)
    page.text(90, 570, "Next: test these checks on a real microscope", fontsize=46, fontweight="bold", color="white", va="center", alpha=a)
    page.text(90, 660, LINK, fontsize=36, color="white", va="center", alpha=a)
    page.text(90, 780, "En-Shuo Zhang and Amine Ait Elamiri, University of Cincinnati", fontsize=31, color="white", va="center", alpha=a)
    page.text(90, 890, "Recorded data, simulated faults.", fontsize=29, color=PALE, va="center", alpha=a)
    page.text(90, 945, "Simulator and recordings: mexpsimu by Yongtao Liu", fontsize=29, color=PALE, va="center", alpha=a)
    return fig


# ---------------------------------------------------------------------------------------------------- the timing

@dataclass(frozen=True)
class Scene:
    start: float  # second of the voice at which the scene begins
    end: float  # ... and at which the next one begins
    draw: Callable
    moments: dict  # name -> (second of the voice, how long the change takes)

    def progress(self, second):
        return {name: float(np.clip((second - at) / lasts + 1e-9, 0, 1)) for name, (at, lasts) in self.moments.items()}

    def frames(self, length):
        """One picture per frame; a picture is drawn again only when something changed."""
        before = frame = None
        for k in range(round(length * FPS)):
            now = self.progress(min(self.start + k / FPS, self.end))
            if now != before:
                before, frame = now, video_tools.pixels(self.draw(now))
            yield frame


SCENES = {
    "title": Scene(-3.0, 0.0, draw_title, {"words": (-3.0, 0.4)}),
    "scene1": Scene(0.0, 8.5, draw_scene1, {
        "normal": (0.1, 0.4),  # "In conductive AFM"
        "left": (2.3, 1.2),  # "does low current mean the sample is insulating"
        "right": (5.3, 1.1),  # "or is the tip losing sensitivity?"
        "question": (6.9, 0.3)}),
    # 8.5 to 25.2: scene 2, in video_scene2.py
    "scene3": Scene(25.2, 42.9, draw_scene3, {
        "kinds": (25.3, 0.4),  # "In four hundred simulated scans"
        "caught": (28.7, 0.4),  # "we caught ninety-two percent of the artifacts we added"
        "repeat": (32.2, 0.4),  # "Repeating isolated measurements cut false rejections"
        "three": (36.2, 0.4),  # "by ninety-eight percent, down to three"
        "trade": (38.9, 0.4)}),  # "The trade-off was fifty-one fewer artifacts caught"
    "scene4": Scene(42.9, 53.0, draw_scene4, {
        "confirmed": (43.0, 0.5), "more": (44.5, 0.3),  # "A lower threshold confirmed more known regions"
        "elsewhere": (46.2, 0.5), "cost": (47.4, 0.3),  # "but flagged more sites we couldn't verify"
        "keep": (49.6, 0.3)}),  # "We kept it at three standard deviations"
    "scene5": Scene(53.0, 70.1, draw_scene5, {
        "sample": (53.0, 0.4), "scan": (53.4, 1.2),  # "With a weak tip"
        "neighbors": (55.0, 0.6), "rest": (56.3, 1.0),  # "even neighbors agree for the wrong reason"
        "look": (57.6, 0.5),  # "Look at the dark middle map"
        "sites": (59.5, 0.4),  # "We revisited two conductive sites"
        "readings": (62.2, 0.3),  # "Both currents fell below half their starting values"
        "stopped": (65.6, 0.3), "rebuilt": (67.3, 0.6)}),  # "so we stopped and rebuilt the map"
    "scene6": Scene(70.1, 86.6, draw_scene6, {
        "thirty": (70.6, 0.5),  # "At thirty percent loss"
        "warned": (73.8, 0.3),  # "our adaptive check warned us in all eighty scans"
        "stay": (76.0, 0.3),  # "The readings stayed in the map"
        "error30": (77.8, 0.5),  # "and error rose slightly"
        "ninety": (79.5, 0.5),  # "At ninety percent loss"
        "stopped": (81.5, 0.3), "error90": (83.6, 0.8)}),  # "stopping ... more than halved the average error"
    "scene7": Scene(86.6, 97.6, draw_scene7, {
        "cycles": (86.9, 0.4),  # "On three other scans"
        "slide": (89.4, 1.6),  # "comparing matching phases of each voltage cycle"
        "before": (92.5, 0.4),  # "cut false rejections from six hundred twenty-four"
        "after": (95.0, 0.4)}),  # "to thirty-six"
    "closing": Scene(97.6, 104.9, draw_closing, {"words": (97.7, 0.4)}),  # "we want to test these checks"; 4 s after the voice
}
# Before the closing card, with its own recording. Seconds from the start of this scene; the voice begins at 0.5.
FILMS = {**SCENES, "agent": Scene(0.0, 17.0, draw_agent, {
    "kinds": (0.1, 0.4),  # "Our fixed rules often miss artifacts we didn't plan for"
    "agent": (4.7, 0.4), "scan": (5.1, 4.3),  # "So we let Claude, an AI agent, run twenty-four new scans"
    "caught": (10.1, 0.8),  # "It caught forty-one of forty-two of these artifacts"
    "rules": (13.8, 0.8)})}  # "Our fixed rules caught eighteen of thirty-five"


def joined():
    """All scenes in order, without the still ends; scene 2 comes from its own script."""
    for name, scene in SCENES.items():
        yield from scene.frames(scene.end - scene.start)
        if name == "scene1":
            length = SCENES["scene3"].start - video_scene2.AUDIO_START
            yield from video_scene2.frames(video_scene2.example_run(), length)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path); parser.add_argument("--only", choices=FILMS); parser.add_argument("--at", type=float)
    parser.add_argument("--joined", action="store_true"); parser.add_argument("--audio")
    args = parser.parse_args()
    if args.at is not None:
        import matplotlib.image
        scene = next((s for s in SCENES.values() if s.start <= args.at < s.end), None)
        if scene is None:
            parser.error("no scene of this script at that second; for 8.5 to 25.2 use video_scene2.py")
        matplotlib.image.imsave(args.path, video_tools.pixels(scene.draw(scene.progress(args.at))))
    elif args.joined:
        first, last = SCENES["title"].start, SCENES["closing"].end
        video_tools.write_film(args.path, joined(), video_tools.voice(args.audio, first, last - first) if args.audio else None)
    else:
        for name in [args.only] if args.only else FILMS:
            scene = FILMS[name]
            video_tools.write_film(args.path / f"{name}.mp4", scene.frames(scene.end - scene.start + TAIL))
            print(f"{name}.mp4: " + (f"start it at {scene.start:g} s of the voice, cut at {scene.end:g} s" if name in SCENES
                                     else f"{scene.end - scene.start:g} s, before closing.mp4"))
