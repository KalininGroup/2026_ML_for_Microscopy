"""Regenerate the matched experiment figure from the saved results."""

import csv
from pathlib import Path
import same_reading as s
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

folder = Path(__file__).resolve().parent
with (folder / "same_reading.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 1600


def subset(cause, method):
    rr = [r for r in rows if r["cause"] == cause and r["method"] == method]
    assert len(rr) == 200
    return {int(r["seed"]): r for r in rr}


def hits(cause, method, label):
    return {i for i, r in subset(cause, method).items() if r["action"] == label}


for cause, label in [("one-off", "artifact"), ("patch", "novelty")]:
    assert hits(cause, "local", label) == hits(cause, "adaptive", label)
assert len(hits("tip", "adaptive", "stop")) == 200
assert all(int(r["kept_since_11"]) == 0 for r in subset("tip", "adaptive").values())
assert not hits("tip", "adaptive", "novelty")
assert not any(r["stop"] for r in rows if r["cause"] != "tip")
fig = plt.figure(figsize=(15.6, 7.4), dpi=135, facecolor="white")
navy = "#102c44"
muted = "#455f73"
teal = "#00746e"
amber = "#af420b"
grid = "#cfdee4"


def txt(x, y, t, size, color=navy, bold=False, align="left"):
    return fig.text(
        x,
        y,
        t,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        ha=align,
        va="center",
    )


def line(x, y, u, w):
    fig.add_artist(
        Line2D([x, u], [y, w], transform=fig.transFigure, color=grid, lw=1.1)
    )


txt(0.04, 0.944, "CONDUCTIVE AFM     /     SIMULATED SCANS", 12, teal, True)
txt(
    0.96,
    0.944,
    "200 matched starts   •   50 readings maximum",
    12,
    muted,
    False,
    "right",
)
txt(0.038, 0.856, "One low reading, three possible causes", 30, navy, True)
txt(
    0.04,
    0.779,
    "Within each start, the first ten readings and the entire curve at reading 11 were identical across all three cases.",
    15,
    muted,
)
line(0.04, 0.724, 0.96, 0.724)
# Recorded curve with exactly the same multiplicative jitter as the first matched trial.
img, spectra, v, _ = s.data()
r = subset("tip", "adaptive")[31400]
jitter = np.random.default_rng([31400, 314]).lognormal(0, 0.05, 11)[-1]
control = spectra[int(r["row"]), int(r["col"])] * jitter * 1e12
low = control * 0.1
assert abs(np.log10(low[v >= 1].mean() * 1e-12) - float(r["log_current"])) < 1e-6
txt(0.04, 0.655, "Reading 11", 17, navy, True)
txt(0.04, 0.6, "Example from the first scan", 12, muted)
ax = fig.add_axes([0.083, 0.292, 0.214, 0.243])
ax.plot(v, control, color="#8195a7", ls=(0, (4, 3)), lw=2.4)
ax.plot(v, low, color=teal, lw=3)
ax.set(xlim=(0, 1.26), ylim=(-3, 75), xticks=[0, 0.5, 1, 1.25], yticks=[0, 30, 60])
ax.set_xticklabels(["0", "0.5", "1", "1.25"])
ax.set_xlabel("Bias (V)", size=11, color=muted)
ax.set_ylabel("Current (pA)", size=11, color=muted)
ax.spines[["top", "right"]].set_visible(False)
for spine in ax.spines.values():
    spine.set_color(grid)
ax.tick_params(labelsize=10, colors=muted, length=0, pad=5)
ax.grid(axis="y", color=grid, alpha=0.55, lw=0.7)
ax.text(0.11, 51, "Control", color=muted, fontsize=12)
ax.plot([0.50, 1.14], [51, 51], lw=0.9, color=muted)
ax.text(0.11, 12, "All three cases", color=teal, weight="bold", fontsize=12)
line(0.335, 0.202, 0.335, 0.67)
for x, t in [
    (0.36, "Simulated cause"),
    (0.568, "Local checks"),
    (0.778, "With revisits"),
]:
    txt(x, 0.655, t, 15, navy, True)
line(0.36, 0.6, 0.96, 0.6)
n = len(hits("patch", "local", "novelty"))
m = len(hits("one-off", "local", "artifact"))
q = len(hits("tip", "local", "novelty"))
for y, title, sub, local, adapt in [
    (
        0.536,
        "Insulating patch",
        "Low across a small area",
        f"{n} flagged",
        f"{n} flagged",
    ),
    (
        0.40,
        "One bad reading",
        "Low for one call only",
        f"{m} rejected",
        f"{m} rejected",
    ),
    (
        0.264,
        "Weakened tip",
        "Low everywhere from 11",
        f"{q} false flags",
        "0 false flags",
    ),
]:
    txt(0.36, y, title, 14.5, navy, True)
    txt(0.36, y - 0.047, sub, 11.6, muted)
    txt(0.568, y, local, 16.5, amber if y < 0.3 else navy, True)
    txt(0.778, y, adapt, 16.5, teal, True)
    if y < 0.3:
        txt(0.778, y - 0.047, "All 200 scans stopped", 11.6, teal)
    else:
        line(0.36, y - 0.08, 0.96, y - 0.08)
line(0.04, 0.157, 0.96, 0.157)
txt(
    0.04,
    0.103,
    "Each count is out of 200. A flag means the first low reading ended the scan labeled as a candidate discovery.",
    13,
    navy,
    True,
)
txt(
    0.04,
    0.049,
    "One recording, a 90% signal drop at call 11, 100 spread and 100 random starts. Revisits count toward the same budget.",
    12.5,
    muted,
)
fig.savefig(folder / "same_reading.png", dpi=135)
