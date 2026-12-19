# -*- coding: utf-8 -*-
"""Draws the two schematics and the example-particle video used by the notebook.

    P1_DATOS=/path/to/public python3 -I summary/scripts/make_schematics.py
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parents[1] / "figures"
INK, GREY = "#111111", "#555555"
BOND_COLOR = ["#a8cdf2", "#7bb0e8", "#4e92dc", "#2f73c4", "#1c5296", "#0d3161"]
DPI, FPS, CRF = 80, 20, 30


def save(fig, name):
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def arrow(ax, p0, p1, text="", rad=0.0, size=9, color=INK, ls="-", dy=0.06):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                                 lw=1.1, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        xm, ym = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        ax.text(xm, ym + dy, text, ha="center", va="bottom", size=size, color=color)


def phage():
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")

    # bilayer
    ax.add_patch(Rectangle((0.2, 0.25), 9.6, 0.55, fc="#eeeeee", ec=GREY, lw=1.0))
    ax.text(0.35, 0.52, "lipid bilayer", size=9, color=GREY, va="center")

    # LPS molecules along the membrane
    xs_lps = [1.6, 2.5, 3.3, 4.2, 5.4, 6.3, 7.4, 8.4, 9.1]
    bound = {2.5, 3.3, 4.2, 5.4}        # the ones holding the phage
    for x in xs_lps:
        t = np.linspace(0, 1, 40)
        ax.plot(x + 0.09 * np.sin(6 * t), 0.8 + 1.0 * t, color=INK if x in bound else GREY,
                lw=1.6 if x in bound else 1.0)
        ax.add_patch(Circle((x, 1.82), 0.09, fc=INK if x in bound else "white",
                            ec=INK if x in bound else GREY, lw=1.0, zorder=3))

    # phage head and legs
    cx, cy = 3.9, 3.25
    ang = np.linspace(0, 2 * np.pi, 7) + np.pi / 6
    ax.fill(cx + 0.45 * np.cos(ang), cy + 0.42 * np.sin(ang), fc="white", ec=INK, lw=1.4, zorder=4)
    ax.text(cx, cy, "phage", ha="center", va="center", size=9, color=INK, zorder=5)
    ax.plot([cx, cx], [cy - 0.42, cy - 0.75], color=INK, lw=1.4, zorder=4)   # neck
    base_y = cy - 0.75
    for x in sorted(bound):
        ax.plot([cx, x], [base_y, 1.9], color=INK, lw=1.5, zorder=3)
    for dx in (-0.55, 0.55):                      # two free legs
        ax.plot([cx, cx + dx], [base_y, base_y - 0.32], color=GREY, lw=1.2, ls=":", zorder=3)

    # labels
    ax.annotate("4 legs bound to LPS = 4 bonds", xy=(5.4, 1.95), xytext=(6.0, 3.45),
                size=10.5, color=INK, ha="left",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    ax.annotate("LPS also drifts\nin the membrane", xy=(8.4, 1.92), xytext=(6.9, 2.45),
                size=9, color=GREY, ha="left",
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9))
    arrow(ax, (2.0, 2.6), (1.1, 2.6), "the whole complex moves", rad=0.0, size=9, color=INK)
    save(fig, "phage_schematic.png")


def hmm():
    fig, ax = plt.subplots(figsize=(8.8, 3.4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.4); ax.axis("off")
    xs = np.linspace(1.6, 8.8, 6)
    for i, x in enumerate(xs, start=1):
        ax.add_patch(Circle((x, 3.05), 0.34, fc="white", ec=INK, lw=1.3, zorder=3))
        ax.text(x, 3.05, str(i), ha="center", va="center", size=12, color=INK, zorder=4)
    ax.text(0.6, 3.05, "leaves\n(k=0)", ha="center", va="center", size=9, color=GREY)
    arrow(ax, (xs[0] - 0.38, 2.9), (1.0, 2.65), "", rad=0.2, color=GREY)
    for i in range(5):
        arrow(ax, (xs[i] + 0.36, 3.25), (xs[i + 1] - 0.36, 3.25), rad=-0.45, color=INK)
        arrow(ax, (xs[i + 1] - 0.36, 2.85), (xs[i] + 0.36, 2.85), rad=-0.45, color=INK)
    ax.text(5.2, 4.05, "gain a bond:  kon · (N − k) · c(t)", ha="center", size=11, color=INK)
    ax.text(5.2, 2.18, "lose a bond:  (koff + kdig) · k", ha="center", size=11, color=INK)
    ax.text(5.2, 1.75, "hidden state = number of bonds · changes one at a time",
            ha="center", size=9.5, color=GREY)

    # observations
    ax.add_patch(Rectangle((1.0, 0.25), 8.4, 1.05, fc="#f6f6f6", ec=GREY, lw=0.9))
    ax.text(5.2, 1.0, "what we observe: the step between frames",
            ha="center", size=10, color=INK)
    ax.text(5.2, 0.55, "variance = 2 · e · D(k) · dt,    1/D(k) = k/D_anchor + c    (e: per-particle scale)",
            ha="center", size=9.5, color=INK)
    save(fig, "hmm_schematic.png")


def writer():
    return FFMpegWriter(fps=FPS, codec="libx264",
                        extra_args=["-crf", str(CRF), "-pix_fmt", "yuv420p",
                                    "-preset", "veryfast"])


def _trail(ax):
    lc = LineCollection([], linewidths=1.6)
    lc.set_color([])
    ax.add_collection(lc)
    return lc


def _segments(x, y, upto):
    p = np.column_stack([x[:upto], y[:upto]])
    return np.stack([p[:-1], p[1:]], axis=1) if upto > 1 else np.empty((0, 2, 2))


def _frame_axes(ax, x, y, margin=0.12):
    dx, dy = x.max() - x.min(), y.max() - y.min()
    d = max(dx, dy, 1e-3) * (1 + margin)
    cx, cy = (x.max() + x.min()) / 2, (y.max() + y.min()) / 2
    ax.set_xlim(cx - d / 2, cx + d / 2)
    ax.set_ylim(cy - d / 2, cy + d / 2)
    ax.set_aspect("equal")


def track_video(public, movie_id, track_id, dest, step=1):
    d = pd.read_parquet(public / f"examples_bonds/tracks/{movie_id}.parquet")
    g = d[d.track_id == int(track_id)].sort_values("frame")
    x, y, t, b = (g.x_um.to_numpy(), g.y_um.to_numpy(),
                  g.t_s.to_numpy(), g.bonds.to_numpy().astype(int))
    idx = np.arange(0, len(x), step)

    fig, (axt, axb) = plt.subplots(1, 2, figsize=(8.2, 3.6),
                                   gridspec_kw={"width_ratios": [1, 1.25]})
    fig.suptitle(f"Movie {movie_id} · particle {track_id}", fontsize=10)

    _frame_axes(axt, x, y)
    axt.set_xlabel("x (µm)")
    axt.set_ylabel("y (µm)")
    lc = _trail(axt)
    dot, = axt.plot([], [], "o", ms=9, mfc=BOND_COLOR[0], mec="#191919", mew=1.0)

    axb.step(t, b, where="post", color="#bbbbbb", lw=1.0)
    axb.set_ylim(0.5, 6.5)
    axb.set_yticks(range(1, 7))
    axb.set_xlim(t[0], t[-1])
    axb.set_xlabel("time (s)")
    axb.set_ylabel("bonds held")
    axb.grid(axis="y", color="#eeeeee", lw=0.6)
    live, = axb.step([], [], where="post", color="#0d3161", lw=1.8)
    cursor = axb.axvline(t[0], color="#ec4647", lw=1.2)
    label = axt.set_title("", loc="left")

    for ax in (axt, axb):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    def draw(i):
        n = int(i) + 1
        segs = _segments(x, y, n)
        lc.set_segments(segs)
        lc.set_color([BOND_COLOR[k - 1] for k in b[1:n]])
        dot.set_data([x[n - 1]], [y[n - 1]])
        dot.set_mfc(BOND_COLOR[b[n - 1] - 1])
        live.set_data(t[:n], b[:n])
        cursor.set_xdata([t[n - 1], t[n - 1]])
        label.set_text(f"{b[n-1]} bond(s)   ·   t = {t[n-1]:.0f} s")
        return lc, dot, live, cursor

    fig.tight_layout()
    ani = FuncAnimation(fig, draw, frames=idx, interval=1000 / FPS)
    ani.save(dest, writer=writer(), dpi=DPI)
    plt.close(fig)
    print(f"  {dest.name}  ({len(idx)} frames, {len(x)} positions)")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    phage()
    hmm()
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "figure.dpi": DPI})
    track_video(Path(os.environ["P1_DATOS"]), "9HV39E", 415, OUT / "particle_track.mp4")
