"""Overview of the A2 detector on the official val split: ground truth against prediction.

Run from the repo root: python results/track_a/state_overview.py [model.npz]  -> results/track_a/state_overview.png
Left: one row per scan, the detector's p_deg along the scan lines, the true onset and the alarm line.
Right: four scans in detail (image, p_deg, alarm level, lines without structure).
Alarm level = just above the highest clean scan, as the organisers set it on val.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from copilot.detect import tip_event as te
from copilot.features.lines import measure_scan

INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
RAMP = LinearSegmentedColormap.from_list("p", ["#efefef", "#9dc8f7", "#338ced", "#0e3d7e"])
CLASS = ("clean", "blunting", "fracture", "double tip", "debris")
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else te.MODEL


def run(entry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """p_deg per line, informative flag per line, trace image (float32) of one official scan."""
    te.MODEL = MODEL
    t, r, info = scoring.load_scan(entry)
    px = float(info["pixel_size_nm"])
    model = te.load_model()
    X = te.temporal_scan(measure_scan(t, r, px).astype(np.float32), px)
    informative = X[:, 3] > 0
    return te.accumulate(te.predict(X, model["det"])[:, 0], informative, model["smooth"]), informative, t


if __name__ == "__main__":
    entries = scoring.load_entries("val")
    with ProcessPoolExecutor(10) as pool:
        res = list(pool.map(run, entries))
    labs = [e["labels"] for e in entries]
    P = np.stack([r[0] for r in res])
    clean = np.array([lab["degradation_class"] == 0 for lab in labs])
    tau = float(np.nextafter(P[clean, -1].max(), 2))
    onset = np.array([lab["onset_line"] for lab in labs])
    hit = np.where(P[:, -1] >= tau, np.argmax(P >= tau, axis=1), -1)
    found = ~clean & (hit >= onset)
    missed = ~clean & ~found

    def name(i: int) -> str:
        lab = labs[i]
        src = "" if lab["sample_source"] == "analytic" else f"{lab['sample_source']} "
        return f"{src}{lab['sample_category']}, {lab['pixel_size_nm']:g} nm/px, {CLASS[lab['degradation_class']]}"

    groups = (("clean scans: no alarm wanted", np.flatnonzero(clean)[np.argsort(-P[clean, -1])]),
              (f"damaged, found ({found.sum()})", np.flatnonzero(found)[np.argsort((hit - onset)[found])]),
              (f"damaged, missed ({missed.sum()}): highest p_deg stays below the alarm level",
               np.flatnonzero(missed)[np.argsort(-P[missed, -1])]))

    fig = plt.figure(figsize=(21, 14), facecolor="white")
    grid = fig.add_gridspec(4, 3, width_ratios=[2.5, 0.75, 0.75], left=0.17, right=0.985, top=0.93, bottom=0.05,
                            wspace=0.16, hspace=0.3)
    ax = fig.add_subplot(grid[:, 0])
    row, ticks, tick_names = 0, [], []
    for title, idx in groups:
        ax.text(0, row - 0.2, title, fontsize=11, fontweight="bold", color=INK, va="bottom")
        row += 1
        for i in idx:
            ax.imshow(P[i][None, :], cmap=RAMP, vmin=0, vmax=1, aspect="auto", extent=(0, P.shape[1], row + 0.4, row - 0.4))
            if not clean[i]:
                ax.plot([onset[i]] * 2, [row - 0.4, row + 0.4], color=INK, lw=2)
                ax.plot(onset[i], row - 0.5, marker="v", color=INK, ms=6, clip_on=False)
            if hit[i] >= 0:
                ax.plot([hit[i]] * 2, [row - 0.4, row + 0.4], color=ORANGE, lw=2.5)
            note = (f"max {P[i, -1]:.2f}" + ("  sets the alarm level" if P[i, -1] == P[clean, -1].max() else "")
                    if clean[i] else f"alarm {hit[i] - onset[i]:+d} lines" if found[i] else f"max {P[i, -1]:.2f}")
            ax.text(P.shape[1] + 12, row, note, fontsize=8.5, color=INK, va="center")
            ticks.append(row)
            tick_names.append(name(i))
            row += 1
        row += 0.6
    ax.set_ylim(row - 0.6, -1.2)
    ax.set_xlim(0, P.shape[1] + 190)
    ax.set_yticks(ticks, tick_names, fontsize=8.5, color=INK)
    ax.set_xticks(range(0, 1025, 128))
    ax.set_xlabel("scan line (time runs left to right)", color=INK2)
    ax.tick_params(colors=INK2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(handles=[Line2D([], [], color=INK, lw=2, marker="v", ms=6, label="true onset of the tip change"),
                       Line2D([], [], color=ORANGE, lw=2.5, label="alarm: p_deg reaches the alarm level"),
                       Line2D([], [], color="#9dc8f7", lw=7, label="p_deg low"),
                       Line2D([], [], color="#0e3d7e", lw=7, label="p_deg high (0 to 1)")],
              loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=4, frameon=False, fontsize=9.5)

    picks = [(int(np.flatnonzero(clean)[np.argmax(P[clean, -1])]), "Clean scan with the highest p_deg: it sets the alarm level"),
             (int(groups[1][1][0]), "Found quickly"),
             (int(groups[2][1][0]), "Missed although noticed: p_deg rises at the onset, stays below the level"),
             (int(groups[2][1][-1]), "Missed, not noticed at all")]
    lines = np.arange(P.shape[1])
    for k, (i, title) in enumerate(picks):
        a, b = fig.add_subplot(grid[k, 1]), fig.add_subplot(grid[k, 2])
        img = res[i][2] - np.median(res[i][2], axis=1, keepdims=True)
        a.imshow(img, cmap="afmhot", vmin=np.quantile(img, 0.01), vmax=np.quantile(img, 0.995), aspect="auto")
        a.set_title(f"{title}\n{name(i)}", fontsize=9, color=INK, loc="left")
        b.fill_betweenx(lines, 0, 1, where=~res[i][1], color="#e4e4e4", lw=0, label="line without structure")
        b.plot(P[i], lines, color=BLUE, lw=2, label="p_deg")
        b.axvline(tau, color=INK2, lw=1, ls=(0, (4, 3)))
        b.text(tau, 1023, f"alarm level {tau:.2f} ", fontsize=8, color=INK2, ha="right", va="bottom", rotation=90)
        for axis in (a, b):
            if not clean[i]:
                axis.axhline(onset[i], color=INK if axis is b else "white", lw=1.5)
            if hit[i] >= 0:
                axis.axhline(hit[i], color=ORANGE, lw=2)
            axis.set_ylim(P.shape[1], 0)
            axis.tick_params(colors=INK2, labelsize=8)
        if not clean[i]:
            b.text(0.02, onset[i] - 8, "true onset", fontsize=8, color=INK)
        if hit[i] >= 0:
            b.text(0.02, hit[i] + 30, "alarm", fontsize=8, color=INK)
        a.set_xticks([])
        a.set_ylabel("scan line", color=INK2, fontsize=8)
        b.set_xlim(0, 1.02)
        b.set_yticks([])
        b.set_xlabel("p_deg", color=INK2, fontsize=8)
        for s in b.spines.values():
            s.set_color("#d0d0d0")
        if k == 0:
            b.legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(f"A2 tip-event detector on the official validation scans: {found.sum()} of {(~clean).sum()} damaged scans "
                 f"found, {missed.sum()} missed; alarm level {tau:.3f} (just above the highest clean scan); model {MODEL.name}",
                 fontsize=13, color=INK, x=0.01, ha="left")
    out = Path(__file__).with_name("state_overview.png")
    fig.savefig(out, dpi=70)
    print(f"wrote {out}; tau {tau:.4f}, found {found.sum()}, missed {missed.sum()}")
    flat = [(name(i), round(float((~res[i][1]).mean()), 2), round(float(P[i, -1]), 2)) for i in np.flatnonzero(clean)]
    print("clean scans (share of lines without structure, max p_deg):", flat)
