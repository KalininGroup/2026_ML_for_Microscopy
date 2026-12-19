"""Phase 4 figure: blind tip reconstruction before and after the alarm.

    .\\py.cmd scripts\\phase4_tip_reconstruction.py

For one public bead scan per damage type (validation or training; nothing is fitted here), the tip shape is estimated twice with
Villarrubia's blind reconstruction (tipdet.reconstruct.blind_tip): from the lines before
our alarm and from the lines after it. Only the image is used; the true tips (rebuilt
from the labels with the organizers' simulator) are drawn next to the estimates for
comparison only.

Blind reconstruction learns the tip from features that are sharper than the tip, so it
needs such features: bead scenes are used here. Gratings and pores (flat tops, wide pits)
tell it nothing, which is a property of the method, not of this code.

Alarm lines come from results/runs/combined_*.npz (run evaluate.py first).
Writes results/figures/phase4_tip_reconstruction.png and results/phase4_tip_reconstruction.md.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.io import CLASS_NAMES, load_manifest, load_scan
from tipdet.reconstruct import blind_tip, combine_channels, flatten
from simulator.tips import CLASSES, tip_kernel, tip_schedule

WORK_PITCH_NM = 5.0        # the tip is reconstructed on a 5 nm grid
HALF_WIDTH = 9             # +-45 nm of tip
DEPTH_SHOWN_NM = 25.0
WIDTH_DEPTH_NM = 5.0
PRE, POST, TRUE_PRE, TRUE_POST = "#257de0", "#f47230", "#9c9c9c", "#191919"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def coarsen(image, factor):
    """Block maximum: keeps every peak while moving to a coarser grid."""
    if factor == 1:
        return image
    ny, nx = (image.shape[0] // factor) * factor, (image.shape[1] // factor) * factor
    return image[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor).max(axis=(1, 3))


def width_at_depth(u, profile, depth):
    """Full width of a tip profile `depth` nm below its apex (linear interpolation)."""
    centre = len(u) // 2
    edges = []
    for step in (-1, 1):
        i = centre
        while 0 <= i + step < len(u) and profile[i + step] > -depth:
            i += step
        if not 0 <= i + step < len(u):
            return float("inf")                              # never gets that deep inside the window
        a, b = profile[i], profile[i + step]
        edges.append(u[i] + (u[i + step] - u[i]) * (a + depth) / (a - b))
    return float(edges[1] - edges[0])


def pick_scan(entries, alarms, cls):
    """The bead scan of this class with a correct alarm and the most lines on its shorter side."""
    best = None
    for entry in entries:
        label = entry["label"]
        alarm = alarms[entry["scan_id"]]
        if (label["degradation_class"] != cls or label["sample_category"] != "beads"
                or alarm < label["onset_line"]):
            continue
        room = min(alarm, entry["n_lines"] - alarm) * entry["pixel_size_nm"]     # nm of image on the shorter side
        if best is None or room > best[2]:
            best = (entry, alarm, room)
    return best


def main():
    entries, alarms = [], {}
    for split in ("val", "train"):
        entries += load_manifest(split)
        saved = np.load(paths.RESULTS / "runs" / f"combined_{split}.npz")
        for scan_id, p in zip(saved["scan_id"].tolist(), saved["p_deg"]):
            hits = np.flatnonzero(p > 0.5)
            alarms[scan_id] = int(hits[0]) if hits.size else -1

    fig, axes = plt.subplots(4, 4, figsize=(15, 14), gridspec_kw={"width_ratios": [1.25, 1.5, 1, 1]})
    table = ["# Phase 4 - blind tip reconstruction (public bead scans)", "",
             f"Width of the tip along the scan line, {WIDTH_DEPTH_NM:g} nm below its apex. The blind estimate "
             "is an outer bound, so it can only be wider than the true tip, never narrower; before "
             f"the alarm it is also limited by the {WORK_PITCH_NM:g} nm grid it is computed on.", "",
             "| Scan | Damage type | Alarm line | Estimated before | Estimated after | True before | True after |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    fine = np.arange(-45, 46) * 1.0                          # 1 nm grid for the true widths
    u = np.arange(-HALF_WIDTH, HALF_WIDTH + 1) * WORK_PITCH_NM
    for row, cls in enumerate((1, 2, 3, 4)):
        picked = pick_scan(entries, alarms, cls)
        if picked is None:
            for ax in axes[row]:
                ax.axis("off")
            continue
        entry, alarm, _ = picked
        label = entry["label"]
        trace, retrace = load_scan(entry)
        factor = max(1, int(round(WORK_PITCH_NM / entry["pixel_size_nm"])))
        level = flatten(combine_channels(trace, retrace))
        noise = 1.4826 * np.median(np.abs((trace - retrace) - np.median(trace - retrace))) / np.sqrt(2.0)
        margin = HALF_WIDTH * factor                       # lines whose tip footprint crosses the alarm
        regions = {"before": (33, alarm - margin), "after": (alarm + margin, level.shape[0])}
        estimates = {name: blind_tip(coarsen(level[a:b], factor), HALF_WIDTH, threshold=3.0 * noise)
                     for name, (a, b) in regions.items()}
        schedule = tip_schedule(CLASSES[cls], label["onset_line"], n_lines=entry["n_lines"], **label["tip_params"])
        truth = {"before": tip_kernel(schedule[0], WORK_PITCH_NM, HALF_WIDTH).astype(float),
                 "after": tip_kernel(schedule[-1], WORK_PITCH_NM, HALF_WIDTH).astype(float)}
        widths = [width_at_depth(u, estimates[name][HALF_WIDTH], WIDTH_DEPTH_NM) for name in ("before", "after")]
        widths += [width_at_depth(fine, tip_kernel(state, 1.0, 45).astype(float)[45], WIDTH_DEPTH_NM)
                   for state in (schedule[0], schedule[-1])]
        table.append(f"| {entry['scan_id']} | {CLASS_NAMES[cls].replace('_', ' ')} | {alarm} | "
                     + " | ".join(f"{w:.0f} nm" for w in widths) + " |")

        ax = axes[row, 0]
        lo, hi = np.percentile(level, [1, 99.5])
        ax.imshow(level, cmap="gray", vmin=lo, vmax=hi, aspect="auto")
        for (a, b), colour in ((regions["before"], PRE), (regions["after"], POST)):
            ax.plot([-22, -22], [a, b], color=colour, lw=7, solid_capstyle="butt", clip_on=False)
        ax.axhline(alarm, color="#ec4647", lw=1.5, ls=(0, (4, 3)))
        ax.set_xlim(0, level.shape[1] - 1)
        ax.set_title(f"{CLASS_NAMES[cls].replace('_', ' ')} ({entry['scan_id']}, {entry['pixel_size_nm']:g} nm/px)",
                     loc="left", fontsize=10, color=INK)
        ax.set_ylabel("scan line", color=INK2, labelpad=14)
        ax.tick_params(colors=INK2, length=0, pad=12)

        ax = axes[row, 1]
        ax.plot(u, truth["before"][HALF_WIDTH], color=TRUE_PRE, lw=2, ls=(0, (4, 3)), label="true tip before")
        ax.plot(u, truth["after"][HALF_WIDTH], color=TRUE_POST, lw=2, ls=(0, (4, 3)), label="true tip after")
        ax.plot(u, estimates["before"][HALF_WIDTH], color=PRE, lw=2, marker="o", ms=4, label="estimated before the alarm")
        ax.plot(u, estimates["after"][HALF_WIDTH], color=POST, lw=2, marker="o", ms=4, label="estimated after the alarm")
        ax.set_ylim(-DEPTH_SHOWN_NM, 1.5)
        ax.set_title("tip profile along the scan line (apex at 0, pointing up)", loc="left", fontsize=10, color=INK)
        ax.set_ylabel("height (nm)", color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=INK2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        if row == 0:
            fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=9.5, labelcolor=INK,
                       loc="upper right", ncol=4, bbox_to_anchor=(0.995, 0.975))
        if row == 3:
            ax.set_xlabel("distance from the apex (nm)", color=INK2)

        extent = (u[0], u[-1], u[-1], u[0])
        for ax, shape, title in ((axes[row, 2], estimates["after"], "estimated after the alarm"),
                                 (axes[row, 3], truth["after"], "true tip after the onset")):
            ax.imshow(np.maximum(shape, -DEPTH_SHOWN_NM), cmap="Blues_r", vmin=-DEPTH_SHOWN_NM, vmax=0, extent=extent)
            ax.set_title(title + " (top view)", loc="left", fontsize=10, color=INK)
            ax.tick_params(colors=INK2, length=0)
            if row == 3:
                ax.set_xlabel("nm", color=INK2)
    fig.suptitle("Blind tip reconstruction: the tip shape read from the image alone, from the lines before "
                 "(blue bar) and after (orange bar) our alarm (red dashes)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(paths.FIGURES / "phase4_tip_reconstruction.png", dpi=110)
    (paths.RESULTS / "phase4_tip_reconstruction.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    main()
