"""Phase 3 figure: WHY the alarm fired, one validation scan per class.

    .\\py.cmd scripts\\phase3_explain.py

Each scan is streamed line by line through CombinedDetector, exactly as in scoring.
Left: the image with the true onset and our alarm line. Right: the two evidences the
detector keeps per line (spike alarm, network) and the alarm threshold. The alarm
fires on the first line where either evidence crosses the threshold.
Needs results/metrics.json (run evaluate.py first) for the threshold.
Writes results/figures/phase3_alarm_examples.png.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.detectors import CombinedDetector
from tipdet.evaluation import blind_info
from tipdet.io import CLASS_NAMES, load_manifest, load_scan, typical_example

SPIKE, NETWORK = "#f47230", "#00b894"          # same colours as the trade-off figure
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
FLOOR = -6.0                                    # evidence axis is clipped here
PIXEL = {0: 1.0, 1: 1.0, 2: 5.0, 3: 1.0, 4: 5.0}


def main():
    tau = json.loads((paths.RESULTS / "metrics.json").read_text())["combined"]["train_tau_from_train"]["tau"]
    threshold = float(np.log(tau / (1.0 - tau)))             # p_deg = sigmoid(evidence)
    entries = load_manifest("val")
    fig, axes = plt.subplots(5, 2, figsize=(12, 15), gridspec_kw={"width_ratios": [1, 1.5]})
    for row, cls in enumerate((1, 2, 3, 4, 0)):
        entry = typical_example(entries, cls, PIXEL[cls])
        trace, retrace = load_scan(entry)
        detector = CombinedDetector(blind_info(entry))
        p = np.array([detector.step(y, trace[y], retrace[y])[0] for y in range(trace.shape[0])])
        evidence = np.clip(np.array(detector.explain), FLOOR, None)
        hits = np.flatnonzero(p >= tau)
        alarm = int(hits[0]) if hits.size else None
        onset = entry["label"]["onset_line"]
        lines = np.arange(p.size)

        ax = axes[row, 0]
        level = trace - np.median(trace, axis=1, keepdims=True)
        lo, hi = np.percentile(level, [1, 99.5])
        ax.imshow(level, cmap="gray", vmin=lo, vmax=hi, aspect="auto")
        if onset >= 0:
            ax.axhline(onset, color="#257de0", lw=1.5)
            ax.text(8, onset - 8, f"true onset: line {onset}", color="#257de0", fontsize=9, va="bottom",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        if alarm is not None:
            ax.axhline(alarm, color="#ec4647", lw=1.5, ls=(0, (4, 3)))
            ax.text(1016, alarm + 8, f"alarm: line {alarm}", color="#ec4647", fontsize=9, va="top", ha="right",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        ax.set_ylabel("scan line", color=INK2)
        ax.set_title(f"{CLASS_NAMES[cls].replace('_', ' ')}  ({entry['pixel_size_nm']:g} nm/px, {entry['scan_id']})",
                     loc="left", fontsize=10, color=INK)
        ax.tick_params(colors=INK2, length=0)

        ax = axes[row, 1]
        ax.plot(lines, evidence[:, 1], color=NETWORK, lw=2, label="network evidence")
        ax.plot(lines, evidence[:, 0], color=SPIKE, lw=1.2, label="spike evidence")
        ax.axhline(threshold, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(8, threshold + 0.15, "alarm threshold", color=INK2, fontsize=9, ha="left", va="bottom")
        if onset >= 0:
            ax.axvline(onset, color="#257de0", lw=1.5)
        if alarm is not None:
            ax.axvline(alarm, color="#ec4647", lw=1.5, ls=(0, (4, 3)))
        if alarm is None:
            verdict = "no alarm (correct)" if cls == 0 else "missed"
        elif cls == 0 or alarm < onset:
            verdict = f"false alarm at line {alarm}"
        else:
            source = "spike" if evidence[alarm, 0] >= evidence[alarm, 1] else "network"
            verdict = f"alarm {alarm - onset} line(s) after onset, raised by the {source} alarm"
        ax.set_title(verdict, loc="left", fontsize=10, color=INK)
        ax.set_xlim(0, p.size - 1)
        ax.set_ylim(FLOOR, max(float(evidence.max()), threshold) + 1.5)
        ax.set_ylabel("evidence (0 = clean-scan level)", color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=INK2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        if row == 0:
            ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right", ncol=2)
        if row == 4:
            ax.set_xlabel("scan line", color=INK2)
    fig.suptitle("Why the alarm fired: blue = true onset, red dashed = our alarm", x=0.01, ha="left",
                 fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(paths.FIGURES / "phase3_alarm_examples.png", dpi=110)
    print("saved", paths.FIGURES / "phase3_alarm_examples.png")


if __name__ == "__main__":
    main()
