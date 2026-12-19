"""Phase 3 trade-off: how much faster would we detect if we tolerated more false alarms?

    .\\py.cmd scripts\\phase3_tradeoff.py

Uses the per-line p_deg curves saved by evaluate.py (results/runs/). For each detector
the threshold is set on the 30 clean TRAINING scans so that exactly k of them would
alarm (k = 0, 1, 2, ...), and the detection latency is then measured on the 40 damaged
VALIDATION scans, which played no part in choosing anything. The official rule allows
5 % false alarms, i.e. k = 1 of 30.
Writes results/phase3_tradeoff.md and results/figures/phase3_tradeoff.png.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.io import load_manifest

# name in results/runs, label, colour (fixed order: colour follows the detector)
DETECTORS = (("organizer_baseline", "Organizers' baseline", "#257de0"),
             ("spike", "Spike alarm only", "#f47230"),
             ("cnn", "Network only", "#00b894"),
             ("combined", "Combined (ours)", "#6a4ce2"))
MAX_K = 8
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def load(name, split):
    entries = load_manifest(split)
    saved = np.load(paths.RESULTS / "runs" / f"{name}_{split}.npz")
    p = dict(zip(saved["scan_id"].tolist(), saved["p_deg"]))
    curves = np.array([p[e["scan_id"]] for e in entries])
    cls = np.array([e["label"]["degradation_class"] for e in entries])
    onset = np.array([e["label"]["onset_line"] for e in entries])
    return curves, cls, onset


def latencies(curves, onset, tau):
    """Official latency per damaged scan: flag - onset, or n_lines - onset if premature or missed."""
    n_lines = curves.shape[1]
    hit = curves >= tau
    flag = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    valid = flag >= onset
    return np.where(valid, flag - onset, n_lines - onset), valid, (flag >= 0) & ~valid


def main():
    rows, curves_out = [], {}
    for name, label, _ in DETECTORS:
        train, cls_t, _ = load(name, "train")
        val, cls_v, onset_v = load(name, "val")
        peaks = np.sort(train[cls_t == 0].max(axis=1))[::-1]          # clean training peaks, highest first
        series = []
        for k in range(MAX_K + 1):
            tau = np.nextafter(peaks[k], np.inf)                      # just above the (k+1)-th peak: k alarms
            lat, valid, premature = latencies(val[cls_v > 0], onset_v[cls_v > 0], tau)
            false_val = int((val[cls_v == 0].max(axis=1) >= tau).sum())
            series.append((k, tau, lat.mean(), np.median(lat), int(valid.sum()), int(premature.sum()), false_val))
            rows.append(f"| {label} | {k} of {(cls_t == 0).sum()} | {tau:.4f} | {false_val} of {(cls_v == 0).sum()} | "
                        f"{int(valid.sum())} / {int(premature.sum())} / {int((~valid).sum() - premature.sum())} | "
                        f"{lat.mean():.1f} | {np.median(lat):.1f} |")
        curves_out[name] = np.array(series)

    text = ["# Phase 3 - latency versus false alarms", "",
            "Threshold set on the clean TRAINING scans so that k of them alarm; latency measured on the "
            "40 damaged VALIDATION scans. The official limit is 5 % (k = 1 of 30).", "",
            "| Detector | Clean training scans allowed to alarm | tau | Clean validation scans alarming | "
            "Valid / premature / missed (val) | Latency mean (val) | Latency median (val) |",
            "|" + " --- |" * 7, *rows, ""]
    (paths.RESULTS / "phase3_tradeoff.md").write_text("\n".join(text), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax, column, title in ((axes[0], 2, "Mean latency on validation (lines)"),
                              (axes[1], 3, "Median latency on validation (lines)")):
        ax.axvline(1, color=INK2, lw=1, ls=(0, (4, 3)))
        for name, label, colour in DETECTORS:
            data = curves_out[name]
            ax.plot(data[:, 0], data[:, column], color=colour, lw=2, marker="o", ms=5,
                    markeredgecolor="white", markeredgewidth=1, label=label)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Clean training scans allowed to false-alarm (of 30)", color=INK2)
        ax.set_ylim(0, None)
        ax.set_xticks(range(MAX_K + 1))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=INK2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].text(1.15, axes[0].get_ylim()[1] * 0.04, "official limit (5 %)", color=INK2, fontsize=9, va="bottom")
    axes[1].legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
    fig.suptitle("Detection latency versus false-alarm budget (threshold set on training scans)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(paths.FIGURES / "phase3_tradeoff.png", dpi=150)
    print("\n".join(text[4:]))


if __name__ == "__main__":
    main()
