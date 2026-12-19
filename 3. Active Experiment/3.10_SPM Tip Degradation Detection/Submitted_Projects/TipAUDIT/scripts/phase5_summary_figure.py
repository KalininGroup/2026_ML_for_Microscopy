"""Phase 5 headline figure: how quickly damaged validation scans are caught.

    .\\py.cmd scripts\\phase5_summary_figure.py

Left: share of the 40 damaged validation scans whose alarm came within N lines after the
true onset (alarms before the onset and scans without an alarm never count as caught).
Right: scans caught per damage type, ours next to the organizers' baseline.
Uses the per-line outputs saved by evaluate.py (results/runs) and each detector's
threshold from the training scans (results/metrics.json).
Writes results/figures/phase5_summary.png and results/phase5_summary.md.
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
from tipdet.io import CLASS_NAMES, load_manifest

INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
DETECTORS = [  # key in metrics.json, label, colour, line width
    ("combined", "ours: both alarms together", "#6a4ce2", 2.6),
    ("spike", "spike alarm alone", "#f47230", 1.6),
    ("cnn", "network alone", "#00b894", 1.6),
    ("organizer_baseline", "organizers' baseline", INK2, 1.6),
]
WITHIN = (1, 3, 10, 30, 100, 300)


def delays(name, entries, metrics):
    """Lines between true onset and alarm per damaged scan; inf if premature or missed."""
    tau = metrics[name]["val_tau_from_train"]["tau"]
    runs = np.load(paths.RESULTS / "runs" / f"{name}_val.npz")
    p_deg = dict(zip(runs["scan_id"], runs["p_deg"]))
    out = {}
    for entry in entries:
        onset = entry["label"]["onset_line"]
        if onset < 0:
            continue
        hits = np.flatnonzero(p_deg[entry["scan_id"]] >= tau)
        late = int(hits[0]) - onset if hits.size else -1
        out[entry["scan_id"]] = float(late) if late >= 0 else np.inf
    return out


def tidy(ax):
    ax.tick_params(colors=INK2, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    metrics = json.loads((paths.RESULTS / "metrics.json").read_text())
    entries = load_manifest("val")
    cls = {e["scan_id"]: e["label"]["degradation_class"] for e in entries}
    late = {key: delays(key, entries, metrics) for key, *_ in DETECTORS}
    n = len(late["combined"])

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    grid = np.arange(1, 1001)
    rows = []
    for key, label, colour, width in DETECTORS:
        values = np.array(list(late[key].values()))
        share = np.array([(values <= g).mean() for g in grid])
        left.plot(grid, 100 * share, color=colour, lw=width, label=label, drawstyle="steps-post")
        rows.append((label, [int((values <= w).sum()) for w in WITHIN], int(np.isfinite(values).sum())))
    left.set_xscale("log")
    left.set_xlim(1, 1000)
    left.set_ylim(0, 100)
    left.set_xticks([1, 3, 10, 30, 100, 300, 1000], ["1", "3", "10", "30", "100", "300", "1000"])
    left.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    left.minorticks_off()
    left.set_xlabel("lines after the true onset", color=INK2)
    left.set_title(f"Share of the {n} damaged validation scans caught within N lines", loc="left", fontsize=11, color=INK)
    left.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="upper left")
    tidy(left)

    ours = [sum(np.isfinite(v) for s, v in late["combined"].items() if cls[s] == c) for c in range(1, 5)]
    base = [sum(np.isfinite(v) for s, v in late["organizer_baseline"].items() if cls[s] == c) for c in range(1, 5)]
    x = np.arange(4)
    for offset, counts, colour, label in ((-0.2, base, INK2, "organizers' baseline"), (0.2, ours, "#6a4ce2", "ours")):
        right.bar(x + offset, counts, width=0.36, color=colour, label=label)
        for xi, count in zip(x + offset, counts):
            right.text(xi, count + 0.2, str(count), ha="center", va="bottom", fontsize=10, color=INK)
    right.set_xticks(x, [CLASS_NAMES[c].replace("_", "\n") for c in range(1, 5)])
    right.set_ylim(0, 11.5)
    right.set_yticks([0, 5, 10])
    right.set_title("Scans caught per damage type (10 of each)", loc="left", fontsize=11, color=INK)
    right.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.0))
    tidy(right)
    fig.tight_layout()
    fig.savefig(paths.FIGURES / "phase5_summary.png", dpi=120)

    lines = ["# Damaged validation scans caught within N lines of the true onset", "",
             f"{n} damaged validation scans, thresholds from the training scans. An alarm before the onset "
             "never counts as caught.", "",
             "| Detector | " + " | ".join(f"within {w}" for w in WITHIN) + " | caught at all |",
             "| --- |" + " ---: |" * (len(WITHIN) + 1)]
    for label, counts, total in rows:
        lines.append(f"| {label} | " + " | ".join(str(c) for c in counts) + f" | {total} |")
    lines += ["", "Caught per damage type (10 scans each): ours " +
              ", ".join(f"{CLASS_NAMES[c].replace('_', ' ')} {ours[c - 1]}" for c in range(1, 5)) +
              "; organizers' baseline " +
              ", ".join(f"{CLASS_NAMES[c].replace('_', ' ')} {base[c - 1]}" for c in range(1, 5)) + ".", ""]
    (paths.RESULTS / "phase5_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
