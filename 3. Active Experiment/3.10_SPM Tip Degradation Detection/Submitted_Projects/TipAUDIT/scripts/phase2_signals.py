"""Phase 2: which per-line health signals separate "before onset" from "after onset"?

    .\\py.cmd scripts\\phase2_signals.py

Training scans only (validation stays untouched). Writes
    results/phase2_feature_ranking.md / .json
    results/figures/phase2_ranking.png
    results/figures/phase2_signals_class{1..4}_*.png

How a signal is scored
----------------------
Each signal is turned into the simplest possible causal alarm, in three flavours:

    spike     this line's value against all earlier lines            (sudden events)
    level5    median of the last 5 lines against lines older than 15  (short shifts)
    level20   median of the last 20 lines against lines older than 50 (slow drifts)

"Against" means: subtract the median of those earlier lines and divide by their
spread (MAD). The alarm threshold is set so that only 1 of the 30 CLEAN training
scans crosses it anywhere along its length (the official 5 % false-alarm rule).

"Caught within W lines" = share of damaged scans where the alarm fires between the
true onset and W lines later, and did NOT already fire before the onset (a premature
alarm costs as much as a miss).
"""

import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import features, paths
from tipdet.io import CLASS_NAMES, load_manifest, load_scan, typical_example

HORIZONS = (3, 10, 30, 100)
MODES = {"spike": (1, 0), "level5": (5, 10), "level20": (20, 30)}  # (recent lines, guard lines)
SKIP = 3  # first lines have no line-to-line history yet
SHORT = {1: "blunting", 2: "fracture", 3: "double tip", 4: "debris"}
TOP_ROWS = 30


def _features_of(entry):
    trace, retrace = load_scan(entry)
    return features.scan_features(trace, retrace)


def feature_cube(entries, workers):
    """(n_scans, n_lines, n_features), cached under data/cache/ (not in git)."""
    code = hashlib.sha256(Path(features.__file__).read_bytes()).hexdigest()[:12]
    ids = [e["scan_id"] for e in entries]
    cache = paths.REPO / "data" / "cache" / f"features_{entries[0]['split']}_{code}.npz"
    if cache.is_file():
        with np.load(cache) as saved:
            if list(saved["scan_id"]) == ids:
                return saved["cube"]
    with ProcessPoolExecutor(workers) as pool:
        cube = np.array(list(pool.map(_features_of, entries)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, scan_id=ids, cube=cube)
    return cube


def causal_scores(job):
    """|z| per line, feature and mode for one scan: (n_modes, n_lines, n_features).
    Lines before the first possible onset score 0."""
    values, floors, start = job
    n_lines, n_features = values.shape
    out = np.zeros((len(MODES), n_lines, n_features))
    for m, (recent_lines, guard) in enumerate(MODES.values()):
        for y in range(start, n_lines):
            history = values[SKIP:y + 1 - recent_lines - guard]
            centre = np.median(history, axis=0)
            spread = np.maximum(1.4826 * np.median(np.abs(history - centre), axis=0), floors)
            recent = np.median(values[y + 1 - recent_lines:y + 1], axis=0)
            out[m, y] = np.abs(recent - centre) / spread
    return out


def rank(entries, cube, workers):
    labels = [e["label"] for e in entries]
    classes = np.array([l["degradation_class"] for l in labels])
    onsets = np.array([l["onset_line"] for l in labels])
    pixel = np.array([l["pixel_size_nm"] for l in labels])
    n_lines = cube.shape[1]
    start = int(0.1 * n_lines) + 1
    # Spread floor: a tenth of the typical healthy spread of each signal, so a
    # perfectly constant stretch cannot turn a tiny change into a huge score.
    early = cube[:, SKIP:100, :]
    floors = 0.1 * np.median(1.4826 * np.median(np.abs(early - np.median(early, axis=1, keepdims=True)), axis=1),
                             axis=0) + 1e-9
    with ProcessPoolExecutor(workers) as pool:
        scores = np.array(list(pool.map(causal_scores, [(cube[i], floors, start) for i in range(len(entries))])))
    clean = np.flatnonzero(classes == 0)
    damaged = np.flatnonzero(classes > 0)
    allowed = int(np.floor(0.05 * clean.size + 1e-12))
    rows = []
    for f, name in enumerate(features.FEATURE_NAMES):
        for m, mode in enumerate(MODES):
            a = scores[:, m, :, f]
            threshold = float(np.sort(a[clean].max(axis=1))[::-1][allowed])
            premature = np.array([a[i, start:onsets[i]].max() > threshold if onsets[i] > start else False
                                  for i in damaged])
            row = {"signal": name, "mode": mode, "threshold": threshold,
                   "premature": float(premature.mean())}
            for horizon in HORIZONS:
                caught = np.array([a[i, onsets[i]:onsets[i] + horizon + 1].max() > threshold
                                   for i in damaged]) & ~premature
                entry = {"all": float(caught.mean())}
                for c in range(1, 5):
                    entry[CLASS_NAMES[c]] = float(caught[classes[damaged] == c].mean())
                for p in (1.0, 5.0):
                    entry[f"{p:g}nm"] = float(caught[pixel[damaged] == p].mean())
                row[f"within_{horizon}"] = entry
            rows.append(row)
    rows.sort(key=lambda r: -(r["within_10"]["all"] + r["within_100"]["all"]))
    return rows


def ranking_outputs(rows):
    def pct(v):
        return f"{100 * v:.0f} %"
    lines = ["# Phase 2: which signals react to the onset?", "",
             "Produced by `.\\py.cmd scripts\\phase2_signals.py` on the 150 training scans "
             "(30 clean, 30 per damage class). Validation scans are not used.", "",
             "Each signal is used **alone** as a simple alarm. The threshold lets 1 of the 30 clean "
             "scans false-alarm. A cell is the share of damaged scans caught within that many lines "
             "of the true onset, not counting scans where the alarm had already fired too early.", "",
             "Modes: `spike` = this line against all earlier lines; `level5` / `level20` = median of "
             "the last 5 / 20 lines against older lines.", "",
             f"## Top {TOP_ROWS} of {len(rows)} (signal, mode) pairs", "",
             "| Signal | Mode | Within 3 | Within 10 | Within 30 | Within 100 | Blunting (100) | "
             "Fracture (10) | Double tip (10) | Debris (10) | 1 nm/px (100) | 5 nm/px (100) | Fired too early |",
             "|" + " --- |" * 13]
    for r in rows[:TOP_ROWS]:
        lines.append(
            f"| `{r['signal']}` | {r['mode']} | " + " | ".join(pct(r[f'within_{h}']['all']) for h in HORIZONS)
            + f" | {pct(r['within_100']['gradual_blunting'])} | {pct(r['within_10']['abrupt_fracture'])}"
            f" | {pct(r['within_10']['double_tip'])} | {pct(r['within_10']['debris_pickup'])}"
            f" | {pct(r['within_100']['1nm'])} | {pct(r['within_100']['5nm'])} | {pct(r['premature'])} |")
    lines.append("")
    (paths.RESULTS / "phase2_feature_ranking.md").write_text("\n".join(lines), encoding="utf-8")
    (paths.RESULTS / "phase2_feature_ranking.json").write_text(json.dumps(rows, indent=1) + "\n")

    top = rows[:TOP_ROWS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 10), sharey=True)
    for ax, horizon in zip(axes, (10, 100)):
        grid = np.array([[r[f"within_{horizon}"][CLASS_NAMES[c]] for c in range(1, 5)] for r in top])
        image = ax.imshow(100 * grid, cmap="viridis", vmin=0, vmax=100, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(4):
                ax.text(j, i, f"{100 * grid[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="w" if grid[i, j] < 0.6 else "k")
        ax.set_xticks(range(4), [SHORT[c] for c in range(1, 5)], rotation=30)
        ax.set_title(f"caught within {horizon} lines of onset")
    axes[0].set_yticks(range(len(top)), [f"{r['signal']} ({r['mode']})" for r in top], fontsize=8)
    fig.colorbar(image, ax=axes, shrink=0.5, label="% of damaged training scans caught by this signal alone")
    fig.suptitle("Each signal used alone as an alarm (1 of 30 clean scans allowed to false-alarm)")
    fig.savefig(paths.FIGURES / "phase2_ranking.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    order = []
    for r in rows:
        if r["signal"] not in order:
            order.append(r["signal"])
    return order


def running_reference(signal, guard=10, warmup=60):
    """Causal band a detector would compare against: median +/- 3 spreads of all
    values older than `guard` lines."""
    centre = np.full(signal.size, np.nan)
    spread = np.full(signal.size, np.nan)
    for y in range(warmup + guard, signal.size):
        history = signal[:y + 1 - guard]
        centre[y] = np.median(history)
        spread[y] = 1.4826 * np.median(np.abs(history - centre[y]))
    return centre, spread


def signal_figures(entries, cube, order, top=8):
    index = {e["scan_id"]: i for i, e in enumerate(entries)}
    names = order[:top]
    for cls in range(1, 5):
        fig, axes = plt.subplots(top, 2, figsize=(15, 2.0 * top), sharex=True)
        for col, pixel_size in enumerate((1.0, 5.0)):
            entry = typical_example(entries, cls, pixel_size)
            label = entry["label"]
            for row, name in enumerate(names):
                ax = axes[row, col]
                signal = cube[index[entry["scan_id"]], :, features.FEATURE_NAMES.index(name)]
                centre, spread = running_reference(signal)
                lines = np.arange(signal.size)
                ax.fill_between(lines, centre - 3 * spread, centre + 3 * spread, color="0.85",
                                label="normal range from earlier lines")
                ax.plot(lines[3:], signal[3:], lw=0.6, color="tab:blue", label="signal")
                ax.axvline(label["onset_line"], color="red", ls="--", lw=1.2, label="true onset")
                if label["first_observable_line"] > label["onset_line"]:
                    ax.axvline(label["first_observable_line"], color="orange", ls=":", lw=1.2,
                               label="first visible")
                lo, hi = np.percentile(signal[3:], [0.5, 99.5])
                # Never clip what happens right at the onset out of view.
                near = signal[label["onset_line"] - 1:label["onset_line"] + 4]
                lo, hi = min(lo, near.min()), max(hi, near.max())
                pad = 0.15 * (hi - lo) + 1e-9
                ax.set_ylim(lo - pad, hi + pad)
                ax.set_ylabel(name, fontsize=8)
                if row == 0:
                    ax.set_title(f"{entry['scan_id']}  {entry['sample_category']}  {pixel_size:g} nm/px  "
                                 f"onset y0={label['onset_line']}", fontsize=9)
                    ax.legend(fontsize=7, ncol=4, loc="upper left")
            axes[-1, col].set_xlabel("scan line y")
        fig.suptitle(f"Class {cls}: {CLASS_NAMES[cls]} - the {top} best-ranked signals on two typical scans")
        fig.tight_layout()
        fig.savefig(paths.FIGURES / f"phase2_signals_class{cls}_{CLASS_NAMES[cls]}.png", dpi=100)
        plt.close(fig)


def main():
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(12, (os.cpu_count() or 2) - 2))
    entries = load_manifest("train")
    cube = feature_cube(entries, workers)
    print("feature cube:", cube.shape, "finite:", bool(np.isfinite(cube).all()))
    rows = rank(entries, cube, workers)
    order = ranking_outputs(rows)
    signal_figures(entries, cube, order)
    print((paths.RESULTS / "phase2_feature_ranking.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
