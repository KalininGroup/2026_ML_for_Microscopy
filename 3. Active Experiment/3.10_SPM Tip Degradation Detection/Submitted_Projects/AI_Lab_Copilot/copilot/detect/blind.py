"""Challenge 3.10 submission in one command: the organisers' `blind_submit.py`, unchanged, with our alarm and its own level.

    set AUBURN_ROOT to the extracted challenge package (the folder that holds code/ and data/), then in this repository:
    python -m copilot.detect.blind                       # data/blind_test -> predictions.csv
    python -m copilot.detect.blind --split val           # data/gated/val  -> predictions_val.csv, scored against the public labels

Beside the CSV it draws predictions.png (predictions_val.png): the damage probability of each scan over its lines, the alarm line and the
named kind of damage; with --split val also the true onset. Without matplotlib the picture is skipped; the CSV never depends on it.

The level is 0.5, also the default of `blind_submit.py`: the detector rescales its probability so that the level of the model file
becomes 0.5 (`submission.rescale`).
See README.md in this folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from copilot.official.scoring import AUBURN_ROOT, _setup_path, summary  # first: sets the DLL folder on Windows

from copilot.detect.submission import LEVEL, SubmissionDetector

DETECTOR = "copilot.detect.submission:SubmissionDetector"
KINDS = ("no damage", "blunting", "fracture", "double tip", "debris")  # degradation classes 0 to 4
_SCORES: list[list[float]] = []  # p_deg per line, one list per scan in the order blind_submit runs them


class _Recorded(SubmissionDetector):
    """`SubmissionDetector` that also keeps its p_deg per line for the picture; what it returns is unchanged."""

    def __init__(self, scan_info: dict) -> None:
        super().__init__(scan_info)
        _SCORES.append([])

    def step(self, y, row_trace, row_retrace):
        p, probs = super().step(y, row_trace, row_retrace)
        _SCORES[-1].append(float(p))
        return p, probs


def _labels(split: str) -> dict:
    return {e["scan_id"]: e for e in json.loads(
        (AUBURN_ROOT / "data" / "release" / split / f"manifest_{split}.json").read_text())}


def picture(predictions: Path, scores: list[list[float]], png: Path, labels: dict | None = None) -> None:
    """One small panel per scan: p_deg over the lines, the level, the alarm line (red) and, from labels, the true onset (green)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with predictions.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(scores), (len(rows), len(scores))
    cols = 10
    fig, axs = plt.subplots(-(-len(rows) // cols), cols, figsize=(2.0 * cols, 1.9 * -(-len(rows) // cols)),
                            sharey=True, squeeze=False, layout="constrained")
    for ax, row, p in zip(axs.flat, rows, scores):
        ax.plot(p, lw=1, color="#2a6fb0")
        ax.axhline(LEVEL, color="0.6", lw=0.8, ls=":")
        onset = int(row["onset_line"])
        title = f"{row['scan_id']}\nalarm: " + (f"{KINDS[int(row['predicted_class'])]}, line {onset}" if onset >= 0 else "none")
        if onset >= 0:
            ax.axvline(onset, color="#c0392b", lw=1.2)
        if labels:
            lab = labels[row["scan_id"]]
            true_onset = lab["onset_line"] if lab["degradation_class"] else None
            title += f"\ntrue: {KINDS[lab['degradation_class']]}" + (f", line {true_onset}" if true_onset is not None else "")
            if true_onset is not None:
                ax.axvline(true_onset, color="#1e8449", lw=1.2, ls="--")
        ax.set_title(title, fontsize=7)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=6)
    for ax in axs.flat[len(rows):]:
        ax.axis("off")
    fig.suptitle("Tip alarm, simulated scans: damage probability over the scan lines (dotted: alarm level 0.5; red: alarm line"
                 + ("; green dashed: true onset)" if labels else "; predictions only, no truth)"), fontsize=10)
    fig.savefig(png, dpi=110)
    plt.close(fig)


def report(predictions: Path, split: str) -> dict:
    """The organisers' metrics for a predictions CSV of a labelled split (no reconstruction: the CSV has none)."""
    import numpy as np
    from evaluation import metrics
    labels = _labels(split)
    lines = {e["scan_id"]: e["n_lines"] for e in json.loads(
        (AUBURN_ROOT / "data" / "gated" / split / "manifest.json").read_text())}
    records = []
    with predictions.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            p = np.zeros(lines[row["scan_id"]])
            if int(row["onset_line"]) >= 0:
                p[int(row["onset_line"]):] = 1.0
            lab = labels[row["scan_id"]]
            records.append({"scan_id": row["scan_id"], "degradation_class": lab["degradation_class"],
                            "onset_line": lab["onset_line"], "n_lines": p.size, "p_deg": p,
                            "final_class_probs": np.array([float(row[f"p_class_{c}"]) for c in range(5)])})
    return dict(metrics.score_scans(records, LEVEL), detector=DETECTOR, split=split)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("train", "val"), help="a public split instead of data/blind_test")
    parser.add_argument("--out", type=Path, help="CSV to write (default predictions.csv, or predictions_<split>.csv)")
    parser.add_argument("--limit", type=int, default=0, help="only the first scans, for a quick test")
    args = parser.parse_args()
    scans = AUBURN_ROOT / "data" / ("gated/" + args.split if args.split else "blind_test")
    out = args.out or Path(f"predictions_{args.split}.csv" if args.split else "predictions.csv")
    if not (scans / "manifest.json").is_file():
        parser.error(f"no manifest.json in {scans}; set AUBURN_ROOT to the extracted challenge package")
    _setup_path()
    from evaluation import blind_submit
    print(f"alarm level {LEVEL}, scans from {scans}", flush=True)
    blind_submit.main(["--detector", "copilot.detect.blind:_Recorded", "--manifest", str(scans / "manifest.json"), "--scans", str(scans),
                       "--out", str(out), "--tau", repr(LEVEL), "--limit", str(args.limit)])
    if args.split:
        print(summary(report(out, args.split)))
    png = out.with_suffix(".png")
    try:  # the CSV is written; the picture must never break it
        picture(out, sys.modules["copilot.detect.blind"]._SCORES, png, _labels(args.split) if args.split else None)
        print(f"picture: {png}")
    except Exception as e:
        print(f"no picture ({type(e).__name__}: {e}); {out} is complete")


if __name__ == "__main__":
    main()
