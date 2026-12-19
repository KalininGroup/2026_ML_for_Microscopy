#!/usr/bin/env python3
"""Stream blinded AFMROW01 (.afmr) scans line-by-line and write a predictions CSV.

Designed for the Challenge 3.10 blinded test branch: contains no scoring code,
no ground-truth labels, and depends only on the causal row streamer.

Example:
    python code/evaluation/blind_submit.py \
        --detector evaluation.baseline:BaselineDetector \
        --manifest data/blind_test/manifest.json \
        --scans data/blind_test \
        --out predictions.csv \
        --tau 0.5
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.harness import N_CLASSES
from evaluation.row_container import open_rows

CSV_COLUMNS = [
    "scan_id",
    "file",
    "sha256",
    "degraded",
    "predicted_class",
    "onset_line",
    "p_deg_max",
    "p_class_0",
    "p_class_1",
    "p_class_2",
    "p_class_3",
    "p_class_4",
]


def load_factory(spec: str):
    module, _, name = spec.partition(":")
    if not name:
        raise ValueError("--detector must look like package.module:ClassName")
    return getattr(importlib.import_module(module), name)


def run_blind_scan(factory, scan_path: Path, entry: dict, tau: float) -> dict:
    with open_rows(scan_path, entry, master=None) as stream:
        ny, _ = stream.shape
        detector = factory(dict(stream.info))
        p_deg = np.empty(ny, dtype=np.float64)
        probs = np.empty((ny, N_CLASSES), dtype=np.float64)
        for _ in range(ny):
            y, trace, retrace = stream.next_line()
            p_deg[y], probs[y] = stream.submit(y, detector.step(y, trace, retrace))

    hits = np.flatnonzero(p_deg >= tau)
    if hits.size > 0:
        degraded = 1
        onset_line = int(hits[0])
        final_probs = probs[-1]
        # Pick the highest-probability degraded class (1..4) when flagged degraded.
        predicted_class = int(1 + np.argmax(final_probs[1:]))
    else:
        degraded = 0
        onset_line = -1
        final_probs = probs[-1]
        predicted_class = 0

    return {
        "scan_id": entry["scan_id"],
        "file": entry["file"],
        "sha256": entry["sha256"],
        "degraded": degraded,
        "predicted_class": predicted_class,
        "onset_line": onset_line,
        "p_deg_max": f"{float(p_deg.max()):.6f}",
        "p_class_0": f"{float(final_probs[0]):.6f}",
        "p_class_1": f"{float(final_probs[1]):.6f}",
        "p_class_2": f"{float(final_probs[2]):.6f}",
        "p_class_3": f"{float(final_probs[3]):.6f}",
        "p_class_4": f"{float(final_probs[4]):.6f}",
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--detector", required=True, help="Importable detector as package.module:ClassName")
    parser.add_argument("--manifest", default="data/blind_test/manifest.json", help="Blinded scan manifest JSON")
    parser.add_argument("--scans", default="data/blind_test", help="Directory containing blinded .afmr scans")
    parser.add_argument("--out", default="predictions.csv", help="Output CSV path")
    parser.add_argument("--tau", type=float, default=0.5, help="Detection threshold tau in [0, 1]")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of scans for smoke tests")
    args = parser.parse_args(argv)

    if not 0.0 <= args.tau <= 1.0:
        raise ValueError("--tau must be in [0, 1]")

    entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.limit > 0:
        entries = entries[: args.limit]
    if not entries:
        raise ValueError("Manifest contains no scans")

    factory = load_factory(args.detector)
    scans_dir = Path(args.scans)
    rows = []
    for entry in entries:
        rows.append(run_blind_scan(factory, scans_dir / entry["file"], entry, args.tau))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    n_deg = sum(int(r["degraded"]) for r in rows)
    print(f"Wrote {len(rows)} predictions ({n_deg} flagged degraded) to {out_path}")


if __name__ == "__main__":
    main()
