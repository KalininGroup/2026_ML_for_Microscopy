"""Manifests and scans for OFFLINE analysis and training only.

load_scan() returns the whole image. A detector must never call it: at
decision time it only gets rows through step(y, row_trace, row_retrace).
"""

import json

import numpy as np

from . import paths
from evaluation.row_container import open_rows  # organizers' streamer

CLASS_NAMES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")
SPLITS = ("train", "val")


def load_manifest(split):
    """One dict per scan: the public streaming entry plus a 'label' dict.

    entry            -> what the organizers' streamer needs (no labels inside)
    entry['label']   -> the ground-truth record (class, onset_line, tip_params, ...)
    """
    gated = json.loads((paths.CHALLENGE / "data" / "gated" / split / "manifest.json").read_text())
    labels = json.loads(
        (paths.CHALLENGE / "data" / "release" / split / f"manifest_{split}.json").read_text())
    by_id = {e["scan_id"]: e for e in labels}
    return [dict(e, split=split, label=by_id[e["scan_id"]]) for e in gated]


def public_entry(entry):
    """The entry without our added keys, exactly as the streamer expects it."""
    return {k: v for k, v in entry.items() if k not in ("label", "split")}


def load_scan(entry):
    """Decode one practice scan fully: (trace, retrace), float32 (n_lines, n_columns)."""
    public = public_entry(entry)
    path = paths.CHALLENGE / "data" / "gated" / entry["split"] / entry["file"]
    trace = np.empty((entry["n_lines"], entry["n_columns"]), dtype=np.float32)
    retrace = np.empty_like(trace)
    dummy = (0.0, np.array([1.0, 0.0, 0.0, 0.0, 0.0]))
    with open_rows(path, public) as rows:
        for _ in range(entry["n_lines"]):
            y, a, b = rows.next_line()
            trace[y], retrace[y] = a, b
            rows.submit(y, dummy)
    return trace, retrace


def typical_example(entries, cls, pixel_size):
    """A typical (not the easiest) scan of one class and pitch: the one whose labelled
    change (max_abs_D_nm) is the median among onsets in the middle of the image."""
    pool = [e for e in entries if e["label"]["degradation_class"] == cls
            and e["pixel_size_nm"] == pixel_size]
    middle = [e for e in pool if 250 <= e["label"]["onset_line"] <= 750]
    pool = sorted(middle or pool, key=lambda e: e["label"]["max_abs_D_nm"])
    return pool[len(pool) // 2]
