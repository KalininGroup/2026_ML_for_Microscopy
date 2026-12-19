"""Dataset access (via the starter's manifest reader) and fast scoring helpers."""

from pathlib import Path

import numpy as np
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, match_coordinates, pooled

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"


def load_split(name, split=None, noise_levels=None, max_groups=None):
    """Return list of (row, image, xy) for a prepared dataset."""
    ds = PREPARED / name
    rows = read_manifest(ds, split)
    if noise_levels is not None:
        rows = [r for r in rows if r["noise_level"] in noise_levels]
    if max_groups is not None:
        keep = sorted({r["group_id"] for r in rows})[:max_groups]
        rows = [r for r in rows if r["group_id"] in set(keep)]
    out = []
    for r in rows:
        image, xy = read_sample(ds, r)
        out.append((r, image, xy))
    return out


def score(pred_xy, ref_xy, tolerance=2.0):
    return localization_metrics(pred_xy, ref_xy, tolerance)


def summarise(metric_rows):
    p = pooled(metric_rows)
    return {k: p[k] for k in ["n_images", "tp", "fp", "fn", "precision", "recall", "f1", "mean_error_px"]}


__all__ = ["load_split", "score", "summarise", "match_coordinates", "PREPARED", "ROOT"]
