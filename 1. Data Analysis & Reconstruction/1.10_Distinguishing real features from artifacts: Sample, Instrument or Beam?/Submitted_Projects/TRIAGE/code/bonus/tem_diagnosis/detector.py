"""Detector defects, judged in two coordinate systems at once.

[new; astronomy dithering + camera sensor-fingerprint idea] A detector defect is sharp in its own frame AND not
predicted by another frame moved by the stage (it did not move with the specimen). A crystal lattice passes the
first test but not the second; a changed specimen passes the second but not the first.
(Logic validated in phase 1 as tools/series_tools.defects; re-implemented here on the package's alignment.)
"""
import numpy as np
from scipy.ndimage import median_filter

from .align import fshift
from .noise import SATURATED


def predicted(frames, s, k, ref):
    """Frame `ref` moved into frame k's camera coordinates by the alignment shifts s (stage log + refinement)."""
    d = s[k] - s[ref]
    return fshift(frames[ref].astype(np.float64), -d[0], -d[1])


def column_profile(frame):
    col = frame.mean(0)
    return col / median_filter(col, 5) - 1


def defects(frame, pred, t):
    """(hot pixel count, strongest column gain deviation) that are sharp in `frame` and not in `pred`.
    Returns also the boolean map of the hot pixels (cropped by t)."""
    f, p = frame[t:-t, t:-t].astype(np.float64), np.maximum(pred[t:-t, t:-t], 1.0)
    p = p * f.mean() / p.mean()
    m5 = median_filter(frame.astype(np.float64), 5)[t:-t, t:-t]
    own_hot = (f > 2 * m5 + 6 * np.sqrt(m5 + 1)) | (f >= SATURATED)
    hot_map = own_hot & (f > 2 * p + 4 * np.sqrt(p))
    own_col = column_profile(frame)[t:-t]
    colr = f.mean(0) / p.mean(0)
    pred_col = colr / np.median(colr) - 1
    col = float((np.minimum(np.abs(own_col), np.abs(pred_col)) * (np.sign(own_col) == np.sign(pred_col))).max())
    return int(hot_map.sum()), col, hot_map


def camera_fixed(maps):
    """Hot pixels flagged at the same camera position in at least two frames (a stuck pixel stays put while
    the stage moves the specimen)."""
    if len(maps) < 2:
        return 0
    stack = np.stack(maps)
    return int((stack.sum(0) >= 2).sum())
