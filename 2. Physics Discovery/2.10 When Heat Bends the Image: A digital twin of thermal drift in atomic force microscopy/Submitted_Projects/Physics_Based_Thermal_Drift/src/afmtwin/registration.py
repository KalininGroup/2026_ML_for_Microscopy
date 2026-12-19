"""Classical, image-only drift estimation and correction (the baseline).

1. Line-level each frame (removes z drift + tilt), register frame n against frame n-1 by
   phase cross-correlation (sub-pixel), and accumulate the shifts -> lateral offset of every
   frame relative to frame 0.
2. Vertical offset: median height difference between consecutive raw frames over their
   registered overlap, accumulated.
3. Within-frame correction assumes a constant drift velocity per frame, estimated from the
   neighbouring frames' offsets (central difference): the standard linear drift model.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import shift as nd_shift
from skimage.registration import phase_cross_correlation

from .scan import line_level


def register_sequence(frames, cfg, upsample: int = 20):
    """Return offsets (n_frames x 3, nm) of each frame relative to frame 0.
    Sign convention matches the drift: a feature at x in frame 0 appears at x + dx."""
    n = len(frames)
    off = np.zeros((n, 3))
    win = np.outer(np.hanning(frames[0].shape[0]), np.hanning(frames[0].shape[1]))
    lev = []
    for f in frames:
        g = line_level(f)
        lev.append((g - g.mean()) * win)  # taper edges: avoids the bias of the static border
    def pcc(a, b):
        s, _, _ = phase_cross_correlation(lev[a], lev[b], upsample_factor=upsample, normalization=None)
        return np.asarray(s, float)

    steps = []
    for i in range(1, n):
        # shift that registers moving (i) onto reference (i-1); feature displacement = -shift
        cands = [pcc(i - 1, i)]
        if i >= 2:
            cands.append(pcc(i - 2, i) - steps[-1])   # path through frame i-2
            cands.append(steps[-1])                   # constant-velocity prior
        s = np.median(np.array(cands), axis=0) if len(cands) == 3 else cands[0]
        steps.append(s)
        dy, dx = -s[0] * cfg.px_nm, -s[1] * cfg.px_nm
        # z: compare raw frames over overlap after aligning frame i back onto frame i-1
        aligned = nd_shift(frames[i], s, order=1, mode="constant", cval=np.nan)
        m = int(np.ceil(np.abs(s).max())) + 2
        diff = (aligned - frames[i - 1])[m:-m, m:-m]
        dz = np.nanmedian(diff) if np.isfinite(diff).any() else 0.0
        off[i] = off[i - 1] + [dx, dy, dz]
    return off


def frame_mid_times(t_starts, cfg):
    return np.asarray(t_starts) + 0.5 * cfg.frame_time


def linear_within_frame(offsets, t_mid, pixel_times):
    """Per-pixel drift estimate under the constant-velocity-per-frame model.
    offsets: (n,3) frame offsets; pixel_times: list of (N,N) arrays. Returns list of (N,N,3)."""
    n = len(offsets)
    out = []
    for i in range(n):
        lo, hi = max(i - 1, 0), min(i + 1, n - 1)
        v = (offsets[hi] - offsets[lo]) / max(t_mid[hi] - t_mid[lo], 1e-9)
        dt = pixel_times[i] - t_mid[i]
        out.append(offsets[i][None, None, :] + dt[..., None] * v[None, None, :])
    return out
