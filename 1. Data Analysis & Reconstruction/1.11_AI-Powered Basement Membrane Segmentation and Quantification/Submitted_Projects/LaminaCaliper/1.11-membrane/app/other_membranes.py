"""Two ways to read a membrane that is ONE dark band instead of two dark lines (e.g. kidney).

core.py, separation.py are not changed. Both work on profiles taken across the traced line:
y(x) = brightness at offset x (nm) from the line; position i as in core.measure_lines.
"""
import numpy as np
from scipy import ndimage as ndi

import core
import separation as sep

EDGE_NM = (15.0, 150.0)      # an edge is looked for this far from the drawn line, on each side
SIDE_NM = 30.0               # brightness is averaged over this length on each side of an edge
ALONG_NM = 300.0             # profiles are averaged over this length of membrane first


def centre_on_band(img, px_nm, line, step_nm=80, reach_nm=80):
    """Move a hand-drawn line onto the middle of the dark band before measuring.

    The line is resampled every 80 nm; each point q with unit normal n moves to q + t* n,
    t* = argmin over |t| <= 80 nm of G(I)(q + t n),  G = Gaussian blur with sigma 20 nm;
    t* is then median-filtered over 5 neighbouring points.  Returns (x, y) in pixels.
    A drawn line more than 80 nm from the band is not rescued, and a darker structure within
    80 nm can capture it: look at the line after moving it.
    """
    line = np.asarray(line, float)
    s = core.arc_length(line)
    at = np.r_[np.arange(0, s[-1], step_nm / px_nm), s[-1]]
    q = np.c_[np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])]
    d = np.gradient(q, axis=0)
    n = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    smooth = ndi.gaussian_filter(np.asarray(img, float), 20 / px_nm)
    t = np.arange(-reach_nm / px_nm, reach_nm / px_nm + 0.5, 0.5)
    xy = q[:, None, :] + t[None, :, None] * n[:, None, :]
    values = ndi.map_coordinates(smooth, [xy[..., 1], xy[..., 0]], order=1, mode="nearest")
    best = ndi.median_filter(t[np.argmin(values, axis=1)], 5, mode="nearest")
    return q + best[:, None] * n


def inverted(img, px_nm, lines, step_nm=25):
    """The unchanged ruler on the negative image:  I'(q) = max(I) - I(q).

    Light zones of I become dark lines of I'. The result s_i = tR_i - tL_i is the distance between
    the centres of the two LIGHT zones beside the dark band, not the width of the band.
    """
    return core.measure_lines(img.max() - img, px_nm, lines, 200, step_nm)


def _steps(x, y, side):
    """Size of the dark-to-light step at every candidate edge e on one side (side = -1 or +1):

    J(e) = mean of y over 30 nm outside e  -  mean of y over 30 nm inside e,
    for 15 nm <= side * e <= 150 nm.   Returns (e, J) on the 1 nm grid.
    """
    k = int(SIDE_NM)
    mean = np.convolve(y, np.ones(k) / k, mode="valid")          # mean[j] covers x[j .. j+k-1]
    out = np.arange(EDGE_NM[0], EDGE_NM[1] + 1) * side
    i = np.searchsorted(x, out)
    before, after = mean[i - k], mean[i]                         # [e-k, e) and [e, e+k)
    return out, (after - before) if side > 0 else (before - after)


def _nearest_edge(e, j):
    """The band edge on one side: the candidate with smallest |e| among the local maxima of J that
    reach at least half of max J.  Returns (e, J) or None."""
    peak = np.flatnonzero((j[1:-1] >= j[:-2]) & (j[1:-1] >= j[2:]) & (j[1:-1] >= 0.5 * j.max())) + 1
    return (float(e[peak[0]]), float(j[peak[0]])) if len(peak) else None


def band_width(img, r, along_nm=ALONG_NM):
    """Width of the one dark band around every position of a ruler result r (version 3):

    Y_i(x) = mean of the profiles y_j(x) with line_j = line_i and |pos_j - pos_i| <= 150 nm;
    on each side e_side = the step of _steps() nearest the line that is a local maximum of J with
    J >= max J / 2;   w_i = e_right - e_left.   Accepted only if both J > 3 sigma_i,
    sigma_i = separation.point_noise at the position.
    Each value describes 300 nm of membrane, so sharp local changes are averaged away; a band
    narrower than 30 nm cannot be read. Returns dict(width, left, right (nm, NaN), used).
    """
    x = np.arange(r["x_nm"][0], r["x_nm"][-1] + 0.5, 1.0)
    pos, line = r["pos_um"] * 1000, r["line"]
    out = {k: np.full(len(r["used"]), np.nan) for k in ("width", "left", "right")}
    for i in range(len(r["used"])):
        near = (line == line[i]) & (np.abs(pos - pos[i]) <= along_nm / 2)
        if near.sum() * r["step_nm"] < along_nm / 2:
            continue
        y = np.interp(x, r["x_nm"], r["strip"][:, near].mean(axis=1))
        noise = sep.point_noise(img, int(r["xy"][i, 1]), int(r["xy"][i, 0]), r["px_nm"])
        left, right = _nearest_edge(*_steps(x, y, -1)), _nearest_edge(*_steps(x, y, 1))
        if left and right and min(left[1], right[1]) > sep.K_SIGMA * noise:
            out["left"][i], out["right"][i] = left[0], right[0]
            out["width"][i] = right[0] - left[0]
    out["used"] = ~np.isnan(out["width"])
    return out
