"""Fit one shared detector calibration to TS014, then evaluate fixed poses on 41 tilts."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from prepare import MAN, verify
from scipy import ndimage as ndi
from scipy import signal, sparse
from scipy.optimize import minimize

from float_search import raw, write_json


def initialize(data, output):
    """Calibrate once, before launching any per-field workers."""
    global theta, cs, ss, D0, R, P, O, detector, offsets
    for key in ("xml", "stack"):
        verify(data / MAN[key]["filename"], MAN[key])
    XML = data / MAN["xml"]["filename"]
    X = ET.parse(XML).getroot()

    def parm(n):
        p = np.array(X.findtext(n).split(), float)
        assert len(p) == 41
        return p

    theta = parm("Angles")
    assert X.findtext("UseTilt").split() == ["True"] * 41
    cs = np.cos(np.deg2rad(theta))
    ss = np.sin(np.deg2rad(theta))
    axis = np.deg2rad(parm("AxisAngle"))
    D0 = 561 + np.c_[parm("AxisOffsetX"), parm("AxisOffsetY")] / 40
    R = np.array([[[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]] for a in axis])
    P = np.array([[[c, 0, -s], [0, 1, 0]] for c, s in zip(cs, ss)])
    O = np.array([561.0, 561.0, 75.0])

    detector = np.memmap(
        data / MAN["stack"]["filename"], dtype="<f4", mode="r", shape=(41, 1122, 1122), offset=1024
    )
    offsets = calibrate(detector, output)


def read_image(a, j, uv, hy, hx):
    # detector[aligned_uv] with the origin at the projection of the patch centre
    m = R[j, ::-1, ::-1]
    origin = (D0[j] + R[j] @ uv)[::-1] - m @ [hy, hx]
    for i in (0, 2 * hy):
        for k in (0, 2 * hx):
            assert np.all((np.abs(m @ [i, k] + origin - 560.5)) < 558)
    return ndi.affine_transform(a, m, origin, output_shape=(2 * hy + 1, 2 * hx + 1), order=3)


def band(a):
    q = ndi.gaussian_filter(a, 0.85) - ndi.gaussian_filter(a, 4.0)
    return np.tanh(q / (q.std() * 2.5 + 1e-15)).astype("f8")


def window_sum(a, h, w):
    s = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]


def surface(a, b):
    # b is the measurement with an extra margin in both dimensions
    f = a - a.mean()
    numer = signal.correlate(b, f, mode="valid", method="fft")
    var = window_sum(b * b, *a.shape) - window_sum(b, *a.shape) ** 2 / a.size
    return numer / np.sqrt(np.sum(f * f) * np.maximum(var, 1.0e-18))


def peak(z, bound):
    k = len(z) // 2
    w = z[k - bound : k + bound + 1, k - bound : k + bound + 1]
    x0 = np.array(np.unravel_index(w.argmax(), w.shape))[::-1] - bound

    def cost(x):
        return -ndi.map_coordinates(z, (x[::-1] + k)[:, None], order=3)[0]

    r = minimize(cost, x0.astype(float), method="L-BFGS-B", bounds=[(-bound, bound)] * 2)
    return r.x, float(-r.fun)


def project_reference(v, j, sign=-1):
    # Fixed negative-X region in TS014. du is relative to the projection of [x=-220,z=-55].
    c = cs[j]
    s = ss[j] * sign
    hy = 315
    hx = int(108 * c)
    uv = np.array([-220 * c - 55 * s, 0.0])
    # Sum over z with linear interpolation along x, retaining detector pixel spacing.
    u = uv[0] + np.arange(-hx, hx + 1)
    x = 561 + (u[:, None] - (np.arange(150) - 75) * s) / c
    assert x.min() >= 0 and x.max() < 1121
    ids = x.astype("i4")
    f = x - ids
    col = (ids + np.arange(150) * 1122).ravel()
    row = np.repeat(np.arange(len(u)), 150)
    W = sparse.csr_matrix(
        (np.r_[1 - f.ravel(), f.ravel()].astype("f"), (np.r_[row, row], np.r_[col, col + 1])),
        shape=(len(u), 150 * 1122),
    )
    return (W @ v).T, uv, hy, hx


def calibrate(a, output):
    # Independent of the tested high poses: use the same remote patch for every field.
    v = np.ascontiguousarray(raw("014")[:, 246:877, :].transpose(0, 2, 1)).reshape(-1, 631)

    def task(j):
        ref, uv, hy, hx = project_reference(v, j)
        obs = read_image(a[j], j, uv, hy + 5, hx + 5)
        z = surface(band(ref)[9:-9, 9:-9], band(obs)[9:-9, 9:-9])
        xy, mx = peak(z, 2)
        assert mx >= z[5, 5] - 1e-7
        return {
            "j": j,
            "angle_deg": theta[j],
            "aligned_uv_offset": xy.tolist(),
            "ncc_initial": float(z[5, 5]),
            "ncc_calibrated": mx,
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        cal = list(pool.map(task, range(41)))
    rec = {
        "cal": cal,
        "stack": MAN["stack"]["sha256"],
        "xml": MAN["xml"]["sha256"],
        "convention": "p_detector = 561 + Warp_offset_A/40 + Rz(axis) @ ([cos(theta)*(x-561)-sin(theta)*(z-75),y-561]+offset_uv). Angles in 014 XML row order.",
    }
    write_json(output / "014_calibration.json", rec)
    print(
        "calibration median",
        np.median([q["ncc_initial"] for q in cal]),
        np.median([q["ncc_calibrated"] for q in cal]),
        "range",
        min(q["ncc_calibrated"] for q in cal),
        max(q["ncc_calibrated"] for q in cal),
        "offset range",
        np.min([q["aligned_uv_offset"] for q in cal], 0),
        np.max([q["aligned_uv_offset"] for q in cal], 0),
        flush=True,
    )
    return np.array([q["aligned_uv_offset"] for q in cal])


def prepare(t):
    """Prepare one TS; retain recent high projections for repeated XY/Z tests."""
    t = str(t).zfill(3)
    h = raw(t)
    assert h.shape == (68, 552, 552)
    centre = np.r_[(np.array(h.shape) - 1) / 2, 1.0]
    # Resample the high stack onto 19 planes at 4 nm spacing. Gaussian
    # smoothing in XY is delayed until the candidate magnification is known.
    hz = ndi.gaussian_filter1d(np.clip(h, -1.25, 0.34375), 1.42, axis=0)
    z = centre[0] + np.arange(-9, 10) / 0.275
    n = np.floor(z).astype(int)
    f = (z - n).astype("f")[:, None, None]
    planes = hz[n] * (1 - f) + hz[n + 1] * f

    @lru_cache(maxsize=2)
    def filtered(s):
        # Approx. 0.39 medium pixel low pass for each target XY sampling.
        return ndi.gaussian_filter(planes, (0.0, 0.39 / s, 0.39 / s))

    @lru_cache(maxsize=4)
    def projections(linear_tuple):
        xy = np.asarray(linear_tuple).reshape(2, 2)
        s = float(np.linalg.norm(xy[:, 0]))
        np.testing.assert_allclose(xy.T @ xy, s * s * np.eye(2), atol=1.0e-9)
        if np.linalg.det(xy) <= 0 or not 0.13749 <= s <= 0.55001:
            raise ValueError("Expected positive XY similarity at 0.5 to 2 times 0.275")
        # The largest aligned square covered by the rotated source at all z.
        inv = np.linalg.inv(xy)
        r = int(np.floor(centre[1] / np.max(np.sum(np.abs(inv), axis=1))))
        shape = (2 * r + 1, 2 * r + 1)
        xy0 = centre[1:3] - inv @ [r, r]
        v = np.stack(
            [
                ndi.affine_transform(u, inv, xy0, shape, order=1, mode="nearest")
                for u in filtered(round(s, 9))
            ]
        )
        v = np.ascontiguousarray(v.transpose(0, 2, 1)).reshape(-1, 2 * r + 1)
        res = []
        for j in range(41):
            # Detector rays u=cos(theta)*x - sin(theta)*z, v=y. March along
            # the 19 high planes, retaining only rays crossing every plane.
            hx = int(np.floor((r - 1) * cs[j] - 9 * abs(ss[j])))
            u = np.arange(-hx, hx + 1)[:, None]
            x = r + (u + ss[j] * np.arange(-9, 10)) / cs[j]
            assert hx >= 2 and x.min() >= 0 and x.max() < 2 * r
            ids = x.astype(np.int32)
            f = (x - ids).ravel()
            col = (ids + np.arange(19) * (2 * r + 1)).ravel()
            row = np.repeat(np.arange(len(u)), 19)
            weights = np.r_[1 - f, f].astype("f") / 19
            sampler = sparse.csr_matrix(
                (weights, (np.r_[row, row], np.r_[col, col + 1])), shape=(2 * hx + 1, len(v))
            )
            # Avoid excessive loss of support at small scales and large tilts.
            margin = min(8, max(1, hx // 3))
            img = band((sampler @ v).T)[margin:-margin, margin:-margin]
            res.append((img, r, hx, margin))
        return res

    return SimpleNamespace(
        t=t, detector=detector, offsets=offsets, centre=centre, projected=projections
    )


def _pose(context, T_zyx):
    T = np.asarray(T_zyx, float)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError("Expected finite 4x4 T_zyx")
    np.testing.assert_allclose(T[3], [0, 0, 0, 1], atol=1.0e-10)
    np.testing.assert_allclose(T[:3, 0], [0.275, 0, 0], atol=1.0e-9)
    np.testing.assert_allclose(T[0, :3], [0.275, 0, 0], atol=1.0e-9)
    centre = (T @ context.centre)[2::-1]
    uv = P @ (centre - O) + context.offsets
    return context.projected(tuple(T[1:3, 1:3].ravel())), uv


def _pair(ctx, projections, uv, j):
    h, hy, hx, m = projections[j]
    mat = R[j, ::-1, ::-1]
    xy = D0[j] + R[j] @ uv[j]
    corner = xy[::-1] - mat @ [hy, hx]
    extent = np.abs(mat) @ [hy, hx]
    if np.any(xy[::-1] - extent < 1) or np.any(xy[::-1] + extent > 1120):
        raise ValueError(f"TS014 detector footprint outside image at tilt {j}")
    obs = ndi.affine_transform(
        ctx.detector[j], mat, corner, (2 * hy + 1, 2 * hx + 1), order=1, prefilter=False
    )
    return h, band(obs)[m:-m, m:-m]


def example(context, T_zyx, j):
    """High reprojection, measured TS014 patch; arrays are bandpassed, same shape."""
    j = int(j)
    if not 0 <= j < 41:
        raise IndexError(j)
    return tuple(a.copy() for a in _pair(context, *_pose(context, T_zyx), j))


def evaluate(context, T_zyx, examples=False):
    """Score exactly T_zyx. Optional display indices are fixed before evaluation."""
    projections, uv = _pose(context, T_zyx)
    y = np.empty(41)
    views = {}
    for j in range(41):
        h, b = _pair(context, projections, uv, j)
        x = h - h.mean()
        z = b - b.mean()
        den = np.sqrt(np.sum(x * x) * np.sum(z * z))
        y[j] = np.sum(x * z) / den if den > 1.0e-14 else 0.0
        if examples and j in (5, 19, 33):
            views[str(j)] = {"high": h.tolist(), "measured": b.tolist()}
    result = {
        "ncc": y.tolist(),
        "mean": float(y.mean()),
        "median": float(np.median(y)),
        "n_positive": int(np.sum(y > 0)),
        "n_above_01": int(np.sum(y >= 0.1)),
        "n_above_02": int(np.sum(y >= 0.2)),
        "angles_deg": theta.tolist(),
        "neg_mean": float(y[theta < -12].mean()),
        "pos_mean": float(y[theta > 12].mean()),
        "central_mean": float(y[np.abs(theta) <= 12].mean()),
    }
    if examples:
        result["examples"] = views
    return result
