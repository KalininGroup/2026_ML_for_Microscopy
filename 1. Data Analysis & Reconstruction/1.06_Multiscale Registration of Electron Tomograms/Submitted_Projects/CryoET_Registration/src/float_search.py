"""Estimate XY, depth and yaw using native float32 volumes and image shifts."""

import json
import math
import sys
import time

import numpy as np
import scipy
from prepare import MAN, verify
from scipy import fft
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

# The CLI sets these once before running the search.
RAW = None
RUN = None
prior = {}
IDS = [f"{n:03d}" for n in range(1, 16) if n != 14]
SCALE = 1.1 / 4


def resize_high(data, step, shape, box):
    """Average before sampling the high-magnification stack on a centered grid."""
    data = ndi.uniform_filter(data.clip(48, 150).astype("f"), size=box)
    offset = ((np.array(data.shape) - 1) - (np.array(shape) - 1) * step / SCALE) / 2
    return ndi.affine_transform(
        data, np.eye(3) * step / SCALE, offset=offset, output_shape=shape, order=1
    )


def band(data, sigma_z, small, large):
    """Suppress the background, large particles and high-frequency noise."""
    a = ndi.gaussian_filter(data, (sigma_z, small, small))
    a -= ndi.gaussian_filter(data, (sigma_z, large, large))
    return np.tanh(a / max(1.5 * a.std(), 1e-6))


def window_std(data, window):
    var = ndi.uniform_filter(data * data, window) - ndi.uniform_filter(data, window) ** 2
    return np.sqrt(var.clip(min=1e-10))


def global_search(medium, reader):
    """Search all fully covered 9 x 75 x 75 windows on an 8 nm grid."""
    m = medium.clip(50, 140).reshape(75, 2, 561, 2, 561, 2).mean((1, 3, 5), dtype="f")
    m = band(m, 0.38, 0.52, 3.5)
    mh = fft.rfftn(m, workers=4)
    window = (9, 75, 75)
    std = window_std(m, window)[4:-4, 37:-37, 37:-37]
    points = {}
    for t in IDS:
        h = resize_high(reader(t), 2, window, 7)
        h = band(h, 0.38, 0.52, 3.5)
        h = (h - h.mean()) / h.std()
        corr = fft.irfftn(mh * fft.rfftn(h, m.shape, workers=4).conj(), m.shape, workers=4)
        valid = tuple(slice(0, i) for i in std.shape)
        score = corr[valid] / std / h.size
        peak = np.unravel_index(score.argmax(), score.shape)
        p = 2 * np.array(peak) + np.array(window) - 0.5
        points[t] = (p, float(score[peak]))
        print(t, "coarse zyx", p, round(points[t][1], 4), flush=True)
    return points


def seed(points):
    """Use a data-specific fit of ImageShift to XY only for weaker peaks."""
    shifts = {t: [*MAN[t]["image_shift_xy"], 1.0] for t in IDS}
    # This exploratory threshold separates the two ambiguous peaks for this field.
    strong = [t for t, (_, score) in points.items() if score >= 0.1]
    if len(strong) < 4:
        raise ValueError("Not enough peaks for a local ImageShift calibration")
    fit = np.linalg.lstsq(
        [shifts[t] for t in strong], [points[t][0][1:] for t in strong], rcond=None
    )[0]
    return {t: (points[t][0][1:] if t in strong else shifts[t] @ fit, t not in strong) for t in IDS}


def local_search(medium, t, yx, weak, reader):
    """ZNCC over a central slab of 7 x 145 x 145 voxels at 4 nm sampling.

    The 12 stronger coarse peaks for this field fall at z=8.5..24.5. Search
    z=3..47 to allow for partial overlap of the full high-magnification stack.
    Positive angle is clockwise in screen coordinates (x right, y down).
    """
    h = resize_high(reader(t), 1, (17, 145, 145), 5)
    h = band(h, 0.6, 0.75, 5)[5:12]
    y, x = np.rint(yx).astype(int)
    # The medium region extends 16 voxels beyond each side of the template.
    m = medium[:51, y - 88 : y + 89, x - 88 : x + 89].clip(48, 150).astype("f")
    if m.shape != (51, 177, 177):
        raise ValueError(f"Check border coverage for {t}")
    m = band(m, 0.6, 0.75, 5)
    std = window_std(m, h.shape)[3:-3, 72:-72, 72:-72]
    # First screen at the common small in-plane rotation seen in the trials.
    ht = ndi.rotate(h, 1, axes=(1, 2), reshape=False, order=1, mode="reflect")
    ht = (ht - ht.mean()) / ht.std()
    score = fftconvolve(m, ht[::-1, ::-1, ::-1], mode="valid") / std / ht.size
    z0 = np.unravel_index(score.argmax(), score.shape)[0]
    # At this depth compare small angles in half-degree steps, including zero.
    mf = fft.rfftn(m[z0 : z0 + 7], axes=(1, 2))
    best = None
    for angle in np.arange(-3, 3.01, 0.5):
        # scipy.ndimage.rotate uses counterclockwise positive angles in the image.
        ht = ndi.rotate(h, -angle, axes=(1, 2), reshape=False, order=1, mode="reflect")
        ht = (ht - ht.mean()) / ht.std()
        hf = fft.rfftn(ht, m.shape[1:], axes=(1, 2))
        c = fft.irfftn((mf * hf.conj()).sum(0), m.shape[1:])
        c = c[:33, :33] / std[z0] / ht.size
        iy, ix = np.unravel_index(c.argmax(), c.shape)
        if best is None or c[iy, ix] > best["score"]:
            best = {
                "x": int(x + ix - 16),
                "y": int(y + iy - 16),
                "z": int(z0 + 3),
                "angle": float(angle),
                "score": float(c[iy, ix]),
            }
            # Recompute the same score directly for a consistency check.
            roi = m[z0 : z0 + 7, iy : iy + 145, ix : ix + 145]
            direct = np.corrcoef(roi.ravel(), ht.ravel())[0, 1]
            if not np.isclose(direct, best["score"], atol=2e-5):
                raise ValueError("Inconsistent correlation")
    best["score"] = round(best["score"], 5)
    if weak:
        best["weak"] = True
    print(t, best, flush=True)
    return best


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def raw(ts, writable=False):
    r = MAN[ts]
    path = RAW / r["filename"]
    dims = (150, 1122, 1122) if ts == "014" else (68, 552, 552)
    assert tuple(r["shape_zyx"]) == dims and r["dtype"] == "<f4" and r["offset"] == 1024
    assert r["member"].endswith("_corrected_iter30.mrc") and path.stat().st_size == r["bytes"]
    return np.memmap(path, dtype="<f4", mode="c" if writable else "r", offset=1024, shape=dims)


def search_input(ts):
    # Retain the original clip thresholds in the viewer's intensity units.
    # No rounding, conversion to uint8, preview files or display LUT.
    data = np.add(raw(ts), np.float32(2.0), dtype=np.float32)
    data *= np.float32(64)
    assert data.dtype == np.float32
    return data


def matrix(p):
    a = math.radians(p["angle"])
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:3, :3] = SCALE * np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    center = (np.array(MAN["001"]["shape_zyx"]) - 1) / 2.0
    target = np.array([p[q] for q in ("z", "y", "x")])
    T[:3, 3] = target - T[:3, :3] @ center
    np.testing.assert_allclose(T @ np.r_[center, 1.0], np.r_[target, 1.0], atol=1e-10)
    np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3) * SCALE**2, atol=1e-12)
    return T


def run_search():
    t0 = time.perf_counter()
    assert set(MAN) == set(IDS + ["014", "stack", "xml"])
    assert all(MAN[t]["voxel_nm"] / MAN["014"]["voxel_nm"] == SCALE for t in IDS)
    for t in IDS + ["014"]:
        verify(RAW / MAN[t]["filename"], MAN[t])
    print("Inputs verified. Starting search.", flush=True)
    medium = search_input("014")
    coarse = global_search(medium, reader=search_input)
    starts = seed(coarse)
    print("Global elapsed (s)", time.perf_counter() - t0, flush=True)
    rows = {}
    for ts in IDS:
        start, weak = starts[ts]
        p = local_search(medium, ts, start, weak, reader=search_input)
        T = matrix(p)
        rows[ts] = {
            "coarse_center_zyx": coarse[ts][0].tolist(),
            "coarse_zncc": coarse[ts][1],
            "image_shift_used": weak,
            "seed_yx": start.tolist(),
            "x": p["x"],
            "y": p["y"],
            "z": p["z"],
            "angle_cw_deg": p["angle"],
            "zncc": p["score"],
            "T_zyx": T.tolist(),
        }
    dt = time.perf_counter() - t0
    write_json(
        RUN / "search.json",
        {
            "series": "G04_L15",
            "reference": "014",
            "data": "IsoNet corrected_iter30 float32",
            "scale": SCALE,
            "axis": "T_zyx @ [z_high,y_high,x_high,1] = [z_mid,y_mid,x_mid,1], zero-based voxel centers",
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "python": sys.version.split()[0],
            "search_seconds": dt,
            "rows": rows,
        },
    )
    print("Finished search (s)", dt, flush=True)

    prior.update(rows)
    return rows
