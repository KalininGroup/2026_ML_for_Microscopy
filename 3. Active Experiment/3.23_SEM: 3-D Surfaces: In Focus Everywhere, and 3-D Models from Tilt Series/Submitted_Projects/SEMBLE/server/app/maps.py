"""Per-pixel maps of a reconstruction: height and working-distance previews, colour ranges and single-pixel values.

A result folder holds height_um.npy and focus_wd_mm.npy (one value per pixel, see INTERFACES.md). This module
turns them into what the viewer shows. It only reads the two npy files, so it works for old runs and jobs too.
"""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np

# Colour stops sampled from matplotlib (17 each), so the server needs no matplotlib.
# Height: viridis (low = dark purple, high = yellow). Working distance: turbo, one step per recorded frame
# (short distance = high point = red, long distance = low point = blue). The two never look alike.
VIRIDIS = [[68, 1, 84], [72, 24, 106], [71, 45, 123], [66, 64, 134], [59, 82, 139], [51, 99, 141], [44, 114, 142],
           [38, 130, 142], [33, 145, 140], [31, 160, 136], [40, 174, 128], [63, 188, 115], [94, 201, 98],
           [132, 212, 75], [173, 220, 48], [216, 226, 25], [253, 231, 37]]
TURBO = [[48, 18, 59], [64, 64, 162], [70, 107, 227], [66, 148, 255], [40, 188, 235], [24, 221, 194], [50, 242, 152],
         [109, 254, 98], [164, 252, 60], [205, 236, 52], [238, 207, 58], [253, 172, 52], [251, 126, 33], [235, 80, 14],
         [208, 47, 5], [169, 22, 1], [122, 4, 3]]


def _ramp(t, stops):
    """RGB float of t in [0, 1] on a list of colour stops."""
    st = np.asarray(stops, np.float32)
    pos = np.linspace(0, 1, len(st))
    return np.stack([np.interp(t, pos, st[:, c]) for c in range(3)], axis=-1)


def palette(n):
    """n ordered colours for the working distance levels, sorted by ascending distance. The shortest distance (the
    highest point) is red, the longest (the lowest) blue, the steps in between follow turbo, so the map reads like a
    stepped height map and neighbouring frames still differ. The darkest ends of turbo are left out. uint8 (n, 3)."""
    t = np.full(1, 0.5) if n == 1 else 0.92 - 0.84 * np.arange(n) / (n - 1)
    return np.round(_ramp(t, TURBO)).astype(np.uint8)


def hexes(rgb):
    return ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in rgb]


MAX_LEVELS = 40


def wd_levels(path: Path, all_wds=None):
    """The working distances the legend lists, sorted ascending (short distance = high point).
    all_wds: the working distances of every frame that was recorded. With it the legend lists every frame, used or
    not. Without it, only the distinct values found in focus_wd_mm.npy. A map with more than 40 values is cut into
    40 equal steps."""
    if all_wds is not None and len(all_wds):
        u = np.unique(np.round(np.asarray(all_wds, np.float64), 5))
    else:
        a = np.asarray(load(path), np.float32)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return []
        u = np.unique(a)
    if len(u) > MAX_LEVELS:
        u = np.linspace(float(u[0]), float(u[-1]), MAX_LEVELS)
    return [float(v) for v in u]


def _index_of(x, lv):
    """Index of the nearest level for every value of x (NaN goes to level 0, callers mask it)."""
    lv = np.asarray(lv, np.float64)
    xs = np.nan_to_num(np.asarray(x, np.float64), nan=lv[0])
    if len(lv) == 1:
        return np.zeros(xs.shape, dtype=int)
    i = np.searchsorted(lv, xs).clip(1, len(lv) - 1)
    return np.where(np.abs(xs - lv[i - 1]) <= np.abs(lv[i] - xs), i - 1, i)


def wd_legend(path: Path, all_wds=None):
    """One entry per level: its working distance (mm), colour and the share of pixels that have it (0 = unused)."""
    lv = wd_levels(path, all_wds)
    if not lv:
        return []
    a = np.asarray(load(path), np.float64)
    ok = np.isfinite(a)
    counts = np.bincount(_index_of(a[ok], lv), minlength=len(lv))
    share = counts / max(int(ok.sum()), 1)
    cols = hexes(palette(len(lv)))
    return [{"mm": round(v, 5), "color": c, "share": round(float(s), 4)} for v, c, s in zip(lv, cols, share)]


def colour_levels(x, levels):
    """RGB uint8 of x, each pixel taking the colour of its nearest level. NaN is black."""
    x = np.asarray(x, np.float64)
    rgb = palette(len(levels))[_index_of(x, levels)]
    rgb[~np.isfinite(x)] = 0
    return rgb


def height_range(a):
    """1st and 99th percentile of a height map: the range its preview is coloured with and the legend shows."""
    a = np.asarray(a, np.float64)
    if not np.isfinite(a).any():
        return 0.0, 1.0
    lo, hi = np.nanpercentile(a, [1, 99])
    return float(lo), float(max(hi, lo + 1e-9))


def hillshade(h):
    """Soft shading from the slope of a height map, light from the upper left, as on a relief map. The height is
    rescaled so the steepest 1% of slopes sit at about 55 degrees whatever the pixel size. Float (H, W), 0 to 1."""
    h = np.nan_to_num(np.asarray(h, np.float32), nan=float(np.nanmedian(h)) if np.isfinite(h).any() else 0.0)
    gy, gx = np.gradient(h)
    s99 = float(np.percentile(np.hypot(gx, gy), 99)) or 1.0
    gx, gy = gx * (1.5 / s99), gy * (1.5 / s99)
    az, el = np.deg2rad(315.0), np.deg2rad(45.0)
    # surface normal (-gx, -gy, 1) dotted with the light direction; image rows run downwards
    lx, ly, lz = np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), np.sin(el)
    return np.clip((-gx * lx - gy * ly + lz) / np.sqrt(1 + gx * gx + gy * gy), 0, 1)


def height_rgb(h, lo=None, hi=None, shade=True):
    """The height preview: viridis over [lo, hi] (default: 1st to 99th percentile), darkened on slopes facing away
    from the light so the shape shows. A flat area keeps about 92% of its colour. NaN is black. uint8 RGB."""
    h = np.asarray(h, np.float64)
    if lo is None or hi is None:
        lo, hi = height_range(h)
    t = np.clip((h - lo) / max(hi - lo, 1e-12), 0, 1)
    rgb = _ramp(np.nan_to_num(t), VIRIDIS)
    if shade:
        rgb *= (0.72 + 0.28 * hillshade(h))[..., None]
    rgb = np.round(rgb).astype(np.uint8)
    rgb[~np.isfinite(h)] = 0
    return rgb


def height_preview_png(folder: Path, cache_name: str = "height_shaded.png") -> Path | None:
    """Height preview of height_um.npy, written next to it on first use (old runs get the new colours too)."""
    npy = folder / "height_um.npy"
    if not npy.is_file():
        return None
    png = folder / cache_name
    if png.is_file() and png.stat().st_mtime >= npy.stat().st_mtime:
        return png
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(height_rgb(np.asarray(load(npy), np.float64))).save(buf, format="PNG", compress_level=1)
    tmp = png.with_suffix(".tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(png)
    return png


@lru_cache(maxsize=32)
def _load(path: str, mtime: float):
    return np.load(path, mmap_mode="r")


def load(path: Path):
    return _load(str(path), path.stat().st_mtime)


def range_of(path: Path, digits: int):
    """1st and 99th percentile of an npy map, [lo, hi], the same range its preview is coloured with."""
    try:
        a = np.asarray(load(path), np.float64)
    except (OSError, ValueError):
        return None
    if not np.isfinite(a).any():
        return None
    lo, hi = height_range(a)
    return [round(lo, digits), round(hi, digits)]


def wd_preview_png(folder: Path, all_wds=None, cache_name: str = "wd_steps.png") -> Path | None:
    """Discrete colour preview of focus_wd_mm.npy (one colour per working distance), written next to it on first
    use. None if there is no such map."""
    npy = folder / "focus_wd_mm.npy"
    if not npy.is_file():
        return None
    png = folder / cache_name
    if png.is_file() and png.stat().st_mtime >= npy.stat().st_mtime:
        return png
    from PIL import Image
    levels = wd_levels(npy, all_wds)
    if not levels:
        return None
    buf = io.BytesIO()
    Image.fromarray(colour_levels(np.asarray(load(npy), np.float64), levels)).save(buf, format="PNG", compress_level=1)
    tmp = png.with_suffix(".tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(png)
    return png


def pixel(folder: Path, x: int, y: int):
    """Values at column x, row y. None if the position is outside the maps."""
    h = load(folder / "height_um.npy")
    if not (0 <= y < h.shape[0] and 0 <= x < h.shape[1]):
        return None
    out = {"x": x, "y": y, "height_um": _num(h[y, x])}
    wd_path = folder / "focus_wd_mm.npy"
    if wd_path.is_file():
        out["focus_wd_mm"] = _num(load(wd_path)[y, x])
    return out


def _num(v):
    v = float(v)
    return round(v, 6) if np.isfinite(v) else None


def frame_wds_of_run(run_dir: Path):
    """Working distances (mm) of the focus stack of a bench run, from its meta.json. The last recorded frame is the
    scored grab at the median working distance, not part of the stack. None if the run has no meta.json."""
    import json
    try:
        frames = json.loads((run_dir / "meta.json").read_text())["frames"]
    except (OSError, ValueError, KeyError):
        return None
    wds = [f.get("wd_mm") for f in frames[:-1] if f.get("wd_mm") is not None]
    return wds or None


def frame_wds_of_job(out_dir: Path):
    import json
    try:
        return json.loads((out_dir / "frame_wds.json").read_text()) or None
    except (OSError, ValueError):
        return None
