"""Checks of one FIB-SEM label: against the layout every lamella image follows (checks 1-4), and against the image
(checks 5-7). T011, check 7 T029.

The layout (notebook 06): a vertical window of vacuum, bridged by the lamella, with the GIS as a thin strip on the
lamella's front edge, and background (bulk material) on both sides. Each check looks at one label, never at the
other labels of the image, and returns a `CheckResult`:
- `values`: named features, lengths in nm and areas in nm^2, so images of different pixel sizes compare;
- `map`: float32, same shape as the label, 0 where the label looks fine, above 0 on suspect pixels.

`regions(map, pixel_nm)` turns a map into the review list: connected suspect pixels, largest first.
Checks 1-4 read the label only; `image` is accepted so that every check has the same signature. Checks 5-7 compare
the label with the image: class appearance (`appearance`), boundaries on edges (`edges`) and cracks seen in the image
but not labelled (`unlabelled_cracks`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from hack.features.fibsem import BACKGROUND, CRACK, GIS, LAMELLA, VACUUM

EIGHT = ndi.generate_binary_structure(2, 2)


@dataclass
class CheckResult:
    values: dict[str, float]
    map: np.ndarray  # float32 (H, W), 0 = fine


def _pieces(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """8-connected pieces of `mask`: label image and the size of each piece (index 0 = piece 1)."""
    lab, n = ndi.label(mask, structure=EIGHT)
    return lab, np.bincount(lab.ravel(), minlength=n + 1)[1:]


# --- check 1 -------------------------------------------------------------------------------------------------------

_NAMES = {BACKGROUND: "bg", GIS: "gis", LAMELLA: "lam", CRACK: "crack", VACUUM: "vac"}
FORBIDDEN_PAIRS = [(CRACK, BACKGROUND)]


def forbidden_neighbours(label: np.ndarray, image: np.ndarray | None, pixel_nm: float) -> CheckResult:
    """Boundary length (nm) between classes that should never touch: a crack lies inside the lamella, so it cannot
    meet the bulk material. Every other pair occurs in real lamellae (notebook 06, section 6)."""
    out = np.zeros(label.shape, np.float32)
    values = {}
    for a, b in FORBIDDEN_PAIRS:
        n = 0
        for axis in (0, 1):
            x = np.moveaxis(label, axis, 0)
            m = np.moveaxis(out, axis, 0)
            hit = ((x[:-1] == a) & (x[1:] == b)) | ((x[:-1] == b) & (x[1:] == a))
            n += int(hit.sum())
            m[:-1][hit] = 1
            m[1:][hit] = 1
        values[f"forbid_{_NAMES[a]}_{_NAMES[b]}_nm"] = n * pixel_nm
    return CheckResult(values, out)



# --- checks 2 and 3 ------------------------------------------------------------------------------------------------

def _main_object(label: np.ndarray) -> np.ndarray:
    """The largest 8-connected piece of lamella, GIS and crack together."""
    lab, sizes = _pieces(np.isin(label, [LAMELLA, GIS, CRACK]))
    if sizes.size == 0:
        return np.zeros(label.shape, bool)
    return lab == 1 + int(sizes.argmax())


def cracks_outside(label: np.ndarray, image: np.ndarray | None, pixel_nm: float) -> CheckResult:
    """Crack pixels outside the main lamella-GIS-crack object (nm^2 and pieces). A crack is a break in the lamella,
    so it must be part of that object; the FIB-SEM paper reclassifies the others as vacuum."""
    bad = (label == CRACK) & ~_main_object(label)
    _, sizes = _pieces(bad)
    return CheckResult({"crack_outside_nm2": float(bad.sum()) * pixel_nm**2, "crack_outside_pieces": float(sizes.size)},
                       bad.astype(np.float32))


def stray_pieces(label: np.ndarray, image: np.ndarray | None, pixel_nm: float, n_windows: int = 2) -> CheckResult:
    """Lamella or GIS outside the main object, and vacuum outside the `n_windows` largest vacuum pieces (the milled
    windows above and below the lamella), in nm^2 and pieces. Cracks outside are counted by `cracks_outside`."""
    stray_obj = np.isin(label, [LAMELLA, GIS]) & ~_main_object(label)
    _, obj_sizes = _pieces(stray_obj)
    vlab, vsizes = _pieces(label == VACUUM)
    keep = 1 + np.argsort(vsizes)[::-1][:n_windows]
    stray_vac = (vlab > 0) & ~np.isin(vlab, keep)
    px2 = pixel_nm**2
    values = {
        "stray_object_nm2": float(stray_obj.sum()) * px2,
        "stray_object_pieces": float(obj_sizes.size),
        "stray_vacuum_nm2": float(stray_vac.sum()) * px2,
        "stray_vacuum_pieces": float(max(vsizes.size - n_windows, 0)),
    }
    return CheckResult(values, (stray_obj | stray_vac).astype(np.float32))


# --- check 4 -------------------------------------------------------------------------------------------------------

# The four ways to turn a label so that its GIS lies below its lamella, with the way back.
_VIEWS = {
    "as is": (lambda x: x, lambda v: v),
    "flipped": (lambda x: x[::-1], lambda v: v[::-1]),
    "transposed": (lambda x: x.T, lambda v: v.T),
    "transposed, flipped": (lambda x: x.T[::-1], lambda v: v[::-1].T),
}


def orientation(label: np.ndarray) -> str:
    """The view of `_VIEWS` in which the lamella sits directly above the GIS most often (ties: "as is")."""
    def lam_over_gis(v: np.ndarray) -> int:
        return int(((v[:-1] == LAMELLA) & (v[1:] == GIS)).sum())

    counts = {name: lam_over_gis(fwd(label)) for name, (fwd, _) in _VIEWS.items()}
    return max(counts, key=lambda k: (counts[k], k == "as is"))


@dataclass
class Runs:
    """Runs of equal class down each column of a (H, W) array, in column-major order."""

    cls: np.ndarray
    start: np.ndarray  # flat index in the transposed array
    length: np.ndarray
    at_top: np.ndarray  # first run of its column
    at_bottom: np.ndarray  # last run of its column
    shape: tuple[int, int]

    def paint(self, flag: np.ndarray) -> np.ndarray:
        """A per-run boolean back to a (H, W) mask."""
        h, w = self.shape
        return np.repeat(flag, self.length).reshape(w, h).T


def _neighbours(r: Runs) -> tuple[np.ndarray, np.ndarray]:
    """Class of the run before and after each run in its column, -1 at the image edge."""
    prev_cls = np.r_[-1, r.cls[:-1]]
    next_cls = np.r_[r.cls[1:], -1]
    prev_cls[r.at_top] = -1
    next_cls[r.at_bottom] = -1
    return prev_cls, next_cls


def column_runs(x: np.ndarray) -> Runs:
    h, w = x.shape
    flat = np.ascontiguousarray(x.T).ravel()
    new = np.ones(flat.size, bool)
    new[1:] = flat[1:] != flat[:-1]
    new[::h] = True
    start = np.flatnonzero(new)
    length = np.diff(np.r_[start, flat.size])
    return Runs(flat[start].astype(np.int16), start, length, start % h == 0, (start + length) % h == 0, (h, w))


# Transitions down a column (after turning the label so that the GIS lies below the lamella) that break the
# sequence vacuum, lamella, GIS, vacuum. A crack may touch any window class: it can cross the whole lamella and its
# GIS (img_0015, where all four labels read vacuum, crack, vacuum down the crack). Only a crack below the GIS breaks
# the sequence; it is always the crack that is blamed.
ORDER_BREAKS = {"lam_over_vac": (LAMELLA, VACUUM), "vac_over_gis": (VACUUM, GIS), "gis_over_lam": (GIS, LAMELLA)}
WINDOW = [VACUUM, LAMELLA, GIS, CRACK]


def sequence(label: np.ndarray, image: np.ndarray | None, pixel_nm: float) -> CheckResult:
    """Does each column read vacuum, lamella, GIS, vacuum (background only at the ends)?

    The label is first turned so that its own GIS lies below its lamella. Three kinds of misfit:
    - background inside the window: background with window classes on all four sides along its column and its row,
      not vacuum on both sides along the column (img_0169: background over undetected lamella). Two kinds of
      background are left out as geometry rather than errors: background between vacuum above and vacuum below (the
      bulk at the ends of the lamella, where it is anchored and the walls of the window step inwards; kept as a value
      of its own), and strips along a wall, which have bulk material on one side of the row;
    - an order break between two runs (`ORDER_BREAKS`): the shorter run is blamed. A run that touches the image edge
      is cut by the frame, so its length says nothing and the other run is blamed;
    - a crack directly below the GIS, outside the lamella: the crack is blamed.
    Values: length of each break in nm (one pixel width per column), areas of background inside the window and of
    all misfits in nm^2, number of misfit regions and area of the largest. Map: the misfit pixels.
    """
    view = orientation(label)
    fwd, back = _VIEWS[view]
    v = np.ascontiguousarray(fwd(label))
    r = column_runs(v)
    prev_cls, next_cls = _neighbours(r)
    sandwiched = (r.cls == BACKGROUND) & np.isin(prev_cls, WINDOW) & np.isin(next_cls, WINDOW)
    anchor = sandwiched & (prev_cls == VACUUM) & (next_cls == VACUUM)
    rows = column_runs(np.ascontiguousarray(v.T))  # runs along the rows of v
    row_prev, row_next = _neighbours(rows)
    row_sandwiched = (rows.cls == BACKGROUND) & np.isin(row_prev, WINDOW) & np.isin(row_next, WINDOW)
    bg_inside = r.paint(sandwiched & ~anchor) & rows.paint(row_sandwiched).T

    blame = np.zeros(r.cls.size, bool)
    values = {}
    eff = np.where(r.at_top | r.at_bottom, np.iinfo(np.int64).max, r.length)  # edge runs are never the shorter
    for name, (up, down) in ORDER_BREAKS.items():
        i = np.flatnonzero((r.cls[:-1] == up) & (next_cls[:-1] == down))  # break between run i and run i + 1
        values[f"{name}_nm"] = i.size * pixel_nm
        upper_shorter = eff[i] <= eff[i + 1]
        blame[i[upper_shorter]] = True
        blame[i[~upper_shorter] + 1] = True
    i = np.flatnonzero((r.cls[:-1] == GIS) & (next_cls[:-1] == CRACK))
    values["crack_below_gis_nm"] = i.size * pixel_nm
    blame[i + 1] = True

    mis = back(r.paint(blame) | bg_inside)
    _, sizes = _pieces(mis)
    px2 = pixel_nm**2
    values |= {
        "bg_in_window_nm2": float(bg_inside.sum()) * px2,
        "bg_between_windows_nm2": float(r.paint(anchor).sum()) * px2,
        "misfit_nm2": float(mis.sum()) * px2,
        "misfit_regions": float(sizes.size),
        "misfit_largest_nm2": float(sizes.max() if sizes.size else 0) * px2,
        "turned": float(view != "as is"),
    }
    return CheckResult(values, np.ascontiguousarray(mis, dtype=np.float32))


# --- check 5 -------------------------------------------------------------------------------------------------------

# (labelled as, looks like): pixels labelled the first class, near the second, whose value fits the second better.
APPEAR_PAIRS = [(LAMELLA, VACUUM), (VACUUM, LAMELLA), (LAMELLA, GIS), (GIS, LAMELLA), (GIS, VACUUM), (VACUUM, GIS),
                (CRACK, LAMELLA)]
APPEAR_SMOOTH_NM = 50.0  # smoothing of the image before comparing values
APPEAR_LOCAL_NM = 400.0  # scale of the local level of each class (the lamella's brightness drifts across it)
APPEAR_BAND_NM = 300.0  # only pixels this close to the other class are compared with it
APPEAR_DELTA = 0.15  # two classes whose local levels differ by less (normalised units) are not compared
APPEAR_MIN_PX = 6  # suspect pieces smaller than this are dropped as noise


def _blur_coarse(x: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian blur of scale `sigma_px`, computed on a grid about sigma/4 times coarser and scaled back up: the
    local levels only vary on that scale, and it is about 10 times faster than blurring the full image."""
    f = max(int(sigma_px // 4), 1)
    if f == 1:
        return ndi.gaussian_filter(x, sigma_px)
    h, w = x.shape
    hh, ww = -(-h // f) * f, -(-w // f) * f
    coarse = np.pad(x, ((0, hh - h), (0, ww - w)), mode="edge").reshape(hh // f, f, ww // f, f).mean((1, 3))
    return ndi.zoom(ndi.gaussian_filter(coarse, sigma_px / f), f, order=1)[:h, :w]


def _local_levels(smooth: np.ndarray, label: np.ndarray, sigma_px: float) -> dict[int, np.ndarray | None]:
    """Local mean of each class around every pixel, from this label's pixels of that class (normalised
    convolution); the class's median where none of its pixels are near, None for a class absent from the label."""
    levels = {}
    for k in (GIS, LAMELLA, CRACK, VACUUM):
        m = (label == k).astype(np.float32)
        if not m.any():
            levels[k] = None
            continue
        w = _blur_coarse(m, sigma_px)
        mu = _blur_coarse(smooth * m, sigma_px) / np.maximum(w, 1e-6)
        mu[w < 1e-3] = float(np.median(smooth[label == k]))
        levels[k] = mu
    return levels


def _keep_pieces(mask: np.ndarray, min_px: int) -> np.ndarray:
    lab, sizes = _pieces(mask)
    return np.isin(lab, 1 + np.flatnonzero(sizes >= min_px))


def appearance(label: np.ndarray, image: np.ndarray, pixel_nm: float) -> CheckResult:
    """Does each class look like itself in this image?

    The level of each class is learned from this label, locally (APPEAR_LOCAL_NM), since brightness differs from image
    to image and drifts across the lamella (notebook 06, section 5). Values, in nm^2:
    - `looks_<a>_as_<b>_nm2`: pixels labelled a, within APPEAR_BAND_NM of b, whose value is closer to b's local level
      than to a's (where the two levels differ by more than APPEAR_DELTA): a boundary in the wrong place, or a piece
      of b called a;
    - `dark_lamella_nm2`: lamella pixels closer to the vacuum level than to the local lamella level, anywhere in the
      lamella. Cracks are as dark as vacuum, so this is where a crack may have been missed;
    - `sep_<a>_<b>`: how well the label separates two classes over the whole image, |median a - median b| over the
      sum of their spreads (MAD).
    Map: 1 on pixels that look like the neighbouring class, 2 on dark lamella, in pieces of at least APPEAR_MIN_PX.
    """
    smooth = ndi.gaussian_filter(image.astype(np.float32), APPEAR_SMOOTH_NM / pixel_nm)
    levels = _local_levels(smooth, label, APPEAR_LOCAL_NM / pixel_nm)
    band = APPEAR_BAND_NM / pixel_nm
    dist = {k: ndi.distance_transform_edt(label != k) for k in {b for _, b in APPEAR_PAIRS} if levels[k] is not None}
    px2 = pixel_nm**2
    out = np.zeros(label.shape, np.float32)
    values = {}
    for a, b in APPEAR_PAIRS:
        name = f"looks_{_NAMES[a]}_as_{_NAMES[b]}_nm2"
        if levels[a] is None or levels[b] is None:
            values[name] = 0.0
            continue
        bad = ((label == a) & (dist[b] <= band) & (np.abs(smooth - levels[b]) < np.abs(smooth - levels[a]))
               & (np.abs(levels[a] - levels[b]) > APPEAR_DELTA))
        bad = _keep_pieces(bad, APPEAR_MIN_PX)
        values[name] = float(bad.sum()) * px2
        out[bad] = 1
    if levels[LAMELLA] is not None and levels[VACUUM] is not None:
        vac = float(np.median(smooth[label == VACUUM]))
        dark = ((label == LAMELLA) & (np.abs(smooth - vac) < np.abs(smooth - levels[LAMELLA]))
                & (levels[LAMELLA] - vac > APPEAR_DELTA))
        dark = _keep_pieces(dark, APPEAR_MIN_PX)
        values["dark_lamella_nm2"] = float(dark.sum()) * px2
        out[dark] = 2
    else:
        values["dark_lamella_nm2"] = 0.0
    for a, b in [(LAMELLA, VACUUM), (LAMELLA, GIS), (GIS, VACUUM), (LAMELLA, CRACK)]:
        va, vb = smooth[label == a], smooth[label == b]
        if va.size < EDGE_MIN_PX or vb.size < EDGE_MIN_PX:
            values[f"sep_{_NAMES[a]}_{_NAMES[b]}"] = np.nan
            continue
        mad = (np.median(np.abs(va - np.median(va))) + np.median(np.abs(vb - np.median(vb))))
        values[f"sep_{_NAMES[a]}_{_NAMES[b]}"] = float(abs(np.median(va) - np.median(vb)) / max(mad, 1e-6))
    return CheckResult(values, out)


# --- check 6 -------------------------------------------------------------------------------------------------------

CROSS = ndi.generate_binary_structure(2, 1)
# Class pairs whose boundary is checked against the image, written (inside, outside): the boundary pixels are taken on
# the inside class and the normal points into the outside class.
EDGE_PAIRS = [(LAMELLA, VACUUM), (LAMELLA, GIS), (GIS, VACUUM), (LAMELLA, CRACK), (BACKGROUND, VACUUM)]
EDGE_SMOOTH_NM = 50.0  # smoothing of the image before the gradient (2 px at 26 nm)
EDGE_SEARCH_NM = 160.0  # how far along the normal to look for the edge, each way (6 px at 26 nm)
EDGE_OFF_NM = 60.0  # a boundary pixel further than this from the edge is suspect (2 px at 26 nm, 1 px at 54 nm)
EDGE_MIN_PX = 20  # fewer boundary pixels than this: no value for the pair


def gradient(image: np.ndarray, pixel_nm: float) -> np.ndarray:
    return ndi.gaussian_gradient_magnitude(image.astype(np.float32), EDGE_SMOOTH_NM / pixel_nm)


def edge_offsets(label: np.ndarray, grad: np.ndarray, inside: int, outside: int,
                 pixel_nm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """For each boundary pixel of `inside` touching `outside`: the distance (px, signed, + towards `outside`) from the
    boundary to the strongest gradient along the normal, within EDGE_SEARCH_NM. Also sam's edge ratio for the pair:
    mean gradient on the boundary over the mean on the boundary moved by 4 px both ways along the normal.
    Returns rows, columns, offsets and the ratio, or None when the pair shares too short a boundary."""
    m = label == inside
    bnd = m & ndi.binary_dilation(label == outside, structure=CROSS)
    if bnd.sum() < EDGE_MIN_PX:
        return None
    s = ndi.gaussian_filter(m.astype(np.float32), 2.0)
    gy, gx = np.gradient(s)
    ys, xs = np.nonzero(bnd)
    ny, nx = -gy[ys, xs], -gx[ys, xs]
    norm = np.hypot(ny, nx)
    ok = norm > 1e-6
    ys, xs, ny, nx = ys[ok], xs[ok], ny[ok] / norm[ok], nx[ok] / norm[ok]
    k = max(int(round(EDGE_SEARCH_NM / pixel_nm)), 4)
    t = np.arange(-k, k + 1)
    yy = ys[:, None] + t * ny[:, None]
    xx = xs[:, None] + t * nx[:, None]
    prof = ndi.map_coordinates(grad, [yy.ravel(), xx.ravel()], order=1, mode="nearest").reshape(yy.shape)
    off = t[prof.argmax(1)] + 0.5  # the boundary lies half a pixel beyond the pixel of `inside`
    ratio = float(prof[:, k].mean() / prof[:, [k - 4, k + 4]].mean())
    return ys, xs, off, ratio


def edges(label: np.ndarray, image: np.ndarray, pixel_nm: float, grad: np.ndarray | None = None) -> CheckResult:
    """Do the class boundaries sit on edges of the image, to the pixel?

    For each pair of `EDGE_PAIRS`: median signed offset (nm; + means the edge lies beyond the boundary, in the outside
    class, so the inside class is drawn too small), mean absolute offset (nm), share of boundary pixels off by more
    than EDGE_OFF_NM, and sam's edge ratio (about 1: the boundary is no better placed than a moved copy). Map: the
    absolute offset in nm on boundary pixels off by more than EDGE_OFF_NM. Pass `grad` to reuse one gradient for the
    four labels of an image.
    """
    grad = gradient(image, pixel_nm) if grad is None else grad
    out = np.zeros(label.shape, np.float32)
    values = {}
    for a, b in EDGE_PAIRS:
        name = f"edge_{_NAMES[a]}_{_NAMES[b]}"
        r = edge_offsets(label, grad, a, b, pixel_nm)
        if r is None:
            values |= {f"{name}_offset_nm": np.nan, f"{name}_abs_nm": np.nan, f"{name}_off_share": np.nan,
                       f"{name}_ratio": np.nan}
            continue
        ys, xs, off, ratio = r
        off_nm = off * pixel_nm
        bad = np.abs(off_nm) > EDGE_OFF_NM
        out[ys[bad], xs[bad]] = np.maximum(out[ys[bad], xs[bad]], np.abs(off_nm[bad]))
        values |= {f"{name}_offset_nm": float(np.median(off_nm)), f"{name}_abs_nm": float(np.abs(off_nm).mean()),
                   f"{name}_off_share": float(bad.mean()), f"{name}_ratio": ratio}
    return CheckResult(values, out)


# --- check 7 -------------------------------------------------------------------------------------------------------

# Cracks the label misses (T029). A crack is a narrow slit through the lamella, nearly as dark as the vacuum, that runs
# away from the GIS edge (along the columns once the label is turned so that its GIS lies below its lamella; notebook
# 10). The lamella also has dark features that are not cracks by the labels' convention: broad brightness changes,
# shallow curtaining stripes, dark bands and steps running along its edges (parallel to the GIS). A grey closing with a
# line *across* the crack direction fills a slit narrower than the line from both sides, but not a band that runs along
# the line, nor a region wider than it. Values tuned on the labelled cracks of all 676 labels (recall) and on the
# lamellae of the 119 images that no label gives a crack (false alarms), never on damaged copies or on the key.
CRACK_SMOOTH_NM = 30.0  # smoothing of the image before the closing (cracks are 52 nm wide at the least)
CRACK_LINE_NM = 400.0  # length of the closing line across the crack direction: slits narrower than this are found
CRACK_DEPTH = 0.4  # dip below the closing as a share of (closing - vacuum level): 0 no dip, 1 as dark as vacuum
CRACK_K = 3.5  # dip over the noise of the smoothed image
CRACK_VAC_Q = 5.0  # vacuum level: this percentile of the image smoothed at 100 nm (the windows are the darkest regions)
CRACK_RIM_NM = 60.0  # pixels this close to the edge of the lamella object are left out (partial-volume edge)
CRACK_MIN_NM2 = 5000.0  # smaller detected pieces are dropped (7 px at 26 nm)
CRACK_TOL_NM = 60.0  # detected pixels this close to a labelled crack are its outline, not a missed crack (as EDGE_OFF_NM)


def crack_candidates(image: np.ndarray, pixel_nm: float) -> np.ndarray:
    """Pixels of the image that look like a crack, from the image alone: bool (2, H, W), one map per closing axis.

    Map `a` uses a closing line along image axis `a`, so it finds slits that run across that axis: map 1 (line along
    the rows) for labels whose own view is "as is" or "flipped", map 0 for the transposed ones (`crack_axis`). A pixel is
    a candidate when it dips below the closing by more than CRACK_DEPTH of the way to the vacuum level and by more than
    CRACK_K times the noise. Compute once per image and pass it to `unlabelled_cracks`.
    """
    img = np.asarray(image, dtype=np.float32)
    sb = max(CRACK_SMOOTH_NM / pixel_nm, 0.5)
    s = ndi.gaussian_filter(img, sb)
    # Noise of the smoothed image itself, from differences of pixels further apart than its correlation length (robust
    # spread). Not from the raw pixel-to-pixel noise: an image that is already a little blurred has almost none of
    # that, which put the threshold far too low (first run of the damage test, T029).
    lag = max(int(np.ceil(3 * sb)), 2)
    dd = np.concatenate([(s[:, lag:] - s[:, :-lag]).ravel(), (s[lag:] - s[:-lag]).ravel()])
    noise_s = 1.4826 * float(np.median(np.abs(dd - np.median(dd)))) / np.sqrt(2)
    vac = float(np.percentile(ndi.gaussian_filter(img[::2, ::2], max(50.0 / pixel_nm, 0.5)), CRACK_VAC_Q))
    n = max(int(round(CRACK_LINE_NM / pixel_nm)) | 1, 3)
    out = np.zeros((2,) + img.shape, bool)
    for axis, size in ((0, (n, 1)), (1, (1, n))):
        closed = ndi.grey_closing(s, size=size)
        dip = closed - s
        out[axis] = (dip > CRACK_DEPTH * np.maximum(closed - vac, 1e-3)) & (dip > CRACK_K * max(noise_s, 1e-6))
    return out


def crack_axis(label: np.ndarray) -> int:
    """Which map of `crack_candidates` fits this label: the closing runs along the rows of the label's own view."""
    return 0 if "transposed" in orientation(label) else 1


def detected_cracks(label: np.ndarray, candidates: np.ndarray, pixel_nm: float) -> tuple[np.ndarray, np.ndarray]:
    """Crack candidates inside this label's lamella zone, in pieces of at least CRACK_MIN_NM2, and the zone (the main
    object with its holes filled; the rim of CRACK_RIM_NM is left out of the detections only)."""
    full = ndi.binary_fill_holes(_main_object(label))
    inner = ndi.distance_transform_edt(full) * pixel_nm > CRACK_RIM_NM
    det = _keep_pieces(candidates[crack_axis(label)] & inner, max(int(round(CRACK_MIN_NM2 / pixel_nm**2)), 3))
    return det, full


def unlabelled_cracks(label: np.ndarray, image: np.ndarray, pixel_nm: float,
                      candidates: np.ndarray | None = None) -> CheckResult:
    """Does the label call crack what looks like a crack inside its lamella?

    Zone: the main lamella-GIS-crack object with its holes filled (a crack relabelled as vacuum inside the lamella is a
    hole), minus a rim of CRACK_RIM_NM. Detected: crack candidates (`crack_candidates`, the map for this label's
    orientation) in the zone, in pieces of at least CRACK_MIN_NM2. Missed: the pixels of a detected piece that no crack of
    the label touches (within 1 px), and the pixels of a touched piece further than CRACK_TOL_NM from the label's crack
    (a crack drawn in part, as slot D of img_0012). A crack drawn a little thinner than its dark slit is not an error
    here; the edge checks judge its outline. Values:
    - `unlabelled_crack_share`: missed pixels the label calls lamella or vacuum, over the zone area;
    - `labelled_crack_support`: share of the label's crack pixels in the zone within 1 px of a detection (NaN when the
      label has fewer than EDGE_MIN_PX crack pixels there): how much of what it calls crack looks like one.
    Map: 1 on the missed lamella and vacuum pixels.
    """
    if candidates is None:
        candidates = crack_candidates(image, pixel_nm)
    det, full = detected_cracks(label, candidates, pixel_nm)
    crack = (label == CRACK) & full
    pieces, _ = _pieces(det)
    touched = np.unique(pieces[ndi.binary_dilation(crack, structure=EIGHT) & det])
    far = ndi.distance_transform_edt(~crack) * pixel_nm > CRACK_TOL_NM if crack.any() else np.ones(label.shape, bool)
    missed = det & (~np.isin(pieces, touched) | far) & np.isin(label, [LAMELLA, VACUUM])
    n_crack = int(crack.sum())
    support = (float((crack & ndi.binary_dilation(det, structure=EIGHT)).sum()) / n_crack
               if n_crack >= EDGE_MIN_PX else np.nan)
    values = {"unlabelled_crack_share": float(missed.sum()) / max(int(full.sum()), 1),
              "labelled_crack_support": support}
    return CheckResult(values, missed.astype(np.float32))


# --- all checks and the review list ----------------------------------------------------------------------------------

LABEL_CHECKS = {
    "forbidden": forbidden_neighbours,
    "crack_out": cracks_outside,
    "stray": stray_pieces,
    "sequence": sequence,
}


def run_label_checks(label: np.ndarray, image: np.ndarray | None, pixel_nm: float) -> tuple[dict[str, float], dict]:
    """All of checks 1-4 on one label: the flat feature dict and the map of each check."""
    values, maps = {}, {}
    for name, check in LABEL_CHECKS.items():
        res = check(label, image, pixel_nm)
        values |= res.values
        maps[name] = res.map
    return values, maps


def run_image_checks(label: np.ndarray, image: np.ndarray, pixel_nm: float, grad: np.ndarray | None = None,
                     cracks: np.ndarray | None = None) -> tuple[dict[str, float], dict]:
    """Checks 5-7 on one label; pass `grad` (from `gradient`) and `cracks` (from `crack_candidates`) to compute them
    once for the four labels of an image."""
    a = appearance(label, image, pixel_nm)
    e = edges(label, image, pixel_nm, grad)
    c = unlabelled_cracks(label, image, pixel_nm, cracks)
    return a.values | e.values | c.values, {"appearance": a.map, "edges": e.map, "cracks": c.map}


def regions(error_map: np.ndarray, pixel_nm: float, min_nm2: float = 0.0) -> pd.DataFrame:
    """Connected suspect pixels of a map, largest first: area in nm^2, centre and bounding box in pixels."""
    lab, sizes = _pieces(error_map > 0)
    if sizes.size == 0:
        return pd.DataFrame(columns=["area_nm2", "row", "col", "top", "left", "bottom", "right"])
    centres = ndi.center_of_mass(np.ones_like(lab), lab, np.arange(1, sizes.size + 1))
    boxes = ndi.find_objects(lab)
    df = pd.DataFrame({
        "area_nm2": sizes * pixel_nm**2,
        "row": [c[0] for c in centres], "col": [c[1] for c in centres],
        "top": [b[0].start for b in boxes], "left": [b[1].start for b in boxes],
        "bottom": [b[0].stop for b in boxes], "right": [b[1].stop for b in boxes],
    })
    return df[df.area_nm2 >= min_nm2].sort_values("area_nm2", ascending=False).reset_index(drop=True)
