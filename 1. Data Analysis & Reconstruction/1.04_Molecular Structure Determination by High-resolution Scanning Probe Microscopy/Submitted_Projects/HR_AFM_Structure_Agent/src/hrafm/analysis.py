"""Baseline: find molecules in an HR-AFM frame and describe each one.

The descriptors follow what the BNL / IBM papers report by hand for complex
mixtures: size, aromatic core vs. aliphatic chains, and island (one core) vs.
archipelago (several cores linked by chains) architecture.

This is a fast, explainable first pass. It gives the Claude agent numbers to
reason with, and gives the team a baseline to beat with a learned model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, exposure


def preprocess(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Fill NaNs, remove a fitted background plane, rescale to 0..1, smooth."""
    img = np.nan_to_num(img, nan=float(np.nanmedian(img)))
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    A = np.c_[xx.ravel(), yy.ravel(), np.ones(img.size)]
    coef, *_ = np.linalg.lstsq(A, img.ravel(), rcond=None)
    img = img - (A @ coef).reshape(img.shape)
    img = exposure.rescale_intensity(img, out_range=(0.0, 1.0))
    return filters.gaussian(img, sigma=sigma).astype(np.float32)


@dataclass
class Molecule:
    id: int
    bbox: tuple[int, int, int, int]  # min_row, min_col, max_row, max_col
    area_px: int
    eccentricity: float
    solidity: float
    skeleton_len_px: int
    branch_points: int
    end_points: int
    compact_fraction: float  # share of area in thick, compact regions (core-like)
    n_cores: int
    label: str  # heuristic guess, see classify()

    def to_dict(self) -> dict:
        return asdict(self)


def _skeleton_stats(mask: np.ndarray) -> tuple[int, int, int]:
    skel = morphology.skeletonize(mask)
    k = np.ones((3, 3), dtype=int)
    neigh = ndi.convolve(skel.astype(int), k, mode="constant") - 1
    branch = int(np.sum(skel & (neigh >= 3)))
    ends = int(np.sum(skel & (neigh == 1)))
    return int(skel.sum()), branch, ends


def classify(m: Molecule) -> str:
    """Rule-of-thumb label. Replace with a trained classifier once labels exist."""
    if m.compact_fraction < 0.15 and m.eccentricity > 0.9:
        return "aliphatic-chain"
    if m.n_cores >= 2:
        return "archipelago"
    if m.compact_fraction >= 0.15 and m.end_points >= 3:
        return "island+side-chains"
    if m.compact_fraction >= 0.15:
        return "island (aromatic core)"
    return "unclear"


def segment(img: np.ndarray, min_area: int = 60, core_radius: int = 3):
    """Return (label image, list[Molecule]) for one preprocessed frame."""
    thr = filters.threshold_otsu(img)
    labels = measure.label(img > thr)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_area
    keep[0] = False
    mask = ndi.binary_fill_holes(keep[labels])
    labels = measure.label(mask)
    out: list[Molecule] = []
    for r in measure.regionprops(labels):
        sub = r.image
        skel_len, branch, ends = _skeleton_stats(sub)
        core = ndi.binary_opening(sub, structure=morphology.disk(core_radius))
        core_lab = measure.label(core)
        n_cores = int(sum(1 for c in measure.regionprops(core_lab) if c.area >= 20))
        m = Molecule(
            id=int(r.label), bbox=tuple(int(v) for v in r.bbox), area_px=int(r.area),
            eccentricity=float(r.eccentricity), solidity=float(r.solidity),
            skeleton_len_px=skel_len, branch_points=branch, end_points=ends,
            compact_fraction=float(core.sum() / max(sub.sum(), 1)),
            n_cores=n_cores, label="",
        )
        m.label = classify(m)
        out.append(m)
    return labels, out


def crop(img: np.ndarray, m: Molecule, pad: int = 8) -> np.ndarray:
    r0, c0, r1, c1 = m.bbox
    return img[max(r0 - pad, 0): r1 + pad, max(c0 - pad, 0): c1 + pad]


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM between an experimental crop and a simulated image (resized to match)."""
    from skimage.metrics import structural_similarity
    from skimage.transform import resize
    b = resize(b, a.shape, anti_aliasing=True)
    a = exposure.rescale_intensity(a, out_range=(0.0, 1.0))
    b = exposure.rescale_intensity(b, out_range=(0.0, 1.0))
    return float(structural_similarity(a, b, data_range=1.0))


def zahl_log(img: np.ndarray, r1: float = 7, r2: float = 5, sigma_per_radius: float = 0.5) -> np.ndarray:
    """Two successive Laplacian-of-Gaussian filters (pixel radii 7 then 5), as used by Zahl et al.
    (pitch HR-AFM paper, Methods) to bring out bonds in dark, lower-lying or non-planar parts.
    The sign is flipped so that bonds stay bright. ASSUMPTION: Gaussian sigma = 0.5 x pixel radius
    (Gxsm's exact radius definition not confirmed); tune with sigma_per_radius if images look off."""
    a = np.nan_to_num(np.asarray(img, dtype=np.float32), nan=float(np.nanmedian(img)))
    a = -ndi.gaussian_laplace(a, sigma=max(r1 * sigma_per_radius, 0.5))
    a = -ndi.gaussian_laplace(a, sigma=max(r2 * sigma_per_radius, 0.5))
    return a.astype(np.float32)


def scan_window(raw: np.ndarray, margin: int = 3) -> tuple[slice, slice]:
    """GXSM frames often hold a smaller scanned window inside a larger frame filled with one constant value.
    Return the (row, col) slices of the real scan window, shrunk by `margin` px. Whole frame if none found."""
    a = np.asarray(raw, dtype=np.float64)
    finite = np.isfinite(a)
    if not finite.any():
        return slice(None), slice(None)
    vals, counts = np.unique(np.round(a[finite], 9), return_counts=True)
    fill = vals[counts.argmax()]
    valid = finite & (np.abs(a - fill) > 1e-9 * max(1.0, abs(fill)))
    if counts.max() < 0.05 * a.size or valid.sum() < 0.05 * a.size:   # no filler, or almost nothing valid
        return slice(None), slice(None)
    # rows/columns that are mostly real data (drops thin streaks and partial lines)
    rows = np.where(valid.mean(axis=1) > 0.5)[0]
    cols = np.where(valid.mean(axis=0) > 0.5)[0]
    if len(rows) < 20 or len(cols) < 20:
        return slice(None), slice(None)
    r0, r1, c0, c1 = rows[0] + margin, rows[-1] + 1 - margin, cols[0] + margin, cols[-1] + 1 - margin
    return slice(r0, max(r1, r0 + 1)), slice(c0, max(c1, c0 + 1))


def frame_molecules(raw: np.ndarray, max_frac: float = 0.6):
    """Raw frame -> (preprocessed scan window, molecules). If segmentation finds no sensible blob
    (nothing, or one covering most of the window), the whole window is one molecule: Zahl's scans
    are centred on single molecules."""
    rs, cs = scan_window(raw)
    win_raw = np.array(raw, dtype=np.float64)[rs, cs]
    fill_vals, fill_counts = np.unique(np.round(win_raw[np.isfinite(win_raw)], 9), return_counts=True)
    if len(fill_counts) and fill_counts.max() > 0.01 * win_raw.size:      # leftover filler lines inside the window
        win_raw[np.isclose(win_raw, fill_vals[fill_counts.argmax()])] = np.nan  # -> filled with the median
    img = preprocess(win_raw)
    labels, mols = segment(img)
    win = img.shape[0] * img.shape[1]
    good = [m for m in mols if m.area_px <= max_frac * win]
    if not good:
        full = Molecule(id=0, bbox=(0, 0, img.shape[0], img.shape[1]), area_px=int(win), eccentricity=0.0,
                        solidity=1.0, skeleton_len_px=0, branch_points=0, end_points=0, compact_fraction=1.0,
                        n_cores=1, label="whole scan window")
        good = [full]
    # nearest to the window centre first, then larger
    cy, cx = img.shape[0] / 2, img.shape[1] / 2
    def key(m):
        r0, c0, r1, c1 = m.bbox
        return (((r0 + r1) / 2 - cy) ** 2 + ((c0 + c1) / 2 - cx) ** 2) ** 0.5 - 0.02 * m.area_px ** 0.5
    return img, sorted(good, key=key)


def crop_physical(img: np.ndarray, m: "Molecule", dx: float, min_angstrom: float = 24.0) -> np.ndarray:
    """Crop around the molecule's centre: at least `min_angstrom` wide (so the whole molecule plus margin is in),
    and never smaller than the blob itself plus 2 Angstrom. dx = Angstrom per pixel."""
    r0, c0, r1, c1 = m.bbox
    cy, cx = (r0 + r1) / 2, (c0 + c1) / 2
    half = max(min_angstrom / 2 / dx, (max(r1 - r0, c1 - c0) / 2) + 2 / dx)
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, img.shape[0]))
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, img.shape[1]))
    return img[y0:y1, x0:x1]


def log_radii(name: str) -> tuple[float, ...] | None:
    """Zahl's PNG names say which LoG filter was applied: '...FreqXLogr8r5.png' -> (8, 5); 'XLogr8' -> (8,)."""
    m = re.search(r"XLog((?:r\d+)+)", name)
    return tuple(float(x) for x in re.findall(r"r(\d+)", m.group(1))) if m else None


def apply_log(img: np.ndarray, radii: tuple[float, ...]) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32)
    for r in radii:
        a = -ndi.gaussian_laplace(a, sigma=max(r * 0.5, 0.5))
    return a


def match_score(exp: np.ndarray, sim: np.ndarray, exp_dx: float | None, sim_dx: float = 0.15,
                angle_step: int = 15, keep: float = 0.75, sim_filter: tuple[float, ...] | None = None) -> dict:
    """Physics comparison of an experimental and a simulated df image at the SAME Angstrom scale.
    The simulation is rescaled to the experiment's pixel size, then rotated (every `angle_step` degrees) and
    mirrored; normalised cross-correlation finds the best position. Returns score in [-1, 1], angle, mirror.
    Without a pixel size (exp_dx None) falls back to plain SSIM."""
    if not exp_dx:
        return {"score": similarity(exp, sim), "angle": None, "mirror": None, "method": "ssim-fallback"}
    from skimage.transform import rescale, rotate
    from skimage.feature import match_template
    e = np.asarray(exp, dtype=np.float64)
    e = (e - e.mean()) / (e.std() + 1e-9)
    t0 = rescale(np.asarray(sim, dtype=np.float64), sim_dx / exp_dx, anti_aliasing=True)
    if sim_filter:                       # experiment was LoG-filtered by Zahl: filter the simulation the same way
        t0 = apply_log(t0, sim_filter)
    best = {"score": -1.0, "angle": 0, "mirror": False, "method": "ncc-rot"}
    for mirror in (False, True):
        tt = t0[:, ::-1] if mirror else t0
        for ang in range(0, 360, angle_step):
            r = rotate(tt, ang, resize=False, mode="reflect")
            h, w = r.shape
            sz = int(min(h, w) * keep)                       # central part: the molecule, no rotated corners
            sz = min(sz, e.shape[0] - 1, e.shape[1] - 1)
            if sz < 8:
                continue
            r = r[(h - sz) // 2:(h - sz) // 2 + sz, (w - sz) // 2:(w - sz) // 2 + sz]
            c = match_template(e, r)
            v = float(max(c.max(), -c.min()))   # tolerant to the sign convention of the filtered image
            if v > best["score"]:
                best = {"score": v, "angle": ang, "mirror": mirror, "method": "ncc-rot"}
    return best


def match_overlay(exp: np.ndarray, sim: np.ndarray, exp_dx: float, angle: float, mirror: bool,
                  sim_dx: float = 0.15, keep: float = 0.75, sim_filter: tuple[float, ...] | None = None) -> dict:
    """For figures: redo match_score's transform at a known angle/mirror and place the simulation patch where
    it matches best. Returns z-scored exp and sim patch in the same frame, their difference, the NCC score."""
    from skimage.transform import rescale, rotate
    from skimage.feature import match_template
    e = np.asarray(exp, dtype=np.float64)
    t = rescale(np.asarray(sim, dtype=np.float64), sim_dx / exp_dx, anti_aliasing=True)
    if sim_filter:
        t = apply_log(t, sim_filter)
    if mirror:
        t = t[:, ::-1]
    r = rotate(t, angle, resize=False, mode="reflect")
    h, w = r.shape
    sz = min(int(min(h, w) * keep), e.shape[0] - 1, e.shape[1] - 1)
    r = r[(h - sz) // 2:(h - sz) // 2 + sz, (w - sz) // 2:(w - sz) // 2 + sz]
    c = match_template(e, r)
    sign = 1.0 if c.max() >= -c.min() else -1.0                 # same sign tolerance as match_score
    i, j = np.unravel_index(np.argmax(sign * c), c.shape)
    ep = e[i:i + sz, j:j + sz]
    z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
    ep, sp = z(ep), sign * z(r)
    return {"exp": ep, "sim": sp, "diff": ep - sp, "score": float(sign * c[i, j]), "offset": (int(i), int(j))}


def locate_crop(crop_img: np.ndarray, df_raw: np.ndarray, radii: tuple[float, ...]) -> dict:
    """Find where an expert's LoG-filtered PNG crop sits inside the raw df frame (same pixel size assumed):
    filter the raw frame the same way and use normalised cross-correlation. Returns row, col, h, w, score."""
    from skimage.feature import match_template
    frame = apply_log(preprocess(np.asarray(df_raw, dtype=np.float64)), radii)
    t = np.asarray(crop_img, dtype=np.float64)
    h, w = t.shape
    if h > frame.shape[0] or w > frame.shape[1]:
        return {"row": 0, "col": 0, "h": min(h, frame.shape[0]), "w": min(w, frame.shape[1]), "score": 0.0}
    c = match_template(frame, t)
    cabs = np.maximum(c, -c)
    r, q = np.unravel_index(int(np.argmax(cabs)), cabs.shape)
    return {"row": int(r), "col": int(q), "h": int(h), "w": int(w), "score": float(cabs[r, q])}


def current_crop(current_raw: np.ndarray, loc: dict) -> np.ndarray:
    """Cut the tunnelling-current map at the located position and normalise it like the df crop."""
    a = np.asarray(current_raw, dtype=np.float64)[loc["row"]: loc["row"] + loc["h"], loc["col"]: loc["col"] + loc["w"]]
    return preprocess(a, sigma=0.7)
