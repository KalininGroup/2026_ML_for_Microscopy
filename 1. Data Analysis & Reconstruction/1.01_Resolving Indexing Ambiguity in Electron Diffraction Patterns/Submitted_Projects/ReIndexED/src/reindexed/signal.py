"""Signal Enhancement: more signal from the same detector.

- Integration at every *predicted* position of an excited reflection, including
  spots too weak for the spot finder.
- Poisson maximum-likelihood profile fitting (the detector counts electrons):
  model mu = b + c + A * P(x, y), with b a radial background, c a local offset,
  P a Gaussian spot profile whose width is measured on the frame's strong spots.
  sigma(A) comes from the Fisher information, so weak spots get honest errors.
- Radial background model (diffuse scattering + direct-beam tail) from the
  median of each 1-px ring, spots and chip gap masked.
- Global self-calibration of the detector scale (camera length) across frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .config import Cell, Experiment
from .index import Indexing, excitation


@dataclass
class IntensityTable:
    frame: str
    hkl: np.ndarray        # (n, 3) int, in the frame's own (geometric) indexing
    I: np.ndarray
    sigma: np.ndarray
    x: np.ndarray
    y: np.ndarray
    g: np.ndarray          # |g| in 1/Angstrom
    s_ratio: np.ndarray    # |excitation error| / precession tolerance
    observed: np.ndarray   # matched to a spot found by the spot finder
    profile_sigma: float = np.nan
    I_box: np.ndarray | None = None      # aperture summation, same scale as I (for comparison only)
    sigma_box: np.ndarray | None = None

    def __len__(self):
        return len(self.I)


def radial_background(im: np.ndarray, center, mask: np.ndarray) -> np.ndarray:
    yy, xx = np.indices(im.shape)
    r = np.hypot(xx - center[0], yy - center[1])
    rb = np.rint(r).astype(int)
    good = ~mask
    labels = np.where(good, rb + 1, 0)
    idx = np.arange(1, rb.max() + 2)
    med = np.asarray(ndimage.median(im, labels=labels, index=idx), float)
    ok = np.isfinite(med)
    prof = np.interp(np.arange(rb.max() + 1), (idx - 1)[ok], med[ok])
    return np.interp(r, np.arange(prof.size), prof)


def estimate_profile_sigma(im, bg, xy, half: int = 5) -> float:
    """Spot width (Gaussian sigma, px) by maximum likelihood over the strongest spots.

    The second moment of background-subtracted pixels is inflated by noise in the
    window wings (about 15 % on simulated frames); the Poisson profile likelihood,
    maximised over a grid of widths with amplitude and local background free, is not.
    """
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    windows = []
    for x0, y0 in xy:
        xi, yi = int(round(x0)), int(round(y0))
        if not (half <= xi < im.shape[1] - half and half <= yi < im.shape[0] - half):
            continue
        n = im[yi - half:yi + half + 1, xi - half:xi + half + 1].ravel().astype(float)
        b = bg[yi - half:yi + half + 1, xi - half:xi + half + 1].ravel()
        if (n - b).sum() <= 0:
            continue
        windows.append((n, b, ((xi + xx).ravel() - x0) ** 2 + ((yi + yy).ravel() - y0) ** 2))
    if not windows:
        return 1.3
    grid = np.arange(0.7, 3.01, 0.05)
    ll = np.zeros(grid.size)
    for k, sg in enumerate(grid):
        for n, b, r2 in windows:
            P = np.exp(-r2 / (2 * sg ** 2)) / (2 * np.pi * sg ** 2)
            A, c, _ = _poisson_fit(n, b, P, max((n - b).sum(), 1.0), 0.0)
            mu = np.maximum(b + c + A * P, 1e-6)
            ll[k] += float((n * np.log(mu) - mu).sum())
    k = int(ll.argmax())
    if 0 < k < grid.size - 1:          # parabolic refinement of the maximum
        d = ll[k - 1] - 2 * ll[k] + ll[k + 1]
        if d < 0:
            return float(grid[k] + 0.05 * 0.5 * (ll[k - 1] - ll[k + 1]) / d)
    return float(grid[k])


def _poisson_fit(n, b, P, A0, c0, iters: int = 30):
    """Maximise sum(n log mu - mu) for mu = b + c + A P. Returns A, c, sigma_A."""
    A, c = float(A0), float(c0)
    X = np.column_stack([P, np.ones_like(P)])
    for _ in range(iters):
        mu = np.maximum(b + c + A * P, 1e-6)
        grad = X.T @ (n / mu - 1)
        H = (X / mu[:, None]).T @ X + 1e-9 * np.eye(2)          # Fisher scoring
        step = np.linalg.solve(H, grad)
        # keep mu positive
        t = 1.0
        while np.any(b + (c + t * step[1]) + (A + t * step[0]) * P <= 0) and t > 1e-4:
            t /= 2
        A, c = A + t * step[0], c + t * step[1]
        if np.abs(t * step).max() < 1e-4 * (1 + abs(A)):
            break
    mu = np.maximum(b + c + A * P, 1e-6)
    F = (X / mu[:, None]).T @ X
    try:
        cov = np.linalg.inv(F)
        sA = float(np.sqrt(max(cov[0, 0], 0)))
    except np.linalg.LinAlgError:
        sA = np.inf
    return A, c, sA


def predicted_reflections(idx: Indexing, cell: Cell, exp: Experiment, gmax: float):
    H, Gc = cell.hkl_table(gmax)
    g = Gc @ idx.R.T
    s, tol = excitation(g, exp)
    exc = np.abs(s) < tol
    xy = idx.center + g[:, :2] / (exp.calibration * idx.scale)
    return H[exc], g[exc], xy[exc], (np.abs(s) / tol)[exc]


def integrate(frame: np.ndarray, idx: Indexing, spots_xy: np.ndarray, cell: Cell,
              exp: Experiment, gmax: float | None = None, half: int = 5,
              recenter_snr: float = 5.0) -> IntensityTable:
    im = frame.astype(float)
    gap = exp.gap_mask() if im.shape == exp.shape else np.zeros(im.shape, bool)
    spots_xy = np.asarray(spots_xy, float).reshape(-1, 2)
    # background: mask spots (r < 4 px) and the gap
    yy, xx = np.indices(im.shape)
    spotmask = np.zeros(im.shape, bool)
    for x0, y0 in spots_xy:
        r0, r1 = int(max(y0 - 5, 0)), int(min(y0 + 6, im.shape[0]))
        c0, c1 = int(max(x0 - 5, 0)), int(min(x0 + 6, im.shape[1]))
        spotmask[r0:r1, c0:c1] |= np.hypot(yy[r0:r1, c0:c1] - y0, xx[r0:r1, c0:c1] - x0) < 4
    bg = radial_background(im, idx.center, gap | spotmask)
    strong = spots_xy[idx.indexed] if len(idx.indexed) == len(spots_xy) else spots_xy
    psig = estimate_profile_sigma(im, bg, strong[:20], half)

    if gmax is None:
        rmax = np.hypot(*np.maximum(np.abs(np.array(im.shape[::-1]) - idx.center), idx.center))
        gmax = min(rmax * exp.calibration * idx.scale, 2 * exp.r0 * 0.98)
    H, g, xy, sratio = predicted_reflections(idx, cell, exp, gmax)
    rpix = np.hypot(*(xy - idx.center).T)
    inside = ((xy[:, 0] >= half) & (xy[:, 0] < im.shape[1] - half - 1) &
              (xy[:, 1] >= half) & (xy[:, 1] < im.shape[0] - half - 1) & (rpix > exp.beam_stop_px))
    H, g, xy, sratio = H[inside], g[inside], xy[inside], sratio[inside]

    tree_obs = spots_xy
    out = []
    wy, wx = np.mgrid[-half:half + 1, -half:half + 1]
    for h, gv, (px, py), sr in zip(H, g, xy, sratio):
        xi, yi = int(round(px)), int(round(py))
        sl = (slice(yi - half, yi + half + 1), slice(xi - half, xi + half + 1))
        n = im[sl].ravel()
        b = bg[sl].ravel()
        m = ~gap[sl].ravel()
        # mask cores of other observed spots in the window
        if len(tree_obs):
            d_other = np.hypot(tree_obs[:, 0] - px, tree_obs[:, 1] - py)
            for ox, oy in tree_obs[(d_other > 2.5) & (d_other < half + 3)]:
                m &= np.hypot((xi + wx).ravel() - ox, (yi + wy).ravel() - oy) > 3
        if m.sum() < 30:
            continue
        cx, cy = px, py
        # recentre on strong reflections (refined geometry is good to ~1 px)
        core = np.hypot((xi + wx).ravel() - px, (yi + wy).ravel() - py) < 3
        net = (n - b)[core & m].sum()
        noise = np.sqrt(np.clip(n[core & m], 1, None).sum())
        observed = bool(len(tree_obs) and np.min(np.hypot(*(tree_obs - [px, py]).T)) < 3)
        if net > recenter_snr * noise:
            w = np.clip(n - b, 0, None) * core * m
            if w.sum() > 0:
                nx = (w * (xi + wx).ravel()).sum() / w.sum()
                ny = (w * (yi + wy).ravel()).sum() / w.sum()
                if np.hypot(nx - px, ny - py) < 2:
                    cx, cy = nx, ny
        P = np.exp(-(((xi + wx).ravel() - cx) ** 2 + ((yi + wy).ravel() - cy) ** 2) / (2 * psig ** 2))
        P /= 2 * np.pi * psig ** 2
        ann = m & ~core
        c0 = float(np.median((n - b)[ann])) if ann.any() else 0.0
        A0 = max(net, 0.0) + 1.0
        A, c, sA = _poisson_fit(n[m], b[m], P[m], A0, c0)
        # conventional summation integration on the same pixels, for the dose-efficiency comparison:
        # aperture of radius 2.5 sigma, local background from the outer pixels of the window,
        # sigma^2 = sum(peak counts) + (N_peak / N_bg)^2 sum(background counts), rescaled by the
        # profile fraction inside the aperture so that it estimates the same total intensity
        rr = np.hypot((xi + wx).ravel() - cx, (yi + wy).ravel() - cy)
        ap = m & (rr < min(2.5 * psig, half))
        bgp = m & (rr >= min(2.5 * psig, half))
        f_ap = float(P[ap].sum())
        if ap.sum() >= 5 and bgp.sum() >= 10 and f_ap > 0.3:
            loc = float(np.mean((n - b)[bgp]))
            I_box = float((n[ap] - b[ap] - loc).sum()) / f_ap
            var = n[ap].sum() + (ap.sum() / bgp.sum()) ** 2 * n[bgp].sum()
            s_box = float(np.sqrt(max(var, 1.0))) / f_ap
        else:
            I_box, s_box = np.nan, np.nan
        out.append((*h, A, sA, cx, cy, np.linalg.norm(gv), sr, observed, I_box, s_box))
    arr = np.array(out, float).reshape(-1, 12)
    return IntensityTable(idx.frame, arr[:, :3].astype(int), arr[:, 3], arr[:, 4], arr[:, 5],
                          arr[:, 6], arr[:, 7], arr[:, 8], arr[:, 9].astype(bool), psig,
                          arr[:, 10], arr[:, 11])


def self_calibrate(indexings: list[Indexing], min_indexed: int = 12) -> dict:
    """Global detector scale (camera-length correction) from well-indexed frames."""
    sc = np.array([r.scale for r in indexings if r.ok and r.n_indexed >= min_indexed])
    if sc.size == 0:
        return {"scale": 1.0, "scale_mad": np.nan, "n_frames": 0}
    med = float(np.median(sc))
    mad = float(np.median(np.abs(sc - med)) * 1.4826)
    return {"scale": med, "scale_mad": mad, "n_frames": int(sc.size)}
