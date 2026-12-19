"""Registration of a TEM series to its stage log.

Convention (verified on dev, amorphous cases, with free phase correlation): with the stage log converted to pixels
p_k = stage_nm[k] * 10 / pixel_A = (x_k, y_k), the frame k shifted by (dy, dx) = (y_k - y_j, x_k - x_j) lines up with
frame j. A shift (dy, dx) applied to an image moves its content by +dy rows and +dx columns.

The stage readout error is ~0.02 nm (README), i.e. 0.75 px for graphene (0.268 A px), 0.22 px for Au/Si/STO and
0.11 px for apoferritin. Anything measured beyond a few sigma of that is drift the log does not show.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

STAGE_SIGMA_NM = 0.02


def stage_px(stage_nm: np.ndarray, pixel_A: float) -> np.ndarray:
    """(N, 2) array of (dy, dx) in pixels, relative to frame 0."""
    p = np.asarray(stage_nm, float) * 10.0 / pixel_A
    p = p - p[0]
    return p[:, ::-1].copy()


def fshift(a: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Sub-pixel shift through the Fourier domain (periodic; crop the wrapped border afterwards)."""
    ky = np.fft.fftfreq(a.shape[0])[:, None]
    kx = np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (ky * dy + kx * dx))).real


def _overlap_slices(n: int, d: int):
    """Slices of a (fixed) and b (moving, shifted by integer d) that overlap: a[i] ~ b[i - d]."""
    if d >= 0:
        return slice(d, n), slice(0, n - d)
    return slice(0, n + d), slice(-d, n)


def chi2_int(a: np.ndarray, b: np.ndarray, dy: int, dx: int, margin: int = 1) -> tuple[float, int]:
    """Poisson chi2 per pixel of a vs b moved by integer (dy, dx), with a fitted scale. Returns (chi2/px, npx)."""
    n0, n1 = a.shape
    sa0, sb0 = _overlap_slices(n0, dy)
    sa1, sb1 = _overlap_slices(n1, dx)
    A = a[sa0, sa1]
    B = b[sb0, sb1]
    if A.size < 400:
        return np.inf, 0
    if margin:
        A = A[margin:-margin, margin:-margin]
        B = B[margin:-margin, margin:-margin]
    s = A.mean() / max(B.mean(), 1e-9)
    r = A - s * B
    v = A.mean() + s * s * B.mean()
    return float((r * r).mean() / v), A.size


@dataclass
class PairReg:
    shift: np.ndarray        # (dy, dx) measured: shift b by this to match a
    logged: np.ndarray       # (dy, dx) predicted by the stage log
    chi2_best: float         # chi2/px at the measured shift (sub-pixel, Fourier)
    chi2_logged: float       # chi2/px at the logged shift (sub-pixel, Fourier)
    chi2_int_near: float     # best integer-grid chi2 within the readout tolerance of the log
    chi2_int_far: float      # best integer-grid chi2 anywhere in the search window
    far_shift: np.ndarray    # where the far optimum is

    @property
    def residual(self) -> np.ndarray:
        return self.shift - self.logged


def masked_chi2(a: np.ndarray, b_shifted: np.ndarray, crop: int, trim: float = 0.0, var_sigma: float = 2.0):
    """Per-pixel Poisson chi2 between a and an already shifted b on the central crop, with a fitted scale.

    trim: fraction of the largest z^2 values dropped (robust to isolated defect pixels).
    Returns (chi2/px, z map on the crop)."""
    A = a[crop:-crop, crop:-crop] if crop else a
    B = b_shifted[crop:-crop, crop:-crop] if crop else b_shifted
    s = A.mean() / max(B.mean(), 1e-9)
    var = gaussian_filter(A, var_sigma) + s * s * gaussian_filter(np.clip(B, 0, None), var_sigma)
    z = (A - s * B) / np.sqrt(np.maximum(var, 1.0))
    z2 = (z * z).ravel()
    if trim > 0:
        k = int(len(z2) * (1 - trim))
        z2 = np.partition(z2, k)[:k]
    return float(z2.mean()), z


def chi2_int_map(a: np.ndarray, b: np.ndarray, margin: int = 1, min_px: int = 400):
    """chi2/px (fitted scale) of a vs b moved by every integer shift, via FFT correlations of overlap sums.

    Returns an array C of shape (2n-1, 2n-1) with C[dy + n - 1, dx + n - 1]. Identical in definition to
    chi2_int() except that the margin is applied to the full frames (not to each overlap)."""
    n0, n1 = a.shape
    if margin:
        a = a[margin:-margin, margin:-margin]
        b = b[margin:-margin, margin:-margin]
    m0, m1 = a.shape
    P0, P1 = 2 * m0, 2 * m1
    fa = lambda x: np.fft.rfft2(x, (P0, P1))
    one = np.ones_like(a)
    A, A2, B, B2, O = fa(a), fa(a * a), fa(b), fa(b * b), fa(one)
    corr = lambda X, Y: np.fft.irfft2(X * np.conj(Y), (P0, P1))  # sum_i x[i] y[i - d]
    SAB, SA, SA2 = corr(A, B), corr(A, O), corr(A2, O)
    SB, SB2, N = corr(O, B), corr(O, B2), np.rint(corr(O, O))
    idx0 = np.r_[P0 - (m0 - 1):P0, 0:m0]
    idx1 = np.r_[P1 - (m1 - 1):P1, 0:m1]
    g = lambda X: X[np.ix_(idx0, idx1)]
    SAB, SA, SA2, SB, SB2, N = map(g, (SAB, SA, SA2, SB, SB2, N))
    with np.errstate(all="ignore"):
        sc = SA / np.maximum(SB, 1e-9)
        r = SA2 - 2 * sc * SAB + sc * sc * SB2
        v = SA / N + sc * sc * SB / N
        C = r / N / v
    C[N < min_px] = np.inf
    # pad to (2n-1) indexing with the original n (margin removed shrinks the range by 2*margin)
    out = np.full((2 * n0 - 1, 2 * n1 - 1), np.inf)
    o0, o1 = n0 - m0, n1 - m1
    out[o0:o0 + C.shape[0], o1:o1 + C.shape[1]] = C
    return out


def register_pair(a: np.ndarray, b: np.ndarray, logged: np.ndarray, pixel_A: float, search_px: int = 12,
                  crop: int | None = None) -> PairReg:
    """Find the shift of b that best matches a, near the stage-log prediction and anywhere within search_px.

    1. Integer chi2 map (FFT) within +-search_px of round(logged).
    2. Near optimum: best integer shift within max(1, 3 sigma_stage) (+0.71) px of the log.
    3. Sub-pixel refinement of the near optimum: 3x3 grids at 0.5, 0.25, 0.1 px steps (Fourier shifts).
    """
    logged = np.asarray(logged, float)
    n = a.shape[0]
    tol = max(1.0, 3 * STAGE_SIGMA_NM * 10 / pixel_A)
    c0 = np.round(logged).astype(int)
    C = chi2_int_map(a, b)
    dys = np.arange(c0[0] - search_px, c0[0] + search_px + 1)
    dxs = np.arange(c0[1] - search_px, c0[1] + search_px + 1)
    DY, DX = np.meshgrid(dys, dxs, indexing="ij")
    ok = (np.abs(DY) < n) & (np.abs(DX) < n)
    vals = np.full(DY.shape, np.inf)
    vals[ok] = C[DY[ok] + n - 1, DX[ok] + n - 1]
    jf = np.unravel_index(np.argmin(vals), vals.shape)
    far = (vals[jf], np.array([DY[jf], DX[jf]]))
    near_m = np.hypot(DY - logged[0], DX - logged[1]) <= tol + 0.71
    vn = np.where(near_m, vals, np.inf)
    jn = np.unravel_index(np.argmin(vn), vn.shape)
    near = (vn[jn], np.array([DY[jn], DX[jn]]))
    if not np.isfinite(near[0]):
        near = (np.inf, c0)
    if crop is None:
        crop = int(np.ceil(np.abs(logged).max())) + search_px // 2 + 3
        crop = min(crop, n // 2 - 10)
    cache = {}

    def ev(sh):
        key = (round(sh[0], 3), round(sh[1], 3))
        if key not in cache:
            cache[key] = masked_chi2(a, fshift(b, *sh), crop)[0]
        return cache[key]

    best = np.asarray(near[1], float)
    bv = ev(best)
    for step in (0.5, 0.25, 0.1):
        improved = True
        while improved:
            improved = False
            for ddy in (-step, 0, step):
                for ddx in (-step, 0, step):
                    s_ = best + (ddy, ddx)
                    if np.hypot(*(s_ - near[1])) > 1.5:
                        continue
                    v = ev(s_)
                    if v < bv - 1e-12:
                        bv, best_new = v, s_
                        improved = True
            if improved:
                best = best_new
    chi_log = ev(logged)
    return PairReg(shift=best, logged=logged, chi2_best=bv, chi2_logged=chi_log,
                   chi2_int_near=near[0], chi2_int_far=far[0], far_shift=far[1])
