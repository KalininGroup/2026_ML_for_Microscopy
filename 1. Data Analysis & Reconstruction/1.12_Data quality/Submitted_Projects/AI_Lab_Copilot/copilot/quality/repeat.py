"""Which detail is real? Agreement with an independent repeat scan, and its prediction from one scan.

Real AFM data has no label for "signal" and "noise". A second scan of the same spot provides one: what is on
the sample comes back, noise does not. This module
    measures  the agreement of two scans of one spot per detail size (`measure`), after removing the drift
    predicts  the same curve from a single scan, from its forward and backward pass only (`predict`)
so the prediction can be tested on scans that have a repeat, and used on scans that have none.

Model. Forward F and backward B of a frame show the same surface with opposite feedback lag, plus noise that is
independent between the passes. The lag (and a scanner offset) only turns the phase between F and B along the
fast axis. `pass_phase` fits it as phi(k) = a k + b k^3 and `combine` removes half of it from each pass before
averaging. Per band of detail size, with c = correlation of F and B after the phase is removed, the mean of
the two passes has the reliability 2 c / (1 + c) (Spearman-Brown); two equally good scans of one spot agree
to the same value. `trusted_nm` is the size where the curve falls below 0.5.

What agreement does not show: that the structure is the true surface. Tip broadening, the damping of fine detail
by the loop, scanner distortion and line-locked vibration repeat as well.

Registration of a pair (`align`): integer shift from the cross-correlation, then a smooth drift field (quadratic
in x, cubic in y) through block shifts. Both use only structure coarser than FIT_NM, so agreement at finer
sizes is not fitted. Coarser bands are fitted and judged on the same structure; the null tests cover that.

Self-check (simulation), from the repo root: `conda run -n microhack python -m copilot.quality.repeat`.
"""
from __future__ import annotations

import math
import sys

import numpy as np
from scipy import ndimage, optimize

__all__ = ["EDGES_NM", "level", "pass_phase", "combine", "align", "band_agreement", "trusted_nm", "predict", "measure"]

EDGES_NM = (200.0, 60.0, 40.0, 28.0, 20.0, 16.0, 13.0, 11.0, 9.0, 7.5, 6.0, 5.0, 4.2)
FIT_NM = 30.0
THRESHOLD = 0.5
_EDGE = 12                                  # px cut off around an aligned pair


def level(a) -> np.ndarray:
    """Each line's median removed, then the mean."""
    a = np.asarray(a, dtype=np.float64)
    a = a - np.median(a, axis=1, keepdims=True)
    return a - a.mean()


def _window(shape) -> np.ndarray:
    return np.hanning(shape[0])[:, None] * np.hanning(shape[1])[None]


def _fft(a) -> np.ndarray:
    return np.fft.fft2((a - a.mean()) * _window(a.shape))


def pass_phase(forward, backward) -> tuple[float, float]:
    """(a, b) of phi(k) = a k + b k^3, k in rad/px along x, so that B^ = F^ exp(-i phi) for the common signal."""
    f, g = _fft(level(forward)), _fft(level(backward))
    n = f.shape[1]
    j = np.arange(1, n // 2)
    k, c = 2 * np.pi * j / n, (f * np.conj(g)).sum(axis=0)[j]

    def loss(p):
        return -float(np.real(c * np.exp(-1j * (p[0] * k + p[1] * k ** 3))).sum())

    grid = [(loss((a, 0.0)), a) for a in np.arange(-6.0, 6.01, 0.25)]
    fit = optimize.minimize(loss, (min(grid)[1], 0.0), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9})
    return float(fit.x[0]), float(fit.x[1])


def _turn(a, phase, part: float) -> np.ndarray:
    k = 2 * np.pi * np.fft.fftfreq(a.shape[1])
    return np.real(np.fft.ifft(np.fft.fft(a, axis=1) * np.exp(1j * part * (phase[0] * k + phase[1] * k ** 3)), axis=1))


def combine(forward, backward, phase=None) -> np.ndarray:
    """Mean of the two levelled passes with their phase difference removed (half from each)."""
    phase = pass_phase(forward, backward) if phase is None else phase
    return 0.5 * (_turn(level(forward), phase, -0.5) + _turn(level(backward), phase, 0.5))


def band_agreement(a, b, pixel_size_nm: float) -> np.ndarray:
    """Correlation of two images of the same area per band of detail size (EDGES_NM). Slow-axis frequencies below
    2 cycles per image are left out (line levelling)."""
    fa, fb = _fft(a), _fft(b)
    ky, kx = np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1])
    k = np.hypot(ky[:, None], kx[None]) / pixel_size_nm
    use = np.broadcast_to(np.abs(ky)[:, None] > 2.0 / a.shape[0], k.shape)
    out = []
    for hi, lo in zip(EDGES_NM, EDGES_NM[1:]):
        q = use & (k >= 1 / hi) & (k < 1 / lo)
        den = math.sqrt(float((np.abs(fa[q]) ** 2).sum()) * float((np.abs(fb[q]) ** 2).sum()))
        out.append(float(np.real(fa[q] * np.conj(fb[q])).sum()) / den if den > 0 else math.nan)
    return np.array(out)


def trusted_nm(curve, threshold: float = THRESHOLD) -> float:
    """Detail size where the agreement first falls below the threshold towards finer detail (log-interpolated
    between band centres); the finest band centre if it never does, inf if the coarsest band is below."""
    size = np.sqrt(np.array(EDGES_NM[:-1]) * np.array(EDGES_NM[1:]))
    low = np.flatnonzero(~(np.asarray(curve) >= threshold))
    if low.size == 0:
        return float(size[-1])
    i = int(low[0])
    if i == 0 or not np.isfinite(curve[i]):
        return math.inf if i == 0 else float(size[i - 1])
    t = (curve[i - 1] - threshold) / (curve[i - 1] - curve[i])
    return float(np.exp(np.log(size[i - 1]) + t * np.log(size[i] / size[i - 1])))


def predict(forward, backward, pixel_size_nm: float) -> dict:
    """From one scan: `pass_agreement` (forward against backward, phase removed), `curve` (expected agreement of the
    combined image with an independent repeat) and `trusted_nm`."""
    phase = pass_phase(forward, backward)
    c = band_agreement(_turn(level(forward), phase, -0.5), _turn(level(backward), phase, 0.5), pixel_size_nm)
    c0 = np.maximum(c, 0.0)
    curve = 2 * c0 / (1 + c0)
    return {"pass_agreement": c, "curve": curve, "trusted_nm": trusted_nm(curve), "phase": phase}


# ----------------------------------------------------------------------------------------------------------
# registration of two scans of one spot
# ----------------------------------------------------------------------------------------------------------
def _coarse(a, pixel_size_nm: float) -> np.ndarray:
    """Low-pass: nothing finer than FIT_NM is left (Fourier mask with a soft edge up to FIT_NM)."""
    k = np.hypot(np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None]) / pixel_size_nm * FIT_NM
    mask = np.where(k < 0.8, 1.0, np.where(k < 1.0, 0.5 + 0.5 * np.cos(np.pi * (k - 0.8) / 0.2), 0.0))
    return np.real(np.fft.ifft2(np.fft.fft2(a) * mask))


def _peak(a, b, reach: int) -> tuple[float, float]:
    """Shift (dy, dx) with a(y, x) = b(y - dy, x - dx), from the windowed cross-correlation, parabolic refinement."""
    c = np.fft.fftshift(np.real(np.fft.ifft2(_fft(a) * np.conj(_fft(b)))))
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    z = c[cy - reach:cy + reach + 1, cx - reach:cx + reach + 1]
    i, j = np.unravel_index(int(np.argmax(z)), z.shape)
    i, j = int(np.clip(i, 1, 2 * reach - 1)), int(np.clip(j, 1, 2 * reach - 1))

    def vertex(lo, mid, hi):
        d = lo - 2 * mid + hi
        return 0.5 * (lo - hi) / d if d < 0 else 0.0
    return i - reach + vertex(z[i - 1, j], z[i, j], z[i + 1, j]), j - reach + vertex(z[i, j - 1], z[i, j], z[i, j + 1])


def align(a, b, pixel_size_nm: float, *, reach: int = 90, blocks: int = 9, half: int = 48):
    """Bring b onto a. Returns (function that cuts an image of scan a to the common area, function that warps an
    image of scan b onto it, info). Fitted on structure coarser than FIT_NM only."""
    ca, cb = _coarse(a, pixel_size_nm), _coarse(b, pixel_size_nm)
    dy, dx = (int(round(v)) for v in _peak(ca, cb, reach))
    ny, nx = a.shape[0] - abs(dy), a.shape[1] - abs(dx)
    ya, xa, yb, xb = max(dy, 0), max(dx, 0), max(-dy, 0), max(-dx, 0)
    oa, ob = ca[ya:ya + ny, xa:xa + nx], cb[yb:yb + ny, xb:xb + nx]
    pts = []
    for y in np.linspace(half, ny - half, blocks).astype(int):
        for x in np.linspace(half, nx - half, blocks).astype(int):
            cut = (slice(y - half, y + half), slice(x - half, x + half))
            pts.append((y / ny, x / nx, *_peak(oa[cut], ob[cut], 8)))
    pts = np.array(pts)

    def basis(y, x):
        return np.stack([np.ones_like(y), y, x, y * y, x * y, x * x, y ** 3], axis=-1)
    ok = np.ones(len(pts), dtype=bool)
    for _ in range(4):
        coef = np.linalg.lstsq(basis(pts[ok, 0], pts[ok, 1]), pts[ok, 2:], rcond=None)[0]
        res = np.abs(pts[:, 2:] - basis(pts[:, 0], pts[:, 1]) @ coef).max(axis=1)
        ok = res <= max(0.3, 2.5 * float(np.median(res)))
    yy, xx = np.mgrid[:ny, :nx]
    field = basis(yy / ny, xx / nx) @ coef
    inner = (slice(_EDGE, ny - _EDGE), slice(_EDGE, nx - _EDGE))

    def cut_a(im):
        return np.asarray(im)[ya:ya + ny, xa:xa + nx][inner]

    def warp_b(im):
        return ndimage.map_coordinates(im, [yy + yb - field[..., 0], xx + xb - field[..., 1]], order=5,
                                       mode="nearest")[inner]
    return cut_a, warp_b, {"shift_px": (dy, dx), "field_rms_px": float(field.std()), "blocks_used": int(ok.sum()),
                           "residual_px": float(np.median(res[ok]))}


def measure(forward_1, backward_1, forward_2, backward_2, pixel_size_nm: float) -> dict:
    """Measured agreement of two scans of one spot: `curve` (combined images), `same_pass` (mean of forward against
    forward and backward against backward), `overall` (plain correlation), `trusted_nm` and the registration."""
    m1, m2 = combine(forward_1, backward_1), combine(forward_2, backward_2)
    cut, warp, info = align(m1, m2, pixel_size_nm)
    a, b = cut(m1), warp(m2)
    curve = band_agreement(a, b, pixel_size_nm)
    same = [band_agreement(cut(level(p)), warp(level(q)), pixel_size_nm)
            for p, q in ((forward_1, forward_2), (backward_1, backward_2))]
    return {"curve": curve, "same_pass": np.mean(same, axis=0), "overall": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
            "trusted_nm": trusted_nm(curve), **info}


def _self_check() -> int:
    from dataclasses import replace

    from copilot.contracts import TipParams
    from copilot.samples.silicon import SILICON_NOISE, silicon_surface
    from copilot.sim.afm_sim import LoopParams, scan_image
    from copilot.sim.dilate import dilate_tips

    fails, px = [], 2.0

    def report(tag, ok, text):
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    big = dilate_tips(silicon_surface((440, 440), px, 5, 0.24, 3.7), TipParams(radius_nm=10.0), px)
    yy, xx = np.mgrid[:400, :400].astype(float)

    def scan(dy, dx, seed, factor=1.0, surface=big):
        ideal = ndimage.map_coordinates(surface, [yy + 20 + dy * yy / 400, xx + 20 + dx], order=5)
        noise = replace(SILICON_NOISE, sensor_pm_rthz=factor * SILICON_NOISE.sensor_pm_rthz)
        s = scan_image(ideal, pixel_size_nm=px, line_rate_hz=2.0, loop=LoopParams(Ki=1400.0), noise=noise, scan_seed=seed)
        return s["height_trace"], s["height_retrace"]

    show = lambda v: " ".join(f"{x:.2f}" for x in v)                                             # noqa: E731
    for factor in (1.0, 2.5):
        one, two = scan(0, 0, 1, factor), scan(4.3, -9.6, 2, factor)
        p, m = predict(*one, px), measure(*one, *two, px)
        gap = np.abs(p["curve"] - m["curve"])
        report(f"noise x{factor:g}", gap.max() < 0.12 and abs(p["trusted_nm"] / m["trusted_nm"] - 1) < 0.1,
               f"predicted {show(p['curve'])} ({p['trusted_nm']:.1f} nm) | measured {show(m['curve'])} "
               f"({m['trusted_nm']:.1f} nm) | largest gap {gap.max():.2f}, shift {m['shift_px']}")
    other = dilate_tips(silicon_surface((440, 440), px, 77, 0.24, 3.7), TipParams(radius_nm=10.0), px)
    null = measure(*scan(0, 0, 1), *scan(0, 0, 3, surface=other), px)["curve"]
    report("null", np.abs(null[3:]).max() < 0.12, f"different spots, whole pipeline: {show(null)}")
    if fails:
        print(f"FAILED: {', '.join(fails)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(_self_check())
