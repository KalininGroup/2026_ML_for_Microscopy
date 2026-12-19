"""Stand-in sample generators and tip dilation for the metric bench, until track B delivers its own.

Three functions with the signatures track B plans, so `copilot.quality.bench` can swap them:
    silicon_surface(shape, pixel_size_nm, seed, sq_nm=0.2, corr_nm=7.0)   rough silicon (random, isotropic)
    structured_surface(shape, pixel_size_nm, seed)                        beads and steps on a flat substrate
    dilate_parabolic(surface, pixel_size_nm, radius_nm)                   contact image of a parabolic tip
All heights in nm, arrays float64 indexed [row y = slow axis, column x = fast axis], deterministic in `seed`.

Needs numpy only (the self-check also uses scipy for an independent dilation).
Self-check, from the repo root: `conda run -n microhack python -m copilot.quality.placeholder`.
"""
from __future__ import annotations

import math
import sys

import numpy as np

__all__ = ["silicon_surface", "structured_surface", "dilate_parabolic"]


def _rng(seed, *key: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=key)))


def _check_grid(shape, pixel_size_nm) -> tuple[int, int]:
    ny, nx = (int(v) for v in shape)
    if ny < 2 or nx < 2:
        raise ValueError("shape must be (ny, nx) with at least 2 pixels per side")
    if not (pixel_size_nm > 0 and math.isfinite(pixel_size_nm)):
        raise ValueError("pixel_size_nm must be positive and finite")
    return ny, nx


def _rough(ny: int, nx: int, pixel_size_nm: float, rng: np.random.Generator, sq_nm: float,
           corr_nm: float) -> np.ndarray:
    """White noise filtered in Fourier space to the autocorrelation sq^2 exp(-(r / corr)^2); zero mean and
    rms exactly `sq_nm` over the image. The field is periodic in both directions (FFT)."""
    if sq_nm < 0 or not corr_nm > 0:
        raise ValueError("need sq_nm >= 0 and corr_nm > 0")
    white = rng.standard_normal((ny, nx))
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=pixel_size_nm)[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(nx, d=pixel_size_nm)[None, :]
    # power spectrum of a Gaussian autocorrelation is exp(-k^2 corr^2 / 4); the amplitude filter is its root
    z = np.fft.irfft2(np.fft.rfft2(white) * np.exp(-(kx * kx + ky * ky) * (corr_nm * corr_nm / 8.0)), s=(ny, nx))
    z -= z.mean()
    std = z.std()
    return z * (sq_nm / std) if std > 0 else z


def silicon_surface(shape, pixel_size_nm: float, seed, sq_nm: float = 0.2, corr_nm: float = 7.0) -> np.ndarray:
    """Isotropic random rough surface (ny, nx) in nm: Gaussian height distribution, autocorrelation
    sq_nm^2 exp(-(r / corr_nm)^2) (correlation length = 1/e distance), rms exactly `sq_nm`, mean 0.

    Defaults follow the Nanosurf "Roughness silicon" images (Sq about 0.2 nm, correlation length 6-8 nm).
    The same seed gives the same surface; the surface is periodic across the image borders.
    """
    ny, nx = _check_grid(shape, pixel_size_nm)
    return _rough(ny, nx, float(pixel_size_nm), _rng(seed), float(sq_nm), float(corr_nm))


def structured_surface(shape, pixel_size_nm: float, seed) -> np.ndarray:
    """One structured sample class (ny, nx) in nm: a flat substrate with 0.1 nm rms roughness (correlation
    length 7 nm), one or two straight 5 nm steps with sharp edges, and spherical-cap beads on top.

    Beads: 30-60 per um^2 (at least one), centres uniform over the image, cap height h uniform in 5-20 nm,
    sphere radius 1.5-4 h (base radius 1.4-2.6 h, edge slope 41-70 deg); overlapping beads merge by maximum.
    Steps: random direction, edge through the central 60 % of the image.
    """
    ny, nx = _check_grid(shape, pixel_size_nm)
    px = float(pixel_size_nm)
    z = _rough(ny, nx, px, _rng(seed, 1), 0.1, 7.0)
    rng = _rng(seed, 2)
    x = (np.arange(nx) * px)[None, :]
    y = (np.arange(ny) * px)[:, None]
    width, height = nx * px, ny * px

    for _ in range(int(rng.integers(1, 3))):
        angle = rng.uniform(0, np.pi)
        x0 = width * (0.5 + rng.uniform(-0.3, 0.3))
        y0 = height * (0.5 + rng.uniform(-0.3, 0.3))
        z += 5.0 * (((x - x0) * np.cos(angle) + (y - y0) * np.sin(angle)) > 0)

    n_beads = max(1, int(round(rng.uniform(30.0, 60.0) * width * height * 1e-6)))
    beads = np.zeros((ny, nx))
    for _ in range(n_beads):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        h = rng.uniform(5.0, 20.0)
        radius = h * rng.uniform(1.5, 4.0)
        base = math.sqrt(2 * radius * h - h * h)
        j0, j1 = max(0, int((cx - base) / px)), min(nx, int((cx + base) / px) + 2)
        i0, i1 = max(0, int((cy - base) / px)), min(ny, int((cy + base) / px) + 2)
        if j0 >= j1 or i0 >= i1:
            continue
        r2 = (x[:, j0:j1] - cx) ** 2 + (y[i0:i1] - cy) ** 2
        cap = np.sqrt(np.maximum(radius * radius - r2, 0.0)) - (radius - h)
        np.maximum(beads[i0:i1, j0:j1], cap, out=beads[i0:i1, j0:j1])
    return z + beads


def _dilate_axis(a: np.ndarray, drop: np.ndarray, axis: int) -> np.ndarray:
    """out[i] = max over d of a[i - d] - drop[|d|] along `axis` (pixels beyond the border do not exist)."""
    a = np.moveaxis(a, axis, -1)
    out = a.copy()
    n = a.shape[-1]
    for d in range(1, min(drop.size, n)):
        np.maximum(out[..., d:], a[..., :-d] - drop[d], out=out[..., d:])
        np.maximum(out[..., :-d], a[..., d:] - drop[d], out=out[..., :-d])
    return np.moveaxis(out, -1, axis)


def dilate_parabolic(surface, pixel_size_nm: float, radius_nm: float) -> np.ndarray:
    """Contact image (ny, nx, nm) of `surface` under the parabolic tip z = r^2 / (2 radius_nm):
    I(x, y) = max over (u, v) of surface(x - u, y - v) - (u^2 + v^2) / (2 radius_nm), the apex touching
    where nothing else does. Same convention as `copilot.contracts`: a sharp spike images as the tip.

    Exact: the paraboloid is a sum of a term in u and a term in v, so the 2D maximum is two 1D passes. The
    kernel stops where the tip is higher above its apex than the surface's peak-to-valley height (those
    points cannot touch). Pixels outside the image do not exist, so within one kernel width of the border
    the image is the dilation of the part that is there. The mean offset is not adjusted.
    """
    s = np.array(surface, dtype=np.float64)
    if s.ndim != 2 or not np.isfinite(s).all():
        raise ValueError("surface must be a finite 2D array")
    if not (pixel_size_nm > 0 and math.isfinite(pixel_size_nm) and radius_nm > 0 and math.isfinite(radius_nm)):
        raise ValueError("pixel_size_nm and radius_nm must be positive and finite")
    relief = float(np.ptp(s))
    half = int(math.floor(math.sqrt(2.0 * radius_nm * relief) / pixel_size_nm + 1e-9))
    if half == 0:
        return s
    drop = (np.arange(half + 1) * float(pixel_size_nm)) ** 2 / (2.0 * float(radius_nm))
    return _dilate_axis(_dilate_axis(s, drop, 1), drop, 0)


# ----------------------------------------------------------------------------------------------------------
# self-check
# ----------------------------------------------------------------------------------------------------------
def _acf(z: np.ndarray, lag: int, axis: int) -> float:
    a = np.moveaxis(z, axis, 0)
    return float(np.mean(a[lag:] * a[:-lag]) / np.mean(a * a))


def _self_check() -> int:
    from scipy import ndimage

    fails: list[str] = []

    def report(tag: str, ok: bool, text: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    # (a) silicon: rms, correlation, determinism ---------------------------------------------------------------
    px, corr = 2.0, 8.0
    z = silicon_surface((512, 512), px, seed=3, sq_nm=0.2, corr_nm=corr)
    same = np.array_equal(z, silicon_surface((512, 512), px, seed=3, sq_nm=0.2, corr_nm=corr))
    other = not np.array_equal(z, silicon_surface((512, 512), px, seed=4, sq_nm=0.2, corr_nm=corr))
    lags = (2, 4, 6)
    want = [math.exp(-(k * px / corr) ** 2) for k in lags]
    got_x = [_acf(z, k, 1) for k in lags]
    got_y = [_acf(z, k, 0) for k in lags]
    dev = max(abs(g - w) for g, w in zip(got_x + got_y, want + want))
    zd = silicon_surface((300, 500), px, seed=3)
    slope = float(np.std(np.diff(zd, axis=1)) / px)
    report("a", same and other and z.dtype == np.float64 and abs(z.std() - 0.2) < 1e-12 and abs(z.mean()) < 1e-12
           and dev < 0.04 and zd.shape == (300, 500) and abs(zd.std() - 0.2) < 1e-12,
           f"silicon 512 x 512, 2 nm/px, corr 8 nm: rms {z.std():.4f} nm, autocorrelation at 4/8/12 nm along x "
           + "/".join(f"{g:.3f}" for g in got_x) + ", along y " + "/".join(f"{g:.3f}" for g in got_y)
           + " (expected " + "/".join(f"{w:.3f}" for w in want) + f", tol 0.04); same seed bit-identical, other "
           f"seed differs; defaults (0.2 nm, 7 nm) on 300 x 500: rms slope {slope:.4f} nm/nm")

    # (b) structured: beads, steps, determinism ---------------------------------------------------------------
    s = structured_surface((500, 500), 2.0, seed=5)
    same = np.array_equal(s, structured_surface((500, 500), 2.0, seed=5))
    other = not np.array_equal(s, structured_surface((500, 500), 2.0, seed=6))
    relief = float(np.ptp(s))
    high = float(np.mean(s > np.median(s) + 2.5))
    tops = ndimage.label(s > ndimage.grey_opening(s, size=(151, 151)) + 4.0)[1]
    report("b", same and other and s.dtype == np.float64 and s.shape == (500, 500) and np.isfinite(s).all()
           and 9.0 < relief < 32.0 and 0.05 < high < 0.95 and 5 <= tops <= 70,
           f"structured 500 x 500, 2 nm/px: relief {relief:.1f} nm, {100 * high:.0f} % of the area more than "
           f"2.5 nm above the median, {tops} separate regions more than 4 nm above their surroundings (30-60 "
           f"beads/um^2, some merged); same seed bit-identical, other seed differs")

    # (c) dilation: spike -> inverted parabola, plane -> plane, against scipy's 2D grey dilation ----------------
    n, px, radius, height = 81, 2.0, 10.0, 6.0
    spike = np.zeros((n, n)); spike[n // 2, n // 2] = height
    yy, xx = np.mgrid[:n, :n]
    r2 = ((xx - n // 2) ** 2 + (yy - n // 2) ** 2) * px * px
    e_spike = float(np.abs(dilate_parabolic(spike, px, radius) - np.maximum(height - r2 / (2 * radius), 0)).max())
    flat = np.full((40, 60), 1.25)
    e_flat = float(np.abs(dilate_parabolic(flat, px, radius) - flat).max())
    sx, sy = 0.5, -0.3                                     # nm/nm: contact 2.5 and 1.5 px off the apex
    plane = sx * xx * px + sy * yy * px
    dp = dilate_parabolic(plane, px, radius) - plane
    lift = 0.5 * radius * (sx * sx + sy * sy)             # continuum offset of a tilted plane
    inner = dp[4:-4, 4:-4]                                # on the pixel grid up to px^2 / (8 R) less per axis
    rough = silicon_surface((96, 120), px, seed=1, sq_nm=2.0, corr_nm=7.0) + 3.0 * (np.arange(120) > 70)[None, :]
    half = int(math.sqrt(2 * 40.0 * np.ptp(rough)) / px)
    k = np.arange(-half, half + 1) * px
    tip = -(k[None, :] ** 2 + k[:, None] ** 2) / (2 * 40.0)
    ref = ndimage.grey_dilation(rough, structure=tip, mode="constant", cval=-1e300)
    mine = dilate_parabolic(rough, px, 40.0)
    e_ref = float(np.abs(mine - ref).max())
    report("c", e_spike < 1e-12 and e_flat == 0.0 and float(np.ptp(inner)) < 1e-11 and float(inner.mean()) > 1.0
           and lift - px * px / (4 * radius) - 1e-12 <= float(inner.mean()) <= lift + 1e-12 and e_ref < 1e-12
           and bool((mine >= rough).all()),
           f"parabolic tip R {radius:.0f} nm: a {height:.0f} nm spike images as the inverted parabola (max dev "
           f"{e_spike:.1e} nm); flat plane unchanged; tilted plane = plane + {inner.mean():.5f} nm (continuum "
           f"R |slope|^2 / 2 = {lift:.5f}), residual {np.ptp(inner):.1e} nm away from the border; rough surface "
           f"with a step, R 40 nm: max dev from scipy's 2D grey dilation with the full paraboloid {e_ref:.1e} nm")

    if fails:
        print(f"FAILED: {', '.join(fails)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(_self_check())
