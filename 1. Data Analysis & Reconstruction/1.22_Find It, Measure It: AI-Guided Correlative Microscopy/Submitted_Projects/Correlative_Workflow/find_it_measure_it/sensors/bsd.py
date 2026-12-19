"""BSD quadrant height calibration and reconstruction."""

from __future__ import annotations

import numpy as np
from scipy import fft

from find_it_measure_it.imaging import band_pass
from find_it_measure_it.core import Scene


def slopes(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """Return slope-like contrasts from the four BSD quadrant channels and their joint valid mask."""
    ne, nw, se, sw = (scene.channels[f"bsd_{q}"] for q in ("ne", "nw", "se", "sw"))
    quadrants = np.stack([c.data for c in (ne, nw, se, sw)])
    mask = np.logical_and.reduce([c.mask & np.isfinite(c.data) for c in (ne, nw, se, sw)])
    total = quadrants.sum(axis=0)
    mask &= np.isfinite(total) & (total > 0)
    xx = np.divide(
        quadrants[0] + quadrants[3] - quadrants[1] - quadrants[2],
        total,
        out=np.zeros_like(total, dtype=float),
        where=mask,
    )
    ew = np.divide(
        quadrants[0] + quadrants[2] - quadrants[1] - quadrants[3],
        total,
        out=np.zeros_like(total, dtype=float),
        where=mask,
    )
    return np.stack([xx, ew]), mask


def calibrate_G(
    s: np.ndarray, height_nm: np.ndarray, mask: np.ndarray, px_nm: float, band_px: tuple[float, float] = (1.0, 40.0)
) -> tuple[np.ndarray, np.ndarray]:
    """Fit G (2 × 2) in s = G · [∂h/∂x, ∂h/∂y], and return the unfiltered residual s − G · ∇h, zero outside the mask.

    Height is NaN where there is no measurement: the central gradient exists only with both neighbors, and the mask is
    restricted to it.
    """
    gy, gx = np.gradient(height_nm, px_nm)
    grad = np.stack([gx, gy])
    m = mask & np.isfinite(grad).all(axis=0) & np.isfinite(s).all(axis=0)
    fs = np.stack([band_pass(c, m, *band_px) for c in s])
    fg = np.stack([band_pass(c, m, *band_px) for c in grad])
    G = np.linalg.lstsq(fg[:, m].T, fs[:, m].T, rcond=None)[0].T
    return G, np.where(m[None], s - np.einsum("ij,jyx->iyx", G, grad), 0.0)


def radial_density(field_names: np.ndarray, mask: np.ndarray, n_rings: int = 48) -> np.ndarray:
    """Cross-spectral density (y, x, c, c) of the fields over the mask, per mask pixel.

    The mean of each field is removed within the mask: a constant offset, clipped by the mask, would leak into the
    frequencies of the clip.
    """
    field_names = np.asarray(field_names, dtype=float)
    if field_names.ndim == 2:
        field_names = field_names[None]
    cleaned = np.where(mask[None], field_names - field_names[:, mask].mean(axis=1)[:, None, None], 0.0)
    spectra = fft.fft2(cleaned, axes=(-2, -1))
    cross_spectra = np.einsum("iyx,jyx->yxij", spectra, np.conj(spectra)) / mask.sum()
    fy = fft.fftfreq(mask.shape[0])
    fx = fft.fftfreq(mask.shape[1])
    radius = np.hypot(fy[:, None], fx[None, :])
    positive = radius > 0
    edges = np.geomspace(radius[positive].min(), radius.max() * (1 + 1e-12), n_rings + 1)
    ring = np.clip(np.digitize(radius, edges) - 1, 0, n_rings - 1)
    output = np.zeros_like(cross_spectra)
    for i in range(n_rings):
        m = positive & (ring == i)
        if m.any():
            output[m] = cross_spectra[m].mean(axis=0)
    return output


def wiener_height_fc(
    s: np.ndarray, mask: np.ndarray, G: np.ndarray, px_nm: float, S_noise: np.ndarray, S_height: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct height from slope-like signals with a Fourier-domain Wiener filter.

    px_nm is the pixel size in nm; S_noise and S_height are the noise and height power spectra. Returns the height and
    its variance.
    """
    ny, nx = mask.shape
    sy = np.sin(2 * np.pi * fft.fftfreq(ny)) / px_nm
    sx = np.sin(2 * np.pi * fft.fftfreq(nx)) / px_nm
    ky, kx = np.meshgrid(sy, sx, indexing="ij")
    d = np.stack([kx, ky])
    a = 1j * np.einsum("ij,jyx->iyx", G, d)
    sh = fft.fft2(np.where(mask[None], s - s[:, mask].mean(axis=1)[:, None, None], 0.0), axes=(-2, -1))
    inv_n = np.linalg.pinv(S_noise)
    numerator = np.einsum("iyx,yxij,jyx->yx", np.conj(a), inv_n, sh)
    info = np.einsum("iyx,yxij,jyx->yx", np.conj(a), inv_n, a).real
    prior = np.maximum(S_height[..., 0, 0].real, 1e-12)
    P = info + 1 / prior
    H = np.divide(numerator, P, out=np.zeros_like(numerator), where=P > 0)
    H[0, 0] = 0
    V = np.divide(1.0, P, out=np.zeros_like(P), where=P > 0)
    height = fft.ifft2(H).real
    return np.where(mask, height, 0.0), V


def band_variance(V: np.ndarray, s1_px: float, s2_px: float) -> float:
    """Variance of spectrum V in the band between scales s1_px and s2_px, in pixels."""
    fy = fft.fftfreq(V.shape[0]) * 2 * np.pi
    fx = fft.fftfreq(V.shape[1]) * 2 * np.pi
    k2 = fy[:, None] ** 2 + fx[None, :] ** 2
    b = np.exp(-(s1_px**2) * k2 / 2) - np.exp(-(s2_px**2) * k2 / 2)
    return float(np.sum(V * b**2) / V.size)
