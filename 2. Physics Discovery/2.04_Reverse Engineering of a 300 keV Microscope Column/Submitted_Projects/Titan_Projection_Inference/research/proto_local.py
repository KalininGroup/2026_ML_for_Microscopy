"""Prototype: local-frequency (chirp-aware) lattice estimator.

SCRIPT DE INVESTIGACIÓN — no forma parte del pipeline de producción ni de la
entrega.  No lee el estado oculto del oráculo.

The illuminated patch spans only ~3 grating periods, so the FFT peak is biased
by the hard edge of the patch and by the chirp (the magnification varies across
the illuminated disc).  This estimator demodulates the image at the FFT peak,
low-pass filters, fits a quadratic to the resulting phase and reads the local
frequency at the patch centroid, i.e. the frequency at the centre of the
illumination where the paraxial magnification applies.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import measure  # noqa: E402


def local_frequency(patch: np.ndarray, k0: np.ndarray, *, sigma_frac: float = 0.6,
                    min_weight: float = 0.15) -> np.ndarray | None:
    """Local spatial-frequency vector (cycles/pixel, row direction = +index) at the centroid."""
    h, w = patch.shape
    if min(h, w) < 8:
        return None
    k0 = np.asarray(k0, float)
    norm = float(np.linalg.norm(k0))
    if not np.isfinite(norm) or norm <= 0:
        return None
    period_px = 1.0 / norm

    rows, cols = np.indices((h, w), dtype=float)
    demod = patch.astype(complex) * np.exp(-2j * np.pi * (k0[0] * cols + k0[1] * rows))
    sigma = max(0.5, sigma_frac * period_px)
    z = (gaussian_filter(demod.real, sigma, mode="constant")
         + 1j * gaussian_filter(demod.imag, sigma, mode="constant"))

    total = float(patch.sum())
    if total <= 0:
        return None
    cx = float((patch * cols).sum() / total)
    cy = float((patch * rows).sum() / total)
    scale = 0.5 * max(h, w)
    dx, dy = (cols - cx) / scale, (rows - cy) / scale

    amp = np.abs(z)
    peak = float(amp.max())
    if peak <= 0:
        return None
    weight = amp ** 2
    weight[amp < min_weight * peak] = 0.0
    if weight.sum() <= 0:
        return None

    theta = np.angle(z)
    design = np.stack([np.ones_like(dx), dx, dy, dx * dx, dx * dy, dy * dy], axis=-1)
    coef = _wls(design, theta, weight)
    if coef is None:
        return None
    residual = theta - np.einsum("ijk,k->ij", design, coef)
    spread = float(np.ptp(residual[weight > 0])) if (weight > 0).any() else 0.0
    if spread > math.pi:                       # unwrap and refit
        theta = _unwrap2(theta, weight)
        coef = _wls(design, theta, weight)
        if coef is None:
            return None
    # gradient of the phase at the centroid, in rad/pixel -> cycles/pixel.
    # The demodulated phase is phi(u) - 2*pi*k0.u, so the local frequency is
    # k0 plus that gradient.
    return np.asarray(k0, float) + np.array([coef[1], coef[2]]) / (2.0 * np.pi * scale)


def _wls(design: np.ndarray, values: np.ndarray, weight: np.ndarray) -> np.ndarray | None:
    w = weight.ravel()
    A = design.reshape(-1, design.shape[-1]) * w[:, None]
    b = values.ravel() * w
    normal = A.T @ A
    try:
        return np.linalg.solve(normal, A.T @ b)
    except np.linalg.LinAlgError:
        return None


def _unwrap2(theta: np.ndarray, weight: np.ndarray) -> np.ndarray:
    out = np.unwrap(theta, axis=1)
    out = np.unwrap(out, axis=0)
    return out


def lattice_local(patch: np.ndarray, pixel_size_m: float, *, pad: int = measure.PAD,
                  sigma_frac: float = 0.22) -> dict | None:
    """Lattice of a patch with the FFT pair search plus the chirp-aware refinement."""
    base = measure.lattice_once(patch, pixel_size_m, pad=pad, sigma_frac=sigma_frac)
    if base is None:
        return None
    n = int(max(patch.shape) * pad)
    kvecs = []
    for key in ("k1_bin", "k2_bin"):
        k0 = np.array(base[key], float) / n          # cycles/pixel
        kloc = local_frequency(patch, k0)
        kvecs.append(kloc if kloc is not None else k0)
    k1, k2 = kvecs
    det = abs(k1[0] * k2[1] - k1[1] * k2[0])
    if det <= 0:
        return None
    magnification = pixel_size_m / (measure.GRATING_PERIOD_M * math.sqrt(det))
    out = dict(base)
    out["period_m"] = magnification * measure.GRATING_PERIOD_M
    out["magnification"] = magnification
    out["k1"] = k1.tolist()
    out["k2"] = k2.tolist()
    out["period_px"] = 1.0 / math.sqrt(det)
    out["angle_deg"] = math.degrees(math.atan2(-0.5 * (k1[1] + k2[1]), 0.5 * (k1[0] + k2[0])))
    out["period1_m"] = pixel_size_m / float(np.linalg.norm(k1)) if np.linalg.norm(k1) else float("nan")
    out["period2_m"] = pixel_size_m / float(np.linalg.norm(k2)) if np.linalg.norm(k2) else float("nan")
    return out


if __name__ == "__main__":
    import json
    from pathlib import Path

    import measure as M

    run = Path("outputs/run_L1_seed3")
    man = json.loads((run / "manifest.json").read_text())
    obs = json.loads(Path("outputs/observables_L1_seed3.json").read_text())
    by_id = {s["shot_id"]: s for s in obs["shots"]}
    parax = {0: 1442.5, 4: 1785.9, 8: 1532.2, 9: 2236.5, 12: 597.0,
             13: 2456.5, 16: 339.2, 21: 1514.4, 31: 1525.6}
    print(f"{'idx':>4} {'label':26} {'parax':>8} {'FFT':>8} {'local':>8} {'loc/par':>8}")
    for idx in sorted(parax):
        rec = man["images"][idx]
        img = np.load(run / rec["path"]).astype(float)
        patch, _ = M.extract_patch(img, 0.12, 8)
        fft = M.lattice_once(patch, 56e-6)
        loc = lattice_local(patch, 56e-6)
        f = fft["period_m"] / M.GRATING_PERIOD_M if fft else float("nan")
        l = loc["magnification"] if loc else float("nan")
        print(f"{idx:4} {rec['label'][:26]:26} {parax[idx]:8.1f} {f:8.1f} {l:8.1f} {l / parax[idx]:8.4f}")
