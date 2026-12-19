"""Physics features: the log power spectrum of an SEM image, binned by radius and angle.

Why this works (the story for the judges):
    image spectrum  P(k, theta) = |O(k)|^2 * MTF(k, theta)^2
The specimen term |O(k)|^2 is unknown and changes from sample to sample, but it is
the same in every image of one region. Taking the LOG and subtracting two images of
the same region taken at different focus settings ("phase diversity") cancels the
specimen and leaves only the change in the beam's MTF:
    log P_probe - log P_current = 2 log MTF_probe - 2 log MTF_current
Defocus widens the probe in all directions (an isotropic change with radius), while
astigmatism widens it more along one axis than the other (a cos(2 theta) pattern
across the angular bins). The sign of the astigmatism flips the orientation of that
pattern, and the +/- focus probes break the over/under-focus ambiguity.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class SpectrumConfig:
    n_angles: int = 8           # angular slices over [0, pi) (the spectrum is point-symmetric)
    n_bands: int = 8            # radial bands
    r_min: float = 0.02         # in units of Nyquist (0..1)
    r_max: float = 0.75

    @property
    def n_features(self) -> int:
        return self.n_angles * self.n_bands


DEFAULT = SpectrumConfig()


@lru_cache(maxsize=8)
def _layout(h: int, w: int, cfg: SpectrumConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hann window, region label per pixel (-1 = unused) and pixel count per region."""
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fy = np.fft.fftfreq(h)[:, None] * 2.0          # cycles/pixel scaled so Nyquist = 1
    fx = np.fft.fftfreq(w)[None, :] * 2.0
    r = np.sqrt(fx**2 + fy**2)
    theta = np.mod(np.arctan2(fy, fx), np.pi)       # fold to [0, pi)
    edges = np.geomspace(cfg.r_min, cfg.r_max, cfg.n_bands + 1)
    band = np.searchsorted(edges, r, side="right") - 1
    ang = np.minimum((theta / np.pi * cfg.n_angles).astype(np.int64), cfg.n_angles - 1)
    valid = (band >= 0) & (band < cfg.n_bands)
    labels = np.where(valid, ang * cfg.n_bands + band, -1).astype(np.int64)
    counts = np.bincount(labels[valid], minlength=cfg.n_features).astype(np.float64)
    return win, labels.ravel(), np.maximum(counts, 1.0)


def log_spectrum(img: np.ndarray, cfg: SpectrumConfig = DEFAULT) -> np.ndarray:
    """Mean log power per (angle, band) region, shape (n_angles * n_bands,)."""
    a = np.asarray(img, dtype=np.float32)
    a = a - a.mean()
    win, labels, counts = _layout(a.shape[0], a.shape[1], cfg)
    p = np.abs(np.fft.fft2(a * win)) ** 2
    flat = p.ravel()
    valid = labels >= 0
    sums = np.bincount(labels[valid], weights=flat[valid], minlength=cfg.n_features)
    return np.log(sums / counts + EPS).astype(np.float32)


def probe_vector(f_cur: np.ndarray, probes: list[np.ndarray]) -> np.ndarray:
    """Model input: the current spectrum's shape plus specimen-free log-ratios to each probe."""
    shape = f_cur - f_cur.mean()                    # drop overall brightness/contrast
    parts = [shape] + [fp - f_cur for fp in probes]
    return np.concatenate(parts).astype(np.float32)


def feature_names(n_probes: int, cfg: SpectrumConfig = DEFAULT) -> list[str]:
    base = [f"a{a}_b{b}" for a in range(cfg.n_angles) for b in range(cfg.n_bands)]
    names = [f"cur_{n}" for n in base]
    for i in range(n_probes):
        names += [f"ratio{i}_{n}" for n in base]
    return names
