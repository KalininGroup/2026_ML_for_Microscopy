"""Training-free Fourier Focus estimator for SEM autofocus / autostigmation.

Idea (extends kyle's spectral blur calibration, /dff/dff_lib.py):
  For two frames a, b of the same field, with Gaussian PSF covariances S_a, S_b,
      P_b(f) - N_b  =  g^2 * exp(-4 pi^2 f^T (S_b - S_a) f) * (P_a(f) - N_a)
  so ln of the noise-subtracted power-spectrum ratio is a quadratic form in f.
  A weighted least-squares fit over polar (radius x angle) bins gives
      dS = S_b - S_a = [[dxx, dxy], [dxy, dyy]]   (px^2)    and the gain g^2.
  * Power spectra ignore image shifts (no registration).
  * Brightness / contrast drift only changes g^2 (the fitted intercept),
    so it cannot leak into the blur estimate.

Beam model (focus z in DAC, astigmatism vector alpha in focus-DAC units):
      S(z) = [s0^2 + k^2((z-z0)^2 + |alpha|^2)] I  +  2 k^2 (z-z0) [[ac, as], [as, -ac]]
  iso part  (dxx+dyy)/2:  delta_iso(i->j) = k^2 (z_j^2 - z_i^2) - 2 k^2 z0 (z_j - z_i)
            -> linear in (A = k^2, B = k^2 z0): three frames at one stig setting give
               k and z0 with the SIGN resolved (no |dZ| ambiguity, no training).
  aniso part ((dxx-dyy)/2, dxy): delta_T(i->j) = 2 k^2 (z_j - z_i) (ac, as)
            -> astigmatism vector alpha = (ac, as) in focus-DAC units.
  Stigmator offset: alpha ~ M @ (Sx - Sx0, Sy - Sy0) (M: 2x2, instrument constant).

Dependencies: numpy only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FOUR_PI2 = 4 * np.pi**2


# ---------------------------------------------------------------- spectra
def _periodic(img):
    """Moisan periodic component: removes the edge 'cross' from the spectrum."""
    h, w = img.shape
    v = np.zeros_like(img)
    v[0, :] += img[-1, :] - img[0, :]
    v[-1, :] += img[0, :] - img[-1, :]
    v[:, 0] += img[:, -1] - img[:, 0]
    v[:, -1] += img[:, 0] - img[:, -1]
    fy = np.cos(2 * np.pi * np.fft.fftfreq(h))[:, None]
    fx = np.cos(2 * np.pi * np.fft.fftfreq(w))[None, :]
    den = 2 * fx + 2 * fy - 4
    den[0, 0] = 1
    s = np.fft.fft2(v) / den
    s[0, 0] = 0
    return img - np.real(np.fft.ifft2(s))


class PolarBins:
    """Fixed polar binning of the 2-D frequency plane (half plane, PSD is even)."""

    def __init__(self, shape, nr=40, na=12, fmin=0.008, fmax=0.42, fnoise=(0.42, 0.5)):
        h, w = shape
        fy = np.fft.fftfreq(h)[:, None] * np.ones((1, w))
        fx = np.fft.fftfreq(w)[None, :] * np.ones((h, 1))
        r = np.hypot(fx, fy)
        th = np.mod(np.arctan2(fy, fx), np.pi)
        ri = np.floor((r - fmin) / (fmax - fmin) * nr).astype(int)
        ai = np.minimum((th / np.pi * na).astype(int), na - 1)
        ok = (ri >= 0) & (ri < nr)
        self.idx = np.where(ok, ri * na + ai, -1).ravel()
        self.nb = nr * na
        sel = self.idx >= 0
        cnt = np.bincount(self.idx[sel], minlength=self.nb).astype(float)
        self.count = cnt
        m = lambda q: np.bincount(self.idx[sel], q.ravel()[sel], self.nb) / np.maximum(cnt, 1)
        self.fxx, self.fyy, self.fxy = m(fx * fx), m(fy * fy), m(fx * fy)
        self.fr = np.sqrt(self.fxx + self.fyy)
        # noise bins: per angular sector, annulus fnoise
        nz = (r >= fnoise[0]) & (r < fnoise[1])
        self.nidx = np.where(nz, ai, -1).ravel()
        self.na, self.nr = na, nr
        self.sector = np.tile(np.arange(na), nr)
        self.shape = shape

    def spectrum(self, img):
        """Return (Pbin[nb], noise[nb]) for one image (float array)."""
        x = np.asarray(img, float)
        x = _periodic(x - x.mean())
        P = (np.abs(np.fft.fft2(x)) ** 2 / x.size).ravel()
        sel = self.idx >= 0
        Pb = np.bincount(self.idx[sel], P[sel], self.nb) / np.maximum(self.count, 1)
        ns = self.nidx >= 0
        # per-sector median noise floor (robust to residual signal)
        Nsec = np.array([np.median(P[ns & (self.nidx == a)]) for a in range(self.na)])
        return Pb, Nsec[self.sector]


@dataclass
class DeltaCov:
    dxx: float
    dyy: float
    dxy: float
    gain2: float
    nbins: int
    resid: float

    @property
    def iso(self):  # change in mean sigma^2 (px^2)
        return 0.5 * (self.dxx + self.dyy)

    @property
    def aniso(self):  # (cos2t, sin2t) components of traceless change (px^2)
        return np.array([0.5 * (self.dxx - self.dyy), self.dxy])


def delta_cov(bins: PolarBins, spec_a, spec_b, snr_min=3.0, min_bins=12, isotropic=False):
    """Fit S_b - S_a from two binned spectra (see module docstring)."""
    Pa, Na = spec_a
    Pb, Nb = spec_b
    sa, sb = Pa - Na, Pb - Nb
    for thr in (snr_min, snr_min / 2, 1.0):
        use = (sa > thr * Na) & (sb > thr * Nb) & (bins.count > 0)
        if use.sum() >= min_bins:
            break
    if use.sum() < 4:
        return None
    y = np.log(sb[use] / sa[use])
    qa, qb = sa[use] / Na[use], sb[use] / Nb[use]
    # var of ln(periodogram avg) ~ 1/count; amplified by noise: (1+1/snr)^2
    w = bins.count[use] / ((1 + 1 / qa) ** 2 + (1 + 1 / qb) ** 2)
    if isotropic:
        X = np.column_stack([np.ones(use.sum()), -FOUR_PI2 * (bins.fxx + bins.fyy)[use]])
    else:
        X = np.column_stack([np.ones(use.sum()), -FOUR_PI2 * bins.fxx[use],
                             -FOUR_PI2 * bins.fyy[use], -2 * FOUR_PI2 * bins.fxy[use]])
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    res = float(np.sqrt(np.average((X @ c - y) ** 2, weights=w)))
    if isotropic:
        return DeltaCov(c[1], c[1], 0.0, float(np.exp(c[0])), int(use.sum()), res)
    return DeltaCov(c[1], c[2], c[3], float(np.exp(c[0])), int(use.sum()), res)


# ---------------------------------------------------------------- estimator
@dataclass
class FocusEstimate:
    z0: float  # best focus (same units as z input)
    k2: float  # k^2 (px^2 / unit^2); nan if k was fixed
    alpha: np.ndarray  # astigmatism vector (focus units), (cos2t, sin2t) components
    ok: bool
    n_pairs: int


def estimate_focus(zs, specs, bins: PolarBins, k2_prior=None, ref=None):
    """Best-focus z0 (sign resolved) and astigmatism from >=2 frames at one stig setting.

    zs     focus positions of the frames (any units, e.g. DAC or grid index)
    specs  bins.spectrum(img) for each frame
    k2_prior  known k^2 (px^2/unit^2). Required for 2 frames; with >=3 frames k2 is fitted
              and the prior is only used as a fallback when the fit is degenerate.
    """
    zs = np.asarray(zs, float)
    n = len(zs)
    if ref is None:  # sharpest-ish = most high-frequency signal relative to noise
        ref = int(np.argmax([np.sum(np.clip(P - N, 0, None) * bins.fr ** 2) / np.sum(np.clip(P - N, 0, None) + 1e-12)
                             for P, N in specs]))
    rows, d_iso, d_an, wts = [], [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            dc = delta_cov(bins, specs[i], specs[j])
            if dc is None:
                continue
            rows.append((zs[j] ** 2 - zs[i] ** 2, -2 * (zs[j] - zs[i]), zs[j] - zs[i]))
            d_iso.append(dc.iso)
            d_an.append(dc.aniso)
            wts.append(np.sqrt(dc.nbins) / (1 + abs(dc.iso)))  # large blur changes are noisier
    if not rows:
        return FocusEstimate(np.nan, np.nan, np.full(2, np.nan), False, 0)
    R, d_iso, d_an, w = np.array(rows), np.array(d_iso), np.array(d_an), np.array(wts)
    k2 = np.nan
    if n >= 3 and len(R) >= 2:
        X = R[:, :2] * w[:, None]
        (A, B), *_ = np.linalg.lstsq(X, d_iso * w, rcond=None)
        if A > 0 and (k2_prior is None or 0.2 * k2_prior < A < 5 * k2_prior):
            k2, z0 = A, B / A
        elif k2_prior is not None:
            A = k2_prior
            # d_iso = A*R0 + B*R1 -> B
            B = np.sum(w**2 * R[:, 1] * (d_iso - A * R[:, 0])) / np.sum(w**2 * R[:, 1] ** 2)
            z0 = B / A
        else:
            return FocusEstimate(np.nan, np.nan, np.full(2, np.nan), False, len(R))
    else:
        if k2_prior is None:
            raise ValueError("two frames need k2_prior")
        A = k2_prior
        B = np.sum(w**2 * R[:, 1] * (d_iso - A * R[:, 0])) / np.sum(w**2 * R[:, 1] ** 2)
        z0 = B / A
    Aeff = k2 if np.isfinite(k2) else A
    # astigmatism: d_an = 2 A dz * alpha
    dz = R[:, 2]
    alpha = np.array([np.sum(w**2 * dz * d_an[:, c]) / (2 * Aeff * np.sum(w**2 * dz**2)) for c in range(2)])
    return FocusEstimate(float(z0), float(k2), alpha, True, len(R))
