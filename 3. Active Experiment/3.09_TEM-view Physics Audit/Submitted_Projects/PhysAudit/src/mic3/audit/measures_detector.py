"""Detector / dose / knob-state / hidden-value measures (domain D, black-box only).

Pure extractors (numpy/scipy) are defined here and validated on synthetic known-answer signals in
``tests/test_detector.py``. Each measure's ``repro`` is self-contained numpy code (names: ``acq``/``ref`` raw
temview_kit acquisitions, ``cal``, ``tem``, ``np``).

Conventions
-----------
* TEM/STEM images are "counts (a.u.)" normalised so that the incident beam (vacuum) is ~1; the number of incident
  electrons per pixel is ``N_e = dose [e/Å²] x pixel_A²``. For an ideal counting detector a pixel with normalised
  mean intensity I has variance I / N_e (Poisson). The *noise excess factor* ``F = sqrt(N_e <r²> / <I>)`` (r = noisy
  minus noise-free image) is 1 for Poisson statistics and 1/sqrt(DQE(0)) for a detector with only gain noise;
  F = 0 means the "realistic" image carries no noise at all.
* NPS ratios use the residual r = noisy - ideal so that object structure cancels exactly.
"""

from __future__ import annotations

import math

import numpy as np

from mic3.audit.expr import FUNCTIONS
from mic3.audit.measures import MeasureResult, measure


# ---------------------------------------------------------------------------------------------------------
# Pure extractors
# ---------------------------------------------------------------------------------------------------------
def noise_excess_factor(noisy: np.ndarray, ideal: np.ndarray, n_e: float) -> dict:
    """F = sqrt(N_e * mean(r^2) / mean(I_ideal)); r = noisy - ideal. F = 1 for Poisson counting of N_e e-/px."""
    a, b = np.asarray(noisy, float), np.asarray(ideal, float)
    r = a - b
    ms = float(np.mean(r**2))
    mean_i = float(np.mean(b))
    f = math.sqrt(n_e * ms / mean_i) if mean_i > 0 else float("nan")
    return {"F": f, "mean_sq_resid": ms, "mean_ideal": mean_i, "N_e": n_e, "mean_resid": float(np.mean(r)),
            "identical": bool(np.array_equal(a, b))}


def pair_excess_factor(a: np.ndarray, b: np.ndarray, n_e: float) -> dict:
    """Two exposures of the same area: F = sqrt(N_e * var(a-b)/2 / mean((a+b)/2)). 0 if noise is frozen/absent."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    var = float(np.var(a - b) / 2)
    mean = float(np.mean((a + b) / 2))
    f = math.sqrt(n_e * var / mean) if mean > 0 else float("nan")
    return {"F": f, "var_noise": var, "mean": mean, "N_e": n_e, "identical": bool(np.array_equal(a, b))}


def poisson_varmean_slope(noisy: np.ndarray, ideal: np.ndarray, nbins: int = 12, min_count: int = 50) -> dict:
    """Log-log slope of var(noisy - ideal) vs ideal intensity across intensity-quantile bins.

    Poisson (signal-dependent, var = g I) -> 1; additive signal-independent noise -> 0. If fewer than three bins
    have non-zero residual variance the noise is absent: returns slope 0.0 with ``no_noise=True``.
    """
    a, b = np.asarray(noisy, float).ravel(), np.asarray(ideal, float).ravel()
    r = a - b
    pos = b > 0
    a, b, r = a[pos], b[pos], r[pos]
    edges = np.unique(np.quantile(b, np.linspace(0, 1, nbins + 1)))
    idx = np.clip(np.searchsorted(edges, b, side="right") - 1, 0, len(edges) - 2)
    m, v = [], []
    for i in range(len(edges) - 1):
        s = idx == i
        if s.sum() >= min_count:
            m.append(b[s].mean())
            v.append(r[s].var())
    m, v = np.array(m), np.array(v)
    ok = v > 0
    if ok.sum() < 3 or np.ptp(np.log(m[ok])) < 0.05:
        return {"slope": 0.0, "gain": 0.0, "no_noise": bool(ok.sum() < 3), "means": m.tolist(), "vars": v.tolist()}
    p = np.polyfit(np.log(m[ok]), np.log(v[ok]), 1)
    gain = float(np.median(v[ok] / m[ok]))
    return {"slope": float(p[0]), "gain": gain, "no_noise": False, "means": m.tolist(), "vars": v.tolist()}


def nps_band_ratio(resid: np.ndarray, lo=(0.05, 0.25), hi=(0.75, 0.95)) -> dict:
    """Noise power spectrum of a residual image: mean NPS in the high band / low band (fractions of Nyquist).

    White (uncorrelated, ideal counting) noise -> 1; MTF/PSF-filtered (scintillator/CCD) noise -> < 1.
    """
    r = np.asarray(resid, float)
    r = r - r.mean()
    ny, nx = r.shape
    ps = np.abs(np.fft.fftshift(np.fft.fft2(r))) ** 2 / r.size
    fy = np.fft.fftshift(np.fft.fftfreq(ny))[:, None] / 0.5
    fx = np.fft.fftshift(np.fft.fftfreq(nx))[None, :] / 0.5
    f = np.hypot(fx, fy)  # fraction of Nyquist
    low = ps[(f >= lo[0]) & (f < lo[1])].mean()
    high = ps[(f >= hi[0]) & (f < hi[1])].mean()
    ratio = float(high / low) if low > 0 else float("nan")
    return {"ratio": ratio, "nps_low": float(low), "nps_high": float(high), "total_var": float(r.var())}


def zero_noise_safe(x: float) -> float:
    return 0.0 if x is None or not math.isfinite(x) else x


# ---------------------------------------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------------------------------------
def _px(acq) -> float:
    p = acq.calibration.get("pixel_A")
    if p is None:
        raise ValueError(f"acquisition ({acq.mode}) has no pixel_A calibration")
    return float(p)


_F_REPRO = ("r = acq.arrays['{key}'].astype(float) - ref.arrays['{key}'].astype(float)\n"
            "N_e = {dose} * cal['pixel_A'] ** 2\n"
            "value = np.sqrt(N_e * np.mean(r ** 2) / np.mean(ref.arrays['{key}']))")


@measure("noise_excess_factor", "1",
         "F = sqrt(N_e <(I_noisy - I_ideal)^2> / <I_ideal>), N_e = dose * pixel_A^2: 1 for Poisson, "
         "1/sqrt(DQE) with gain noise, 0 if realistic=True adds no noise (reference = same config, realistic=False)",
         modes=("tem", "stem"), needs_reference=True, required_args=("dose",),
         repro="key = 'image'\n" + _F_REPRO.replace("'{key}'", "key"))
def _noise_excess(acq, ref, a):
    pa = _px(acq)
    r = noise_excess_factor(acq.image, ref.image, a["dose"] * pa**2)
    n = min(acq.image.shape)
    return MeasureResult(r["F"], "1", uncertainty=r["F"] / math.sqrt(acq.image.size / 2) if r["F"] else None,
                         extras={**r, "pixel_A": pa, "k_nyquist": 0.5 / pa, "k_fov": 1 / (n * pa)})


@measure("noise_pair_excess_factor", "1",
         "F = sqrt(N_e var(a - b)/2 / <(a+b)/2>) from two consecutive realistic exposures (tem.step(1) between): "
         "1 for independent Poisson noise, 0 for frozen (repeated) or absent noise",
         modes=("tem", "stem"), needs_second_exposure=True, required_args=("dose",),
         repro="tem.step(1)\nacq2 = tem.acquire()\na, b = acq.arrays['image'].astype(float), acq2.arrays['image'].astype(float)\n"
               "N_e = {dose} * cal['pixel_A'] ** 2\n"
               "value = np.sqrt(N_e * np.var(a - b) / 2 / np.mean((a + b) / 2))")
def _noise_pair(acq, ref, a):
    pa = _px(acq)
    r = pair_excess_factor(acq.image, ref.image, a["dose"] * pa**2)
    return MeasureResult(r["F"], "1", uncertainty=r["F"] / math.sqrt(acq.image.size / 2) if r["F"] else None,
                         extras={**r, "pixel_A": pa})


@measure("poisson_varmean_slope", "1",
         "log-log slope of residual variance (noisy - noise-free) vs noise-free intensity over intensity bins: 1 for "
         "Poisson shot noise, 0 for signal-independent or absent noise (reference = same config, realistic=False)",
         needs_reference=True,
         repro="a = np.asarray(acq.image, float).ravel(); b = np.asarray(ref.image, float).ravel(); r = a - b\n"
               "q = np.quantile(b[b > 0], np.linspace(0, 1, 13)); m, v = [], []\n"
               "for lo, hi in zip(q[:-1], q[1:]):\n    s = (b >= lo) & (b < hi)\n"
               "    if s.sum() >= 50: m.append(b[s].mean()); v.append(r[s].var())\n"
               "m, v = np.array(m), np.array(v); ok = v > 0\n"
               "value = np.polyfit(np.log(m[ok]), np.log(v[ok]), 1)[0] if ok.sum() >= 3 else 0.0")
def _varmean(acq, ref, a):
    r = poisson_varmean_slope(acq.image, ref.image, int(a.get("nbins", 12)))
    return MeasureResult(r["slope"], "1", uncertainty=0.05, extras=r)


@measure("nps_high_low_ratio", "1",
         "noise power spectrum of (noisy - noise-free): mean NPS in 0.75-0.95 Nyquist / mean NPS in 0.05-0.25 "
         "Nyquist; 1 for white noise (ideal counting), < 1 for MTF-filtered noise (scintillator/CCD)",
         modes=("tem", "stem"), needs_reference=True,
         repro="r = acq.arrays['image'].astype(float) - ref.arrays['image'].astype(float); r -= r.mean()\n"
               "ps = np.abs(np.fft.fftshift(np.fft.fft2(r))) ** 2\n"
               "fy = np.fft.fftshift(np.fft.fftfreq(r.shape[0]))[:, None] / 0.5\n"
               "fx = np.fft.fftshift(np.fft.fftfreq(r.shape[1]))[None, :] / 0.5\n"
               "f = np.hypot(fx, fy)\n"
               "value = ps[(f >= 0.75) & (f < 0.95)].mean() / ps[(f >= 0.05) & (f < 0.25)].mean()")
def _nps(acq, ref, a):
    r = nps_band_ratio(acq.image - ref.image)
    pa = acq.calibration.get("pixel_A")
    v = r["ratio"]
    return MeasureResult(v, "1", uncertainty=0.1, extras={**r, "pixel_A": pa})  # NaN (no noise) -> excluded


FUNCTIONS["noise_excess_factor_poisson"] = lambda dqe=1.0: 1.0 / math.sqrt(dqe)


@measure("paired_frame_changed", "1",
         "Indicator that independent realistic frames differ at native precision. Includes the raw 4D cube.",
         needs_second_exposure=True, required_args=("array",),
         repro="tem.step(1)\nsecond = tem.acquire()\n"
               "value = float(not np.array_equal(acq.arrays[{array}], second.arrays[{array}]))")
def _frame_changed(acq, ref, a):
    key = a["array"]
    first, second = acq.arrays[key], ref.arrays[key]
    if first.shape != second.shape or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Invalid pair geometry or non-finite signal")
    if np.ptp(first) == 0:
        raise ValueError("No intensity range for the exposure check")
    return MeasureResult(float(not np.array_equal(first, second)), "1",
                         extras={"array": key, "samples": first.size,
                                 "changed": int(np.count_nonzero(first != second)),
                                 "pair_rms": float(np.std(first.astype(float) - second) / np.sqrt(2))})
