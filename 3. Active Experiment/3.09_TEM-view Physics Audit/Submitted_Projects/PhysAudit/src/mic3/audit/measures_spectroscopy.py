"""EELS / EDS spectroscopy measures (domain E, black-box only).

Pure extractors (numpy/scipy only) are defined here and validated on synthetic known-answer spectra in
``tests/test_spectroscopy.py``. Every measure's ``repro`` is self-contained (it calls the extractor by name; the
report embeds this module's extractor source).

Conventions
-----------
* EELS energy axis: channel i is at ``energy_start_eV + i * energy_eV_per_channel`` (harness convention). The
  HyperSpy metadata offset is half a channel higher; extractors that matter (log-ratio, FWHM, Fourier-log) are
  referenced to the measured ZLP centre, so they do not depend on this half-channel convention.
* Saturation: a measure built on a spectrum with ``saturated_channels > 0`` (or ``low_loss_saturated_channels``
  for the dual-EELS low-loss spectrum) raises, so the runner excludes that point with the reason instead of
  judging a clipped ZLP.
* Energy-domain sampling control: measures that resolve a spectral width report ``k_feature = 1/width`` (1/eV)
  and ``k_nyquist = 1/(2 x channel width)``, so the runner's generic Nyquist exclusion (``max_k_over_nyquist``)
  applies to channel sampling exactly as it does to pixels.
* EDS axis: bin i at ``1000 * energy_keV_per_bin * i`` eV (starts at 0) unless ``axis_offset_bins`` is given.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize

from mic3.audit.expr import FUNCTIONS
from mic3.audit.measures import MeasureResult, measure

FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


# ---------------------------------------------------------------------------------------------------------
# Theory (registered for prediction expressions)
# ---------------------------------------------------------------------------------------------------------
def malis_lambda_nm(kV: float, beta_mrad: float, Z: float) -> float:
    """Total inelastic mean free path, Malis, Cheng & Egerton (1988):
    lambda = 106 F (E0/Em) / ln(2 beta E0 / Em), F = (1 + E0/1022)/(1 + E0/511)^2, Em = 7.6 Z^0.36 [eV, keV, mrad, nm]."""
    F = (1 + kV / 1022.0) / (1 + kV / 511.0) ** 2
    Em = 7.6 * Z**0.36
    return 106.0 * F * kV / Em / math.log(2.0 * beta_mrad * kV / Em)


def malis_zeff(*pairs: float) -> float:
    """Z_eff = sum f_i Z_i^1.3 / sum f_i Z_i^0.3 for (Z1, f1, Z2, f2, ...) atom fractions (Egerton 2011, eq. 5.4)."""
    zs, fs = pairs[0::2], pairs[1::2]
    return sum(f * z**1.3 for z, f in zip(zs, fs)) / sum(f * z**0.3 for z, f in zip(zs, fs))


def iakoubovskii_lambda_nm(kV: float, alpha_mrad: float, beta_mrad: float, rho_gcc: float) -> float:
    """Iakoubovskii et al. (2008) mean free path including convergence alpha:
    1/lambda = 11 rho^0.3 / (200 F E0) * ln[(a^2+b^2+2tE^2+|a^2-b^2|)/(a^2+b^2+2tC^2+|a^2-b^2|) * tC^2/tE^2],
    tE = 5.5 rho^0.3/(F E0) mrad, tC = 20 mrad, F = (1 + E0/1022)/(1 + E0/511)^2."""
    F = (1 + kV / 1022.0) / (1 + kV / 511.0) ** 2
    tE = 5.5 * rho_gcc**0.3 / (F * kV)
    tC = 20.0
    a2, b2 = alpha_mrad**2, beta_mrad**2
    arg = (a2 + b2 + 2 * tE**2 + abs(a2 - b2)) / (a2 + b2 + 2 * tC**2 + abs(a2 - b2)) * tC**2 / tE**2
    return 1.0 / (11.0 * rho_gcc**0.3 / (200.0 * F * kV) * math.log(arg))


for _f in (malis_lambda_nm, malis_zeff, iakoubovskii_lambda_nm):
    FUNCTIONS[_f.__name__] = _f


# ---------------------------------------------------------------------------------------------------------
# Pure extractors
# ---------------------------------------------------------------------------------------------------------
def spectrum_axis(n: int, start: float, step: float) -> np.ndarray:
    return start + step * np.arange(n)


def zlp_center_eV(s: np.ndarray, E: np.ndarray, search_eV: float = 3.0) -> float:
    """Sub-channel ZLP centre: intensity centroid of the contiguous channels above half maximum around the peak
    (searched within |E| <= search_eV)."""
    s, E = np.asarray(s, float), np.asarray(E, float)
    m = np.abs(E) <= search_eV
    idx = np.flatnonzero(m)
    i0 = idx[np.argmax(s[m])]
    half = s[i0] / 2
    lo = i0
    while lo > 0 and s[lo - 1] >= half:
        lo -= 1
    hi = i0
    while hi < len(s) - 1 and s[hi + 1] >= half:
        hi += 1
    w = s[lo:hi + 1] - half
    return float(np.sum(w * E[lo:hi + 1]) / np.sum(w))


def half_max_fwhm(s: np.ndarray, E: np.ndarray, center_eV: float | None = None, baseline: float = 0.0) -> float:
    """FWHM by linear interpolation of the two half-maximum crossings around the peak nearest center_eV."""
    s, E = np.asarray(s, float) - baseline, np.asarray(E, float)
    if center_eV is None:
        i0 = int(np.argmax(s))
    else:
        win = np.abs(E - center_eV) <= max(3 * abs(E[1] - E[0]), 1.0)
        idx = np.flatnonzero(win)
        i0 = int(idx[np.argmax(s[win])])
    half = s[i0] / 2
    lo = i0
    while lo > 0 and s[lo - 1] > half:
        lo -= 1
    hi = i0
    while hi < len(s) - 1 and s[hi + 1] > half:
        hi += 1
    if lo == 0 or hi == len(s) - 1:
        return float("nan")
    xl = E[lo - 1] + (half - s[lo - 1]) * (E[lo] - E[lo - 1]) / (s[lo] - s[lo - 1])
    xr = E[hi] + (half - s[hi]) * (E[hi + 1] - E[hi]) / (s[hi + 1] - s[hi])
    return float(xr - xl)


def _cumulative_at(s: np.ndarray, E: np.ndarray, x: float) -> float:
    """Integral of the histogram spectrum (channel i covers [E_i - d/2, E_i + d/2]) from the first edge to x."""
    d = float(E[1] - E[0])
    edges = np.concatenate([[E[0] - d / 2], E + d / 2])
    cum = np.concatenate([[0.0], np.cumsum(s) * d])
    return float(np.interp(x, edges, cum))


def eels_logratio(s: np.ndarray, E: np.ndarray, firstmin_max_eV: float = 12.0) -> dict:
    """Log-ratio t/lambda = ln(I_t / I_0) (Malis et al. 1988).

    I_0 (primary) = mirror integral: twice the integral up to the measured ZLP centre (exact for a symmetric ZLP,
    insensitive to where the plasmon onset starts). Also returned: I_0 integrated to the first minimum after the
    ZLP (Egerton's convention) and the corresponding t/lambda.
    """
    s, E = np.asarray(s, float), np.asarray(E, float)
    d = float(E[1] - E[0])
    c = zlp_center_eV(s, E)
    fwhm = half_max_fwhm(s, E, c)
    It = float(s.sum() * d)
    I0m = 2 * _cumulative_at(s, E, c)
    # first minimum of a lightly smoothed spectrum beyond 1.5 FWHM
    k = max(1, int(round(0.3 / d)))
    sm = np.convolve(s, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    win = np.flatnonzero((E > c + 1.5 * (fwhm if fwhm == fwhm else 1.0)) & (E < c + firstmin_max_eV))
    if win.size:
        imin = int(win[np.argmin(sm[win])])
        I0f = _cumulative_at(s, E, E[imin] + d / 2)
        emin = float(E[imin])
    else:
        I0f, emin = float("nan"), float("nan")
    return {"t_over_lambda": math.log(It / I0m) if I0m > 0 and It > 0 else float("nan"),
            "t_over_lambda_firstmin": math.log(It / I0f) if I0f and I0f > 0 else float("nan"),
            "I0_mirror": I0m, "I0_firstmin": I0f, "I_total": It, "E_firstmin": emin, "zlp_center_eV": c,
            "zlp_fwhm_eV": fwhm, "E_min": float(E[0]), "E_max": float(E[-1])}


def mirrored_zlp(s: np.ndarray, E: np.ndarray, center_eV: float) -> np.ndarray:
    """ZLP model = the spectrum below the ZLP centre, mirrored about it (zero beyond the mirrored range)."""
    s, E = np.asarray(s, float), np.asarray(E, float)
    z = np.where(E <= center_eV, s, 0.0)
    right = E > center_eV
    xm = 2 * center_eV - E[right]
    z[right] = np.where(xm >= E[0], np.interp(xm, E, s), 0.0)
    return z


def fourier_log_ssd(s: np.ndarray, E: np.ndarray, reconv_fwhm_eV: float | None = None, taper_eV: float = 30.0) -> dict:
    """Fourier-log deconvolution (Egerton): SSD(nu) = I0 G(nu) ln[J(nu)/Z(nu)], with Z = mirrored ZLP and G a unit
    Gaussian reconvolution function (FWHM = measured ZLP FWHM by default). The spectrum tail is tapered to zero
    with a cosine bell over ``taper_eV`` beyond the last channel; the array is zero-padded to 4 x length.

    For a Poisson spectrum the SSD per unit I0 equals (t/lambda) x the (resolution-broadened) single-scattering
    shape, i.e. SSD/I0 scales linearly with thickness in every energy window.
    """
    s, E = np.asarray(s, float), np.asarray(E, float)
    d = float(E[1] - E[0])
    c = zlp_center_eV(s, E)
    fw = half_max_fwhm(s, E, c)
    if reconv_fwhm_eV is None:
        reconv_fwhm_eV = fw
    z = mirrored_zlp(s, E, c)
    nt = int(round(taper_eV / d))
    tail = s[-1] * 0.5 * (1 + np.cos(np.pi * np.arange(1, nt + 1) / nt))
    j = np.concatenate([s, tail])
    zz = np.concatenate([z, np.zeros(nt)])
    n = int(2 ** math.ceil(math.log2(4 * len(j))))
    J = np.fft.rfft(j, n)
    Z = np.fft.rfft(zz, n)
    I0 = float(z.sum())
    nu = np.fft.rfftfreq(n, d)
    sig = reconv_fwhm_eV / FWHM_PER_SIGMA
    G = np.exp(-2 * (np.pi * sig * nu) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(J / Z)
    L[~np.isfinite(L)] = 0
    ssd = np.fft.irfft(I0 * G * L, n)
    # shift so that energy origin is the ZLP centre: index 0 of the circular result <-> E[0]
    Ef = E[0] + d * np.arange(n)
    return {"E": Ef[:len(s)] - c, "ssd": ssd[:len(s)], "I0": I0, "zlp_center_eV": c, "zlp_fwhm_eV": fw,
            "reconv_fwhm_eV": reconv_fwhm_eV}


def window_sum(x: np.ndarray, y: np.ndarray, lo: float, hi: float) -> float:
    d = float(x[1] - x[0])
    m = (x >= lo) & (x < hi)
    return float(y[m].sum() * d)


def local_peak_eV(s: np.ndarray, E: np.ndarray, lo: float, hi: float, smooth_eV: float = 0.5) -> float:
    """Energy of the maximum of a boxcar-smoothed spectrum in [lo, hi], refined by a parabola through 3 points."""
    s, E = np.asarray(s, float), np.asarray(E, float)
    d = float(E[1] - E[0])
    k = max(1, int(round(smooth_eV / d / 2)))
    sm = np.convolve(s, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    idx = np.flatnonzero((E >= lo) & (E <= hi))
    i = int(idx[np.argmax(sm[idx])])
    if i in (idx[0], idx[-1]):
        return float(E[i])
    y0, y1, y2 = sm[i - 1], sm[i], sm[i + 1]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return float(E[i] + off * d)


def power_law_fit(s: np.ndarray, E: np.ndarray, lo: float, hi: float) -> dict:
    """Least-squares fit of ln I = ln A - r ln E in [lo, hi] (Egerton's two-area / log-log background model)."""
    s, E = np.asarray(s, float), np.asarray(E, float)
    m = (E >= lo) & (E <= hi) & (s > 0)
    x, y = np.log(E[m]), np.log(s[m])
    A = np.vstack([np.ones_like(x), -x]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    cov = np.linalg.inv(A.T @ A) * (resid @ resid) / max(len(x) - 2, 1)
    return {"lnA": float(coef[0]), "r": float(coef[1]), "r_err": float(math.sqrt(cov[1, 1])), "n": int(m.sum())}


def edge_onset_eV(s: np.ndarray, E: np.ndarray, pre_lo: float, pre_hi: float, search_hi: float,
                  smooth_eV: float = 1.0, frac: float = 0.5) -> dict:
    """Edge onset = first energy above pre_hi where the power-law-background-subtracted, smoothed signal reaches
    ``frac`` of its maximum in [pre_hi, search_hi] (half-rise convention). Also returns the jump ratio
    (max smoothed post-edge / extrapolated background at that energy) and the position of the maximum."""
    s, E = np.asarray(s, float), np.asarray(E, float)
    d = float(E[1] - E[0])
    bg = power_law_fit(s, E, pre_lo, pre_hi)
    b = np.exp(bg["lnA"]) * E ** (-bg["r"])
    k = max(1, int(round(smooth_eV / d / 2)))
    sm = np.convolve(s - b, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    idx = np.flatnonzero((E >= pre_hi) & (E <= search_hi))
    imax = int(idx[np.argmax(sm[idx])])
    target = frac * sm[imax]
    j = idx[0]
    while j < imax and sm[j] < target:
        j += 1
    if j == idx[0]:
        onset = float(E[j])
    else:
        onset = float(E[j - 1] + (target - sm[j - 1]) * d / (sm[j] - sm[j - 1]))
    smr = np.convolve(s, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    return {"onset_eV": onset, "max_eV": float(E[imax]), "jump_ratio": float(smr[imax] / b[imax]),
            "r": bg["r"], "r_err": bg["r_err"], "edge_height": float(sm[imax])}


def gaussian_fit(s: np.ndarray, E: np.ndarray, center: float, half_window: float) -> dict:
    """Gaussian + linear background in [center +- half_window]: centre, FWHM, area (Poisson-weighted)."""
    s, E = np.asarray(s, float), np.asarray(E, float)
    m = np.abs(E - center) <= half_window
    x, y = E[m], s[m]

    def model(x, A, mu, sig, b0, b1):
        return A * np.exp(-0.5 * ((x - mu) / sig) ** 2) + b0 + b1 * (x - center)

    p0 = [max(y.max() - np.median(y), 1e-9), x[np.argmax(y)], half_window / 4, max(np.min(y), 0.0), 0.0]
    sigma = np.sqrt(np.maximum(y, 1.0))
    p, cov = optimize.curve_fit(model, x, y, p0=p0, sigma=sigma, absolute_sigma=True, maxfev=20000)
    pe = np.sqrt(np.clip(np.diag(cov), 0, None))
    area = p[0] * abs(p[2]) * math.sqrt(2 * math.pi)
    area_err = area * math.sqrt((pe[0] / p[0]) ** 2 + (pe[2] / p[2]) ** 2) if p[0] else float("nan")
    return {"center": float(p[1]), "center_err": float(pe[1]), "fwhm": float(abs(p[2]) * FWHM_PER_SIGMA),
            "fwhm_err": float(pe[2] * FWHM_PER_SIGMA), "area": float(area), "area_err": float(area_err),
            "amplitude": float(p[0]), "bg0": float(p[3])}


# ---------------------------------------------------------------------------------------------------------
# Acquisition helpers
# ---------------------------------------------------------------------------------------------------------
def _eels(acq, which: str = "spectrum"):
    c = acq.calibration
    if which == "spectrum_low_loss":
        s = acq.arrays["spectrum_low_loss"]
        start = float(c["low_loss_start_eV"])
        sat = c.get("low_loss_saturated_channels", 0)
    else:
        s = acq.arrays["spectrum"]
        start = float(c["energy_start_eV"])
        sat = c.get("saturated_channels", 0)
    if sat:
        raise ValueError(f"saturation: {sat} saturated channels in {which} (control: saturated_channels == 0)")
    return np.asarray(s, float), spectrum_axis(len(s), start, float(c["energy_eV_per_channel"])), c


def _ctx(acq):
    c = acq.calibration
    return {"reported_t_over_lambda": c.get("t_over_lambda"), "thickness_t_over_lambda": c.get("thickness_t_over_lambda"),
            "saturated_channels": c.get("saturated_channels"), "eV_per_channel": c.get("energy_eV_per_channel"),
            "beta_mrad": c.get("collection_semi_angle_mrad"), "alpha_mrad": c.get("convergence_semi_angle_mrad"),
            "kV": c.get("beam_energy_keV"), "reported_zlp_fwhm_eV": c.get("zero_loss_fwhm_eV")}


_HDR = ("c = acq.meta['calibration']\nassert not c.get('saturated_channels'), 'saturated'\n"
        "s = np.asarray(acq.arrays['spectrum'], float)\n"
        "E = c['energy_start_eV'] + c['energy_eV_per_channel'] * np.arange(len(s))\n")

_LR_INL = ("zlp_center_eV", "half_max_fwhm", "_cumulative_at", "eels_logratio")
_FL_INL = _LR_INL + ("mirrored_zlp", "fourier_log_ssd", "window_sum")
_PK_INL = ("zlp_center_eV", "local_peak_eV")
_ED_INL = ("power_law_fit", "edge_onset_eV")
_G_INL = ("gaussian_fit",)


# ---------------------------------------------------------------------------------------------------------
# EELS low-loss
# ---------------------------------------------------------------------------------------------------------
@measure("eels_logratio_tl", "1", "log-ratio t/lambda = ln(I_t/I_0), I_0 = mirrored-ZLP integral (saturation-checked)",
         modes=("eels",), inline=_LR_INL, repro=_HDR + "value = eels_logratio(s, E)['t_over_lambda']")
def _m_logratio(acq, ref, a):
    s, E, c = _eels(acq, a.get("which", "spectrum"))
    r = eels_logratio(s, E)
    return MeasureResult(r["t_over_lambda"], "1", extras={**r, **_ctx(acq)})


@measure("eels_lambda_nm", "nm", "inelastic mean free path lambda = t / ln(I_t/I_0) with t = thickness_nm (set)",
         inline=_LR_INL, modes=("eels",), required_args=("thickness_nm",),
         repro=_HDR + "value = {thickness_nm} / eels_logratio(s, E)['t_over_lambda']")
def _m_lambda(acq, ref, a):
    s, E, c = _eels(acq, a.get("which", "spectrum"))
    r = eels_logratio(s, E)
    return MeasureResult(a["thickness_nm"] / r["t_over_lambda"], "nm", extras={**r, **_ctx(acq)})


@measure("eels_reported_vs_logratio", "1", "reported calibration t_over_lambda / log-ratio t/lambda from the spectrum",
         inline=_LR_INL, modes=("eels",), repro=_HDR + "value = c['t_over_lambda'] / eels_logratio(s, E)['t_over_lambda']")
def _m_rep_vs_lr(acq, ref, a):
    s, E, c = _eels(acq, a.get("which", "spectrum"))
    r = eels_logratio(s, E)
    return MeasureResult(float(c["t_over_lambda"]) / r["t_over_lambda"], "1", extras={**r, **_ctx(acq)})


@measure("eels_logratio_ratio", "1", "t/lambda(acq) / t/lambda(ref) from log-ratios (Poisson linearity in t)",
         inline=_LR_INL, modes=("eels",), needs_reference=True,
         repro=_HDR + "cr = ref.meta['calibration']\nsr = np.asarray(ref.arrays['spectrum'], float)\n"
                      "Er = cr['energy_start_eV'] + cr['energy_eV_per_channel'] * np.arange(len(sr))\n"
                      "value = eels_logratio(s, E)['t_over_lambda'] / eels_logratio(sr, Er)['t_over_lambda']")
def _m_lr_ratio(acq, ref, a):
    s, E, _ = _eels(acq)
    sr, Er, _ = _eels(ref)
    r1, r0 = eels_logratio(s, E), eels_logratio(sr, Er)
    return MeasureResult(r1["t_over_lambda"] / r0["t_over_lambda"], "1",
                         extras={"tl": r1["t_over_lambda"], "tl_ref": r0["t_over_lambda"], **_ctx(acq)})


@measure("eels_flog_window_ratio", "1",
         "[SSD/I0 in window](acq) / [SSD/I0 in window](ref), SSD by Fourier-log deconvolution (Poisson => t/t_ref)",
         inline=_FL_INL, modes=("eels",), needs_reference=True, required_args=("lo_eV", "hi_eV"),
         repro=_HDR + "cr = ref.meta['calibration']\nsr = np.asarray(ref.arrays['spectrum'], float)\n"
                      "Er = cr['energy_start_eV'] + cr['energy_eV_per_channel'] * np.arange(len(sr))\n"
                      "f1, f0 = fourier_log_ssd(s, E, 1.0), fourier_log_ssd(sr, Er, 1.0)\n"
                      "value = (window_sum(f1['E'], f1['ssd'], {lo_eV}, {hi_eV}) / f1['I0']) / "
                      "(window_sum(f0['E'], f0['ssd'], {lo_eV}, {hi_eV}) / f0['I0'])")
def _m_flog_ratio(acq, ref, a):
    s, E, _ = _eels(acq)
    sr, Er, _ = _eels(ref)
    rf = a.get("reconv_fwhm_eV", 1.0)
    f1, f0 = fourier_log_ssd(s, E, rf), fourier_log_ssd(sr, Er, rf)
    w1 = window_sum(f1["E"], f1["ssd"], a["lo_eV"], a["hi_eV"]) / f1["I0"]
    w0 = window_sum(f0["E"], f0["ssd"], a["lo_eV"], a["hi_eV"]) / f0["I0"]
    return MeasureResult(w1 / w0, "1", extras={"w": w1, "w_ref": w0, **_ctx(acq)})


@measure("eels_zlp_fwhm", "eV", "ZLP FWHM (half-maximum crossings, linear interpolation) of the EELS spectrum",
         inline=("zlp_center_eV", "half_max_fwhm"), modes=("eels",), repro=_HDR + "value = half_max_fwhm(s, E)")
def _m_zlp_fwhm(acq, ref, a):
    s, E, c = _eels(acq, a.get("which", "spectrum"))
    d = float(E[1] - E[0])
    ctr = zlp_center_eV(s, E)
    fw = half_max_fwhm(s, E, ctr)
    return MeasureResult(fw, "eV", uncertainty=d / math.sqrt(6), k_feature=1.0 / fw if fw > 0 else None,
                         extras={"k_nyquist": 1.0 / (2 * d), "zlp_center_eV": ctr, **_ctx(acq)})


@measure("eels_peak_energy", "eV", "energy of the spectral maximum in [lo_eV, hi_eV] (boxcar-smoothed, parabolic refine)",
         inline=_PK_INL, modes=("eels",), required_args=("lo_eV", "hi_eV"),
         repro=_HDR + "value = local_peak_eV(s, E - zlp_center_eV(s, E) if E[0] < 0 else E, {lo_eV}, {hi_eV})")
def _m_peak(acq, ref, a):
    s, E, c = _eels(acq, a.get("which", "spectrum"))
    E0 = zlp_center_eV(s, E) if E[0] < 0 else 0.0
    v = local_peak_eV(s, E - E0, a["lo_eV"], a["hi_eV"], a.get("smooth_eV", 0.5))
    return MeasureResult(v, "eV", uncertainty=float(E[1] - E[0]), extras={"zlp_shift_eV": E0, **_ctx(acq)})


# ---------------------------------------------------------------------------------------------------------
# EELS core loss
# ---------------------------------------------------------------------------------------------------------
@measure("eels_edge_onset", "eV", "half-rise onset of a power-law-background-subtracted ionization edge",
         inline=_ED_INL, modes=("eels",), required_args=("pre_lo", "pre_hi", "search_hi"),
         repro=_HDR + "value = edge_onset_eV(s, E, {pre_lo}, {pre_hi}, {search_hi})['onset_eV']")
def _m_onset(acq, ref, a):
    s, E, c = _eels(acq)
    r = edge_onset_eV(s, E, a["pre_lo"], a["pre_hi"], a["search_hi"], a.get("smooth_eV", 1.0), a.get("frac", 0.5))
    return MeasureResult(r["onset_eV"], "eV", uncertainty=max(float(E[1] - E[0]), a.get("smooth_eV", 1.0) / 2),
                         extras={**r, **_ctx(acq)})


@measure("eels_background_r", "1", "power-law background exponent r (I = A E^-r) fitted in [lo, hi]",
         inline=("power_law_fit",), modes=("eels",), required_args=("lo", "hi"),
         repro=_HDR + "value = power_law_fit(s, E, {lo}, {hi})['r']")
def _m_bg_r(acq, ref, a):
    s, E, c = _eels(acq)
    r = power_law_fit(s, E, a["lo"], a["hi"])
    return MeasureResult(r["r"], "1", uncertainty=r["r_err"], extras={**r, **_ctx(acq)})


@measure("eels_jump_ratio_ratio", "1", "edge jump ratio (acq) / jump ratio (ref)", inline=_ED_INL, modes=("eels",),
         needs_reference=True, required_args=("pre_lo", "pre_hi", "search_hi"),
         repro=_HDR + "cr = ref.meta['calibration']\nsr = np.asarray(ref.arrays['spectrum'], float)\n"
                      "Er = cr['energy_start_eV'] + cr['energy_eV_per_channel'] * np.arange(len(sr))\n"
                      "value = edge_onset_eV(s, E, {pre_lo}, {pre_hi}, {search_hi})['jump_ratio'] / "
                      "edge_onset_eV(sr, Er, {pre_lo}, {pre_hi}, {search_hi})['jump_ratio']")
def _m_jr(acq, ref, a):
    s, E, _ = _eels(acq)
    sr, Er, _ = _eels(ref)
    r1 = edge_onset_eV(s, E, a["pre_lo"], a["pre_hi"], a["search_hi"])
    r0 = edge_onset_eV(sr, Er, a["pre_lo"], a["pre_hi"], a["search_hi"])
    return MeasureResult(r1["jump_ratio"] / r0["jump_ratio"], "1",
                         extras={"jr": r1["jump_ratio"], "jr_ref": r0["jump_ratio"], **_ctx(acq)})


# ---------------------------------------------------------------------------------------------------------
# EDS
# ---------------------------------------------------------------------------------------------------------
def _eds(acq, a):
    s = np.asarray(acq.arrays["spectrum"], float)
    b = 1000 * float(acq.calibration["energy_keV_per_bin"])
    return s, b * (np.arange(len(s)) + float(a.get("axis_offset_bins", 0.0))), b


_EDS_HDR = ("s = np.asarray(acq.arrays['spectrum'], float)\n"
            "E = 1000 * acq.meta['calibration']['energy_keV_per_bin'] * np.arange(len(s))\n")


@measure("eds_line_center", "eV", "centre (eV) of a Gaussian fit to the EDS line near E_center_eV",
         inline=_G_INL, modes=("eds",), required_args=("E_center_eV", "half_window_eV"),
         repro=_EDS_HDR + "value = gaussian_fit(s, E, {E_center_eV}, {half_window_eV})['center']")
def _m_eds_center(acq, ref, a):
    s, E, b = _eds(acq, a)
    r = gaussian_fit(s, E, a["E_center_eV"], a["half_window_eV"])
    return MeasureResult(r["center"], "eV", uncertainty=math.hypot(r["center_err"], b / math.sqrt(12)),
                         extras={**r, "bin_eV": b, "total_counts": float(s.sum())})


@measure("eds_line_fwhm", "eV", "FWHM (eV) of a Poisson-weighted Gaussian fit to an EDS line",
         inline=_G_INL, modes=("eds",), required_args=("E_center_eV", "half_window_eV"),
         repro=_EDS_HDR + "value = gaussian_fit(s, E, {E_center_eV}, {half_window_eV})['fwhm']")
def _m_eds_fwhm(acq, ref, a):
    s, E, b = _eds(acq, a)
    r = gaussian_fit(s, E, a["E_center_eV"], a["half_window_eV"])
    return MeasureResult(r["fwhm"], "eV", uncertainty=max(r["fwhm_err"], b / math.sqrt(12)),
                         k_feature=1.0 / r["fwhm"], extras={**r, "bin_eV": b, "k_nyquist": 1.0 / (2 * b)})


@measure("eds_line_area_ratio", "1", "Gaussian area of line 2 / line 1 (e.g. K-beta/K-alpha) in one EDS spectrum",
         inline=_G_INL, modes=("eds",), required_args=("E1_eV", "E2_eV", "half_window_eV"),
         repro=_EDS_HDR + "value = gaussian_fit(s, E, {E2_eV}, {half_window_eV})['area'] / "
                          "gaussian_fit(s, E, {E1_eV}, {half_window_eV})['area']")
def _m_eds_ratio(acq, ref, a):
    s, E, b = _eds(acq, a)
    hw2 = a.get("half_window2_eV", a["half_window_eV"])
    r1 = gaussian_fit(s, E, a["E1_eV"], a["half_window_eV"])
    r2 = gaussian_fit(s, E, a["E2_eV"], hw2)
    v = r2["area"] / r1["area"]
    err = v * math.hypot(r1["area_err"] / r1["area"], r2["area_err"] / r2["area"])
    return MeasureResult(v, "1", uncertainty=err, extras={"line1": r1, "line2": r2})


@measure("eds_continuum_slope", "1", "log-log slope d ln I / d ln E of the EDS continuum, fitted over line-free bins",
         modes=("eds",), required_args=("lo_eV", "hi_eV"),
         repro=_EDS_HDR + "m = (E >= {lo_eV}) & (E <= {hi_eV}) & (s > 0)\n"
                          "value = np.polyfit(np.log(E[m]), np.log(s[m]), 1)[0]")
def _m_eds_slope(acq, ref, a):
    s, E, b = _eds(acq, a)
    m = (E >= a["lo_eV"]) & (E <= a["hi_eV"])
    for lo, hi in a.get("exclude", []):
        m &= ~((E >= lo) & (E <= hi))
    # rebin to ~200 eV to reduce Poisson log bias at low counts
    k = max(1, int(round(a.get("rebin_eV", 200.0) / b)))
    Es, ss = E[m], s[m]
    n = (len(Es) // k) * k
    Eb, sb = Es[:n].reshape(-1, k).mean(1), ss[:n].reshape(-1, k).sum(1)
    ok = sb > 0
    p, cov = np.polyfit(np.log(Eb[ok]), np.log(sb[ok]), 1, w=np.sqrt(sb[ok]), cov=True)
    return MeasureResult(float(p[0]), "1", uncertainty=float(math.sqrt(cov[0, 0])),
                         extras={"total_counts": float(sb.sum()), "n_bins": int(ok.sum())})


@measure("eds_total_counts", "counts", "total EDS counts in the spectrum (sum over bins)", modes=("eds",),
         repro=_EDS_HDR + "value = s.sum()")
def _m_eds_counts(acq, ref, a):
    s = np.asarray(acq.arrays["spectrum"], float)
    t = float(s.sum())
    return MeasureResult(t, "counts", uncertainty=math.sqrt(max(t, 1.0)))
