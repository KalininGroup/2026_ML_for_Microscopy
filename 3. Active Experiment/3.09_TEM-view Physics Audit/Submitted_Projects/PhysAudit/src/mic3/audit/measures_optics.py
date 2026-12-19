"""Optics & partial-coherence measures (domain ``optics`` / ``coherence``), black-box only.

Extractors here are pure NumPy/SciPy and self-contained so that finding repro scripts can copy them verbatim:

* :func:`nearest_thon_minimum` -- the radial-power-spectrum minimum closest to a pre-registered k (so the zero
  *order* never has to be guessed from where the search window starts);
* :func:`ring_defocus_vs_azimuth` -- local defocus Delta f(phi) in angular sectors of the 2-D power spectrum (by
  matching sin^2 chi(k; Delta f) to the detrended ring pattern), and :func:`fit_twofold` -- Delta f(phi) =
  df0 + A cos 2(phi - phi0) (Krivanek convention: the semi-amplitude of the defocus variation is |A1|);
* ``tv_fit_ctf_*`` -- TEM-view's own public CTF fitter (``fit_ctf_image``) applied to TEM-view images, to audit
  the fitter's accuracy against the known set defocus/astigmatism.

Angles: phi is measured counter-clockwise from +x (image columns) with +y pointing *up* the displayed image
(i.e. towards decreasing row index), in degrees, modulo 180 for two-fold quantities.
"""

from __future__ import annotations

import inspect
import math
import textwrap

import numpy as np
from scipy import ndimage, signal

from mic3 import physics
from mic3.physics import chi
from mic3.audit.expr import FUNCTIONS
from mic3.audit.measures import MeasureResult, _px, _sampling, measure
from mic3.instrument import observables as ob
from mic3.instrument.observables import _detrend_log, nyquist_k, radial_power_spectrum


# ---------------------------------------------------------------------------------------------------------
# Pure extractors
# ---------------------------------------------------------------------------------------------------------
def nearest_thon_minimum(image: np.ndarray, pixel_A: float, k_target: float, k_min: float, k_max: float,
                         min_prominence: float = 0.3) -> dict:
    """Radial-PS minimum (1/Å, parabola-refined) nearest to ``k_target`` among minima found in [k_min, k_max].

    Returns dict(k, all_minima, local_spacing) where local_spacing is the distance between the neighbouring
    minima around the selected one (a match is unambiguous if |k - k_target| << local_spacing / 2).
    """
    k, p = radial_power_spectrum(image, pixel_A)
    sel = (k >= k_min) & (k <= min(k_max, nyquist_k(pixel_A))) & np.isfinite(p) & (p > 0)
    kk, d = k[sel], _detrend_log(k[sel], p[sel])
    peaks, _ = signal.find_peaks(-d, prominence=min_prominence)
    mins = []
    for i in peaks:
        if 0 < i < len(kk) - 1:
            y0, y1, y2 = d[i - 1], d[i], d[i + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            mins.append(kk[i] + off * (kk[1] - kk[0]))
    mins = np.asarray(mins)
    if not len(mins):
        return {"k": float("nan"), "all_minima": [], "local_spacing": float("nan")}
    j = int(np.argmin(np.abs(mins - k_target)))
    nb = [abs(mins[j] - mins[i]) for i in (j - 1, j + 1) if 0 <= i < len(mins)]
    return {"k": float(mins[j]), "all_minima": mins.tolist(), "local_spacing": float(np.mean(nb)) if nb else float("nan")}


def _ps2d(image: np.ndarray) -> np.ndarray:
    a = np.asarray(image, dtype=float)
    a = a - a.mean()
    a = a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    return np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2


def ring_defocus_vs_azimuth(image: np.ndarray, pixel_A: float, lam_A: float, Cs_A: float, df_guess_A: float,
                            k_min: float, k_max: float, n_sectors: int = 18, search_A: float = 600.0,
                            amp_contrast: float = 0.0) -> dict:
    """Local defocus (Å) in ``n_sectors`` azimuthal sectors covering 0..180° (Friedel-symmetric PS).

    In each sector the log power spectrum is radially binned, detrended (broad running baseline removed) and
    correlated with -cos(2 (chi(k; df) + atan w)), i.e. with the oscillating part of sin^2(chi + atan w); the
    defocus maximising the correlation (grid search over df_guess +- search_A, then parabolic refinement) is
    the sector's local defocus. phi uses +y = up (decreasing row index).
    """
    ps = _ps2d(image)
    ny, nx = ps.shape
    n = min(ny, nx)
    dk = 1.0 / (n * pixel_A)
    yy, xx = np.indices(ps.shape)
    kx = (xx - nx // 2) * dk
    ky = -(yy - ny // 2) * dk  # +y up
    K = np.hypot(kx, ky)
    PHI = np.mod(np.arctan2(ky, kx), np.pi)
    lps = np.log(np.clip(ps, ps.max() * 1e-30, None))
    edges = np.arange(int(k_min / dk), int(min(k_max, nyquist_k(pixel_A)) / dk) + 1) * dk
    kc = 0.5 * (edges[1:] + edges[:-1])
    phase = math.atan(amp_contrast)
    dfs = df_guess_A + np.linspace(-search_A, search_A, 1201)
    out_phi, out_df, out_q = [], [], []
    width = np.pi / n_sectors
    for s in range(n_sectors):
        ph = (s + 0.5) * width
        dphi = np.abs(np.angle(np.exp(2j * (PHI - ph)))) / 2  # angular distance mod pi
        m = (dphi <= width / 2) & (K >= edges[0]) & (K < edges[-1])
        idx = np.digitize(K[m], edges) - 1
        cnt = np.bincount(idx, minlength=len(kc))
        prof = np.bincount(idx, weights=lps[m], minlength=len(kc)) / np.maximum(cnt, 1)
        ok = cnt > 0
        kk, pr = kc[ok], prof[ok]
        w = max(5, int(len(kk) * 0.15) | 1)
        base = ndimage.uniform_filter1d(pr, w)
        d = pr - base
        d = d - d.mean()
        C = chi(kk[None, :], dfs[:, None], Cs_A, lam_A) + phase
        score = -(np.cos(2 * C) * d[None, :]).sum(axis=1)
        i = int(np.argmax(score))
        off = 0.0
        if 0 < i < len(dfs) - 1:
            y0, y1, y2 = score[i - 1], score[i], score[i + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        out_phi.append(ph)
        out_df.append(dfs[i] + off * (dfs[1] - dfs[0]))
        out_q.append(float(score[i] / (np.sqrt((d**2).sum() * len(d) / 2) + 1e-30)))
    return {"phi_rad": np.array(out_phi), "df_A": np.array(out_df), "quality": np.array(out_q)}


def fit_twofold(phi_rad: np.ndarray, df_A: np.ndarray) -> dict:
    """Least-squares df(phi) = df0 + A cos 2(phi - phi0). Returns df0, A (>= 0), phi0_deg in [0, 180), rms."""
    phi_rad, df_A = np.asarray(phi_rad, float), np.asarray(df_A, float)
    M = np.vstack([np.ones_like(phi_rad), np.cos(2 * phi_rad), np.sin(2 * phi_rad)]).T
    c, *_ = np.linalg.lstsq(M, df_A, rcond=None)
    A = math.hypot(c[1], c[2])
    phi0 = math.degrees(0.5 * math.atan2(c[2], c[1])) % 180.0
    rms = float(np.sqrt(np.mean((df_A - M @ c) ** 2)))
    return {"df0_A": float(c[0]), "A_A": float(A), "phi0_deg": float(phi0), "rms_A": rms}


def angle_diff_mod180(a_deg: float, b_deg: float) -> float:
    """Signed smallest difference a - b modulo 180° (two-fold axes), in (-90, 90]."""
    d = (a_deg - b_deg + 90.0) % 180.0 - 90.0
    return d if d != -90.0 else 90.0


# ---------------------------------------------------------------------------------------------------------
# Theory helpers for prediction expressions
# ---------------------------------------------------------------------------------------------------------
def focal_spread_alt_A(Cc_mm, dE_eV, kV, dV_over_V=0.0, dI_over_I=0.0):
    """Alternative (suspected TEM-view) rms focal spread: f_rel applied to *all* terms incl. 2 dI/I (Å)."""
    f = physics.relativistic_chromatic_factor(kV)
    sE = dE_eV / physics.FWHM_PER_SIGMA / (kV * 1e3)
    return Cc_mm * 1e7 * f * math.sqrt(sE**2 + dV_over_V**2 + (2 * dI_over_I) ** 2)


def thon_zero_k(n, df_nm, Cs_mm, kV, amp_contrast=0.0):
    """n-th CTF zero (1/Å) for defocus in nm and Cs in mm (convenience wrapper of physics.ctf_zero_k)."""
    return physics.ctf_zero_k(int(n), df_nm * 10.0, Cs_mm * 1e7, kV, amp_contrast)


def scherzer_nm(Cs_mm, kV, extended=0):
    return physics.scherzer_defocus_A(Cs_mm * 1e7, physics.wavelength_A(kV), extended=bool(extended)) / 10.0


FUNCTIONS["focal_spread_alt_A"] = focal_spread_alt_A
FUNCTIONS["thon_zero_k"] = thon_zero_k
FUNCTIONS["scherzer_nm"] = scherzer_nm


# ---------------------------------------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------------------------------------
def _src(*fns) -> str:
    """Source of local extractors, brace-escaped for str.format, so repro scripts are self-contained."""
    return "\n\n".join(textwrap.dedent(inspect.getsource(f)) for f in fns).replace("{", "{{").replace("}", "}}") + "\n"


_PS_INLINE = ("power_spectrum", "radial_average", "radial_power_spectrum", "nyquist_k", "_detrend_log")
_NEAREST_REPRO = _src(nearest_thon_minimum) + (
    "r = nearest_thon_minimum(acq.arrays['image'], cal['pixel_A'], {k_target}, {k_min}, {k_max})\n"
    "value = r['k']")


@measure("thon_zero_k_matched", "1/Å",
         "k of the radial power-spectrum minimum nearest to a pre-registered k_target (Thon zero of known order)",
         modes=("tem",), required_args=("k_target", "k_min", "k_max"), repro=_NEAREST_REPRO, inline=_PS_INLINE)
def _thon_matched(acq, ref, a):
    r = nearest_thon_minimum(acq.arrays["image"], _px(acq), a["k_target"], a["k_min"], a["k_max"],
                             a.get("min_prominence", 0.3))
    s = _sampling(acq)
    return MeasureResult(r["k"], "1/Å", uncertainty=s["k_fov"] / 2, k_feature=r["k"],
                         extras={"all_minima": r["all_minima"], "local_spacing": r["local_spacing"],
                                 "k_target": a["k_target"], **s})


def _astig(acq, a):
    lam = physics.wavelength_A(a["kV"])
    r = ring_defocus_vs_azimuth(acq.arrays["image"], _px(acq), lam, a["Cs_A"], a["df_guess_A"], a["k_min"],
                                a["k_max"], int(a.get("n_sectors", 18)), a.get("search_A", 600.0),
                                a.get("amp_contrast", 0.0))
    f = fit_twofold(r["phi_rad"], r["df_A"])
    return r, f


@measure("ring_astig_A1_nm", "nm",
         "semi-amplitude |A| (nm) of the local defocus df(phi) = df0 + A cos 2(phi-phi0) from Thon-ring sectors",
         modes=("tem",), required_args=("kV", "Cs_A", "df_guess_A", "k_min", "k_max"),
         inline=("nyquist_k", "wavelength_A", "chi"),
         repro=_src(_ps2d, ring_defocus_vs_azimuth, fit_twofold) +
               "r = ring_defocus_vs_azimuth(acq.arrays['image'], cal['pixel_A'], wavelength_A({kV}), {Cs_A}, "
               "{df_guess_A}, {k_min}, {k_max})\nvalue = fit_twofold(r['phi_rad'], r['df_A'])['A_A'] / 10")
def _astig_amp(acq, ref, a):
    r, f = _astig(acq, a)
    s = _sampling(acq)
    return MeasureResult(f["A_A"] / 10, "nm", uncertainty=max(f["rms_A"] / 10 / math.sqrt(len(r["df_A"]) / 2), 0.05),
                         k_feature=a["k_max"] if a["k_max"] < s["k_nyquist"] else s["k_nyquist"] * 0.79,
                         extras={**f, "df_sectors_A": r["df_A"].tolist(), "phi_sectors_deg":
                                 np.degrees(r["phi_rad"]).tolist(), **s})


@measure("ring_astig_angle_err_deg", "deg",
         "phi0 (deg, +y up, CCW from +x) of the df(phi) fit minus a reference angle, wrapped to (-90, 90]",
         modes=("tem",), required_args=("kV", "Cs_A", "df_guess_A", "k_min", "k_max", "angle_ref_deg"),
         inline=("nyquist_k", "wavelength_A", "chi"),
         repro=_src(_ps2d, ring_defocus_vs_azimuth, fit_twofold, angle_diff_mod180) +
               "r = ring_defocus_vs_azimuth(acq.arrays['image'], cal['pixel_A'], wavelength_A({kV}), {Cs_A}, "
               "{df_guess_A}, {k_min}, {k_max})\n"
               "value = angle_diff_mod180(fit_twofold(r['phi_rad'], r['df_A'])['phi0_deg'], {angle_ref_deg})")
def _astig_ang(acq, ref, a):
    r, f = _astig(acq, a)
    s = _sampling(acq)
    v = angle_diff_mod180(f["phi0_deg"], a["angle_ref_deg"])
    unc = math.degrees(f["rms_A"] / max(f["A_A"], 1e-9) / math.sqrt(len(r["df_A"]) / 2)) / 2
    return MeasureResult(v, "deg", uncertainty=unc,
                         k_feature=a["k_max"] if a["k_max"] < s["k_nyquist"] else s["k_nyquist"] * 0.79,
                         extras={**f, "df_sectors_A": r["df_A"].tolist(), **s})


# -- TEM-view's own CTF fitter (public tool) -------------------------------------------------------------------
_FITTER = {"inst": None}


def _tv_fit(acq, a):
    if _FITTER["inst"] is None:
        from mic3.instrument.client import Instrument  # noqa: PLC0415

        _FITTER["inst"] = Instrument()
    return _FITTER["inst"].tem.fit_ctf_image(np.asarray(acq.arrays["image"]), float(_px(acq)),
                                             kV=float(a["kV"]), Cs_mm=float(a["Cs_mm"]))


_FIT_REPRO = "r = tem.fit_ctf_image(acq.arrays['image'], cal['pixel_A'], kV={kV}, Cs_mm={Cs_mm})\nvalue = r['{key}']"


@measure("tv_fit_ctf_defocus_nm", "nm", "defocus (nm) returned by TEM-view's public fit_ctf_image on the image",
         modes=("tem",), required_args=("kV", "Cs_mm"), repro=_FIT_REPRO.replace("{key}", "defocus_nm"))
def _tv_df(acq, ref, a):
    r = _tv_fit(acq, a)
    s = _sampling(acq)
    return MeasureResult(float(r["defocus_nm"]), "nm", extras={**{k: r[k] for k in r}, **s})


@measure("tv_fit_ctf_astig_nm", "nm", "astigmatism (nm) returned by TEM-view's public fit_ctf_image",
         modes=("tem",), required_args=("kV", "Cs_mm"), repro=_FIT_REPRO.replace("{key}", "astigmatism_nm"))
def _tv_ast(acq, ref, a):
    r = _tv_fit(acq, a)
    s = _sampling(acq)
    return MeasureResult(float(r["astigmatism_nm"]), "nm", extras={**{k: r[k] for k in r}, **s})
