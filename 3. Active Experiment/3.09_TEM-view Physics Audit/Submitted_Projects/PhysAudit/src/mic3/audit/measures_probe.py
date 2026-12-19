"""Probe formation, STEM Z-contrast and Ronchigram measures + independent theory (domain: probe/contrast/ronchigram).

Black-box only: every measure reads public ``acquire()`` arrays/calibration. Theory functions are written from
textbook/literature equations (Kirkland 2010 ch. 3 & 5; Treacy 2011 Microsc. Microanal. 17:847; Lupini 2010
Ultramicroscopy 110:891; Cowley 1979) and registered in :data:`mic3.audit.expr.FUNCTIONS` for pre-registration.

Conventions (as in :mod:`mic3.physics`): defocus < 0 is underfocus, chi(k) = pi lam df k^2 + pi/2 Cs lam^3 k^4;
angles are semi-angles; probe sizes are FWHM of the intensity; the effective source is a Gaussian whose FWHM is
``profile.sourceSize`` (Å), convolved with the coherent probe intensity.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import ndimage

from mic3 import physics
from mic3.audit.expr import FUNCTIONS
from mic3.audit.measures import MeasureResult, measure

FWHM_PER_SIGMA = physics.FWHM_PER_SIGMA


# =========================================================================================================
# Pure extractors (numpy/scipy only; validated in tests/test_probe.py on known-answer signals)
# =========================================================================================================
def fourier_upsample(a: np.ndarray, factor: int) -> np.ndarray:
    """Band-limited (zero-padded FFT) upsampling of a real 2-D array by an integer factor."""
    a = np.asarray(a, float)
    ny, nx = a.shape
    F = np.fft.fftshift(np.fft.fft2(a))
    py, px = (factor - 1) * ny // 2, (factor - 1) * nx // 2
    Fp = np.pad(F, ((py, (factor - 1) * ny - py), (px, (factor - 1) * nx - px)))
    return np.real(np.fft.ifft2(np.fft.ifftshift(Fp))) * factor**2


def fwhm_halfmax_area(intensity: np.ndarray, pixel_A: float, upsample: int = 8) -> float:
    """Equivalent-circle FWHM (Å) = 2 sqrt(A_half/pi) of the connected half-maximum region around the peak,
    measured on a band-limited ``upsample``-x interpolated copy (removes the pixel quantisation of fwhm_2d)."""
    a = np.asarray(intensity, float)
    cy, cx = np.unravel_index(np.argmax(a), a.shape)
    h = 24  # crop around the peak (probe FWHM << 24 px for any sensible setting)
    y0, x0 = max(cy - h, 0), max(cx - h, 0)
    crop = a[y0:cy + h, x0:cx + h]
    up = fourier_upsample(crop, upsample) if upsample > 1 else crop
    lab, _ = ndimage.label(up >= up.max() / 2)
    peak = lab[np.unravel_index(np.argmax(up), up.shape)]
    area = float((lab == peak).sum()) * (pixel_A / upsample) ** 2
    return 2.0 * math.sqrt(area / math.pi)


def fwhm_halfmax_area_fine(intensity: np.ndarray, pixel_A: float) -> float:
    """Same definition as :func:`fwhm_halfmax_area` for an already finely sampled array (no interpolation)."""
    a = np.asarray(intensity, float)
    lab, _ = ndimage.label(a >= a.max() / 2)
    peak = lab[np.unravel_index(np.argmax(a), a.shape)]
    return 2.0 * math.sqrt(float((lab == peak).sum()) * pixel_A**2 / math.pi)


def disc_radius_px(pattern: np.ndarray, frac: float = 0.5) -> tuple[float, tuple[float, float]]:
    """Radius (px, equivalent circle) and centroid of the largest connected region above ``frac`` x
    (median of the disc interior). Two-pass: first threshold at frac x 99th percentile to find the disc."""
    a = np.asarray(pattern, float)
    m = a > frac * np.percentile(a, 99)
    lab, n = ndimage.label(m)
    if n == 0:
        return float("nan"), (float("nan"), float("nan"))
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    disc = lab == (1 + int(np.argmax(sizes)))
    level = np.median(a[disc])
    m2 = a > frac * level
    lab2, _ = ndimage.label(m2)
    cy, cx = ndimage.center_of_mass(disc)
    k = lab2[int(round(cy)), int(round(cx))]
    disc2 = lab2 == k if k > 0 else disc
    disc2 = ndimage.binary_fill_holes(disc2)
    cy, cx = ndimage.center_of_mass(disc2)
    return float(math.sqrt(disc2.sum() / math.pi)), (float(cy), float(cx))


def ronchigram_anisotropy_profile(pattern: np.ndarray, center, r_max_px: float, smooth_px: float = 1.0,
                                  tensor_px: float = 3.0):
    """Azimuthally averaged texture anisotropy A(r) = (<g_t^2> - <g_r^2>) / (<g_t^2> + <g_r^2>).

    g_r, g_t are the radial and tangential intensity-gradient components (about ``center``). At the azimuthal
    infinite-magnification ring the speckle is stretched along the azimuth -> gradients radial -> A -> -1; at the
    radial ring it is stretched radially -> A -> +1 (Cowley 1979; Lupini 2010).
    """
    a = ndimage.gaussian_filter(np.asarray(pattern, float), smooth_px)
    gy, gx = np.gradient(a)
    ny, nx = a.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    dy, dx = yy - center[0], xx - center[1]
    r = np.hypot(dy, dx) + 1e-9
    gr = (gx * dx + gy * dy) / r
    gt = (-gx * dy + gy * dx) / r
    gr2 = ndimage.gaussian_filter(gr**2, tensor_px)
    gt2 = ndimage.gaussian_filter(gt**2, tensor_px)
    nb = int(r_max_px)
    idx = np.clip(r.astype(int), 0, nb)
    s_r = np.bincount(idx.ravel(), gr2.ravel(), minlength=nb + 1)[:nb]
    s_t = np.bincount(idx.ravel(), gt2.ravel(), minlength=nb + 1)[:nb]
    A = (s_t - s_r) / np.maximum(s_t + s_r, 1e-30)
    return np.arange(nb) + 0.5, A


def ronchigram_rings_px(pattern: np.ndarray, r_min_px: float = 4.0, r_max_frac: float = 0.85,
                        aperture_frac: float = 0.5, smooth_px: float = 1.0, tensor_px: float = 3.0) -> dict:
    """Radii (px) of the azimuthal (A minimum) and radial (A maximum inside the azimuthal ring) infinite-
    magnification rings, and the aperture-disc radius (px) for angular calibration."""
    R, c = disc_radius_px(pattern, aperture_frac)
    r, A = ronchigram_anisotropy_profile(pattern, c, r_max_frac * R, smooth_px, tensor_px)
    As = ndimage.uniform_filter1d(A, 3)
    ok = r >= r_min_px
    ia = int(np.argmin(np.where(ok, As, np.inf)))
    inner = ok & (r < r[ia])
    ir = int(np.argmax(np.where(inner, As, -np.inf))) if inner.any() else -1
    return {"azimuthal_px": float(r[ia]), "radial_px": float(r[ir]) if ir >= 0 else float("nan"),
            "A_min": float(As[ia]), "A_max": float(As[ir]) if ir >= 0 else float("nan"),
            "aperture_radius_px": R, "center": c, "profile_r": r.tolist(), "profile_A": As.tolist()}


def atom_integrated_intensities(image: np.ndarray, pixel_A: float, positions_px, r_int_A: float,
                                r_bg_in_A: float, r_bg_out_A: float, refine_px: float = 3.0) -> list[dict]:
    """Background-subtracted integrated intensity of isolated atoms (probe-integrated cross-section, PICS).

    Each nominal position (row, col in px) is refined to the local intensity maximum within ``refine_px``; the
    background is the median of an annulus [r_bg_in, r_bg_out] (Å) around it.
    """
    a = np.asarray(image, float)
    ny, nx = a.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    out = []
    for (py, px) in positions_px:
        w = (np.hypot(yy - py, xx - px) <= refine_px)
        iy, ix = np.unravel_index(np.argmax(np.where(w, a, -np.inf)), a.shape)
        rr = np.hypot(yy - iy, xx - ix) * pixel_A
        disc = rr <= r_int_A
        ann = (rr >= r_bg_in_A) & (rr <= r_bg_out_A)
        bg = float(np.median(a[ann]))
        bg_sd = float(np.std(a[ann]))
        out.append({"row": int(iy), "col": int(ix), "integrated": float((a[disc] - bg).sum() * pixel_A**2),
                    "peak": float(a[iy, ix] - bg), "bg": bg,
                    "integrated_err": float(bg_sd * disc.sum() * pixel_A**2 / math.sqrt(max(ann.sum() / 20, 1)))})
    return out


def fit_power_law(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) <= 3:
        p = np.polyfit(np.log(x), np.log(y), 1)
    else:
        p, cov = np.polyfit(np.log(x), np.log(y), 1, cov=True)
    return {"n": float(p[0]), "n_err": float(math.sqrt(cov[0, 0])) if len(x) > 3 else float("nan"),
            "A": float(math.exp(p[1]))}


# =========================================================================================================
# Independent theory
# =========================================================================================================
@lru_cache(maxsize=1)
def probe_intensity_theory(alpha_mrad: float, kV: float, Cs_um: float, df_nm: float, source_fwhm_A: float,
                           pixel_A: float = 0.02, n: int = 2048) -> np.ndarray:
    """Coherent aberrated probe |IFFT[A(k) exp(-i chi)]|^2 convolved with a Gaussian source of FWHM
    ``source_fwhm_A`` (Kirkland 2010 eq. 5.47; Nguyen, Findlay & Etheridge 2014)."""
    lam = physics.wavelength_A(kV)
    kx = np.fft.fftfreq(n, d=pixel_A)
    K2 = kx[:, None] ** 2 + kx[None, :] ** 2
    K = np.sqrt(K2)
    A = (K * lam <= alpha_mrad * 1e-3).astype(float)
    chi = physics.chi(K, df_nm * 10.0, Cs_um * 1e4, lam)
    psi = np.fft.ifft2(A * np.exp(-1j * chi))
    inten = np.abs(psi) ** 2
    if source_fwhm_A > 0:
        s = source_fwhm_A / FWHM_PER_SIGMA
        inten = np.real(np.fft.ifft2(np.fft.fft2(inten) * np.exp(-2 * np.pi**2 * s**2 * K2)))
    inten = np.fft.fftshift(inten)
    return inten / inten.sum()


def probe_fwhm_theory_A(alpha_mrad: float, kV: float, Cs_um: float, df_nm: float = 0.0,
                        source_fwhm_A: float = 0.0) -> float:
    """FWHM (Å, half-max-area equivalent circle) of the theory probe intensity (coherent ⊗ source)."""
    lam = physics.wavelength_A(kV)
    # sampling: >= 10 px across the Airy FWHM, field >= 40 x Airy FWHM and >= geometric shadow of the aberrations
    px = min(0.02, 0.05 * 0.5145 * lam / (alpha_mrad * 1e-3))
    th = alpha_mrad * 1e-3
    shadow = abs(df_nm * 10 * th) + abs(Cs_um * 1e4 * th**3)
    n = int(2 ** math.ceil(math.log2(max(1024, 4 * shadow / px, 60 * 0.5145 * lam / th / px))))
    n = min(n, 4096)
    return fwhm_halfmax_area_fine(probe_intensity_theory(alpha_mrad, kV, Cs_um, df_nm, source_fwhm_A, px, n), px)


def airy_source_quadrature_fwhm_A(alpha_mrad: float, kV: float, source_fwhm_A: float) -> float:
    """Approximation: sqrt((0.5145 lam/alpha)^2 + s^2)."""
    return math.hypot(physics.airy_fwhm_A(alpha_mrad, physics.wavelength_A(kV)), source_fwhm_A)


# ---- elastic single-atom cross-sections (Treacy 2011 approach) -------------------------------------------
_SYMBOLS = {6: "C", 14: "Si", 22: "Ti", 26: "Fe", 29: "Cu", 32: "Ge", 42: "Mo", 47: "Ag", 50: "Sn", 57: "La",
            64: "Gd", 74: "W", 78: "Pt", 79: "Au", 82: "Pb", 83: "Bi", 92: "U"}


@lru_cache(maxsize=256)
def adf_cross_section_A2(Z: int, inner_mrad: float, outer_mrad: float, kV: float, alpha_mrad: float = 0.0) -> float:
    """Elastic cross-section (Å^2) of one isolated atom into the annulus [inner, outer] for a probe of semi-angle
    alpha: sigma = gamma^2 lam^2 <int_det |f(|q - k_in|)|^2 d^2q>_{k_in in aperture} (first Born, Lobato 2014
    scattering factors via abTEM's parametrisation; incident-direction average over the illumination disc)."""
    from abtem.parametrizations import LobatoParametrization  # noqa: PLC0415

    f = LobatoParametrization().scattering_factor(_SYMBOLS[int(Z)])
    lam = physics.wavelength_A(kV)
    gamma = 1 + kV * 1e3 / physics.M0C2_EV
    q2 = (outer_mrad + alpha_mrad) * 1e-3 / lam * 1.02
    dq = min(0.01, 0.1 * max(alpha_mrad, 2) * 1e-3 / lam / 10)
    n = int(2 * math.ceil(q2 / dq)) + 1
    q = (np.arange(n) - n // 2) * dq
    QX, QY = np.meshgrid(q, q, indexing="ij")
    Q = np.hypot(QX, QY)
    th = Q * lam * 1e3
    det = ((th >= inner_mrad) & (th <= outer_mrad)).astype(float)
    if alpha_mrad > 0:
        ap = (th <= alpha_mrad).astype(float)
        ap /= ap.sum()
        F2 = np.abs(f(Q**2)) ** 2
        # <int_det |f(q-k)|^2>_k = int |f(p)|^2 (det * ap_reflected)(p) d^2p  (ap symmetric)
        w = np.real(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(det)) * np.fft.fft2(np.fft.ifftshift(ap))))
        w = np.fft.fftshift(w)
        s = float((F2 * w).sum() * dq * dq)
    else:
        s = float((np.abs(f(Q**2)) ** 2 * det).sum() * dq * dq)
    return gamma**2 * s


def adf_z_exponent_theory(inner_mrad: float, outer_mrad: float, kV: float, alpha_mrad: float, Zs) -> float:
    """Power-law exponent n of sigma(Z) ~ Z^n fitted (log-log) over the element set ``Zs``."""
    Zs = [int(z) for z in Zs]
    s = [adf_cross_section_A2(z, float(inner_mrad), float(outer_mrad), float(kV), float(alpha_mrad)) for z in Zs]
    return fit_power_law(Zs, s)["n"]


def adf_xsec_ratio_theory(Z: int, Zref: int, inner_mrad: float, outer_mrad: float, kV: float,
                          alpha_mrad: float = 0.0) -> float:
    return adf_cross_section_A2(int(Z), inner_mrad, outer_mrad, kV, alpha_mrad) / adf_cross_section_A2(
        int(Zref), inner_mrad, outer_mrad, kV, alpha_mrad)


# ---- Ronchigram -----------------------------------------------------------------------------------------
def synthetic_ronchigram(df_A: float, Cs_A: float, kV: float, aperture_mrad: float, n: int = 1024,
                         pixel_A: float = 0.25, phase_rms: float = 0.6, corr_A: float = 1.0, seed: int = 0,
                         A1_A: float = 0.0, A1_deg: float = 0.0) -> tuple[np.ndarray, float]:
    """|FFT[psi_probe(r) exp(i phi(r))]|^2 for an amorphous phase object phi (Gaussian-correlated noise with
    correlation length ``corr_A`` and rms ``phase_rms``). Returns (pattern cropped to the aperture, mrad/px)."""
    lam = physics.wavelength_A(kV)
    kx = np.fft.fftfreq(n, d=pixel_A)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    K = np.hypot(KX, KY)
    phi_k = np.arctan2(KY, KX)
    chi = physics.chi(K, df_A, Cs_A, lam) + np.pi * lam * A1_A * K**2 * np.cos(2 * (phi_k - math.radians(A1_deg)))
    A = (K * lam <= aperture_mrad * 1e-3).astype(float)
    probe = np.fft.ifft2(A * np.exp(-1j * chi))
    rng = np.random.default_rng(seed)
    noise = ndimage.gaussian_filter(rng.standard_normal((n, n)), corr_A / pixel_A, mode="wrap")
    noise *= phase_rms / noise.std()
    ronch = np.abs(np.fft.fftshift(np.fft.fft2(probe * np.exp(1j * noise)))) ** 2
    mrad_per_px = lam / (n * pixel_A) * 1e3
    rpx = int(aperture_mrad / mrad_per_px * 1.15)
    c = n // 2
    return ronch[c - rpx:c + rpx, c - rpx:c + rpx], mrad_per_px


def ronch_flat_radius_theory_mrad(Cs_um: float, kV: float, df_nm: float = 0.0, tol_rad: float = math.pi / 4) -> float:
    return physics.ronchigram_flat_radius_mrad(Cs_um * 1e4, physics.wavelength_A(kV), df_nm * 10.0, tol_rad)


for _fn in (probe_fwhm_theory_A, airy_source_quadrature_fwhm_A, adf_z_exponent_theory, adf_xsec_ratio_theory,
            ronch_flat_radius_theory_mrad):
    FUNCTIONS[_fn.__name__] = _fn


# =========================================================================================================
# Measures
# =========================================================================================================
@measure("probe_fwhm_up", "Å",
         "FWHM (Å) of the acquire() 'probe' intensity: half-max-area equivalent circle on an 8x band-limited "
         "interpolation (calibration probe_pixel_A)", modes=("stem",),
         repro="from scipy import ndimage\nimport math\n"
               "def _up(a, f):\n    ny, nx = a.shape; F = np.fft.fftshift(np.fft.fft2(a)); py, px = (f-1)*ny//2, (f-1)*nx//2\n"
               "    return np.real(np.fft.ifft2(np.fft.ifftshift(np.pad(F, ((py, (f-1)*ny-py), (px, (f-1)*nx-px)))))) * f*f\n"
               "a = np.asarray(acq.arrays['probe'], float); p = cal['probe_pixel_A']\n"
               "cy, cx = np.unravel_index(np.argmax(a), a.shape); up = _up(a[cy-24:cy+24, cx-24:cx+24], 8)\n"
               "lab, _ = ndimage.label(up >= up.max() / 2); pk = lab[np.unravel_index(np.argmax(up), up.shape)]\n"
               "value = 2 * math.sqrt((lab == pk).sum() * (p / 8) ** 2 / math.pi)")
def _probe_fwhm_up(acq, ref, a):
    p = float(acq.calibration["probe_pixel_A"])
    pr = np.asarray(acq.arrays["probe"], float)
    v = fwhm_halfmax_area(pr, p, 8)
    return MeasureResult(v, "Å", uncertainty=0.05 * p, k_feature=1.0 / v if v > 0 else None,
                         extras={"probe_pixel_A": p, "k_nyquist": 1 / (2 * p), "k_fov": 1 / (p * pr.shape[0]),
                                 "fwhm_2d_quantised": float(2 * math.sqrt((pr >= pr.max() / 2).sum() * p * p / math.pi))})


def _xyz_positions_px(acq, positions_A):
    """Map xyz (x, y) Å positions (structure centred on its bounding-box centre) to image (row, col) px."""
    p = float(acq.calibration["pixel_A"])
    n = acq.image.shape[0]
    pos = np.asarray(positions_A, float)
    ctr = (pos.max(0) + pos.min(0)) / 2
    return [((y - ctr[1]) / p + n / 2, (x - ctr[0]) / p + n / 2) for x, y in pos[:, :2]]


@measure("atom_z_exponent", "1",
         "power-law exponent n of background-subtracted integrated intensity vs Z for isolated atoms loaded with "
         "load_xyz (one acquisition, same geometry). Needs args xyz (text), Zs (list), positions_A (list of [x, y])",
         modes=("stem",), required_args=("Zs", "positions_A", "r_int_A"),
         repro="# see mic3.audit.measures_probe.atom_integrated_intensities (embedded below by the lead if needed)")
def _atom_z_exponent(acq, ref, a):
    pos = _xyz_positions_px(acq, a["positions_A"])
    p = float(acq.calibration["pixel_A"])
    r_int = float(a["r_int_A"])
    res = atom_integrated_intensities(acq.image, p, pos, r_int, a.get("r_bg_in_A", r_int + 0.8),
                                      a.get("r_bg_out_A", r_int + 2.0), refine_px=max(2.0, 0.5 / p))
    I = [max(r["integrated"], 1e-12) for r in res]
    fit = fit_power_law(a["Zs"], I)
    return MeasureResult(fit["n"], "1", uncertainty=fit["n_err"],
                         extras={"atoms": res, "Zs": list(a["Zs"]), "integrated": I, "pixel_A": p,
                                 "detector_mrad": acq.state.get("detector_mrad"),
                                 "ratio_to_last": [i / I[-1] for i in I]})


@measure("atom_xsec_ratio", "1",
         "integrated-intensity ratio I(atom i)/I(atom j) for isolated atoms in one load_xyz acquisition",
         modes=("stem",), required_args=("positions_A", "i", "j", "r_int_A"),
         repro="# see mic3.audit.measures_probe.atom_integrated_intensities")
def _atom_ratio(acq, ref, a):
    pos = _xyz_positions_px(acq, a["positions_A"])
    p = float(acq.calibration["pixel_A"])
    r_int = float(a["r_int_A"])
    res = atom_integrated_intensities(acq.image, p, pos, r_int, a.get("r_bg_in_A", r_int + 0.8),
                                      a.get("r_bg_out_A", r_int + 2.0), refine_px=max(2.0, 0.5 / p))
    i, j = int(a["i"]), int(a["j"])
    return MeasureResult(res[i]["integrated"] / res[j]["integrated"], "1", extras={"atoms": res})


@measure("atom_image_fwhm", "Å",
         "FWHM (Å) of the HAADF image of the isolated atom nearest the image centre (8x interpolated half-max area)",
         modes=("stem",),
         repro="# fwhm_halfmax_area(acq.arrays['image'] minus median, cal['pixel_A']) around the centre atom")
def _atom_image_fwhm(acq, ref, a):
    p = float(acq.calibration["pixel_A"])
    im = np.asarray(acq.image, float)
    n = im.shape[0]
    c = n // 2
    h = int(max(8, round(1.5 / p)))
    crop = im[c - h:c + h, c - h:c + h]
    bg = float(np.median(im))
    v = fwhm_halfmax_area(crop - bg, p, 8)
    return MeasureResult(v, "Å", uncertainty=0.05 * p, k_feature=1 / v,
                         extras={"pixel_A": p, "bg": bg, "k_nyquist": 1 / (2 * p), "k_fov": 1 / (n * p)})


@measure("bf_disc_radius_4d_mrad", "mrad",
         "BF-disc radius (mrad) of the scan-averaged 4D-STEM diffraction pattern, calibrated by detector_mrad_per_px",
         modes=("4d",),
         repro="pacbed = acq.arrays['datacube'].mean(axis=(0, 1))\n"
               "value = disc_radius_px(pacbed)[0] * cal['detector_mrad_per_px']")
def _bf_4d(acq, ref, a):
    cube = np.asarray(acq.arrays["datacube"], float)
    pac = cube.mean(axis=(0, 1))
    R, c = disc_radius_px(pac, a.get("frac", 0.5))
    mpp = float(acq.calibration["detector_mrad_per_px"])
    return MeasureResult(R * mpp, "mrad", uncertainty=0.5 * mpp, extras={"radius_px": R, "center": c,
                         "mrad_per_px": mpp, "reported_alpha": acq.state.get("convergence_mrad")})


@measure("ronch_ring_mrad", "mrad",
         "radius (mrad) of the azimuthal ('azimuthal') or radial ('radial') infinite-magnification ring of the "
         "Ronchigram from the texture-anisotropy profile; angular scale from the aperture disc (aperture_mrad)",
         modes=("ronch",), required_args=("which", "aperture_mrad"),
         repro="# r = ronchigram_rings_px(acq.arrays['pattern']); value = r[which+'_px']/r['aperture_radius_px']*aperture_mrad")
def _ronch_ring(acq, ref, a):
    r = ronchigram_rings_px(np.asarray(acq.arrays["pattern"], float), r_min_px=a.get("r_min_px", 4.0))
    mpp = float(a["aperture_mrad"]) / r["aperture_radius_px"]
    v = r[f"{a['which']}_px"] * mpp
    return MeasureResult(v, "mrad", uncertainty=2 * mpp, extras={**{k: v_ for k, v_ in r.items()
                         if not k.startswith("profile")}, "mrad_per_px": mpp,
                         "profile_A": r["profile_A"][::2]})
