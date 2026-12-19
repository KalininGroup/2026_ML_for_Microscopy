"""Black-box observable extractors: physical numbers from detector arrays + calibration only.

Pure NumPy/SciPy functions with no package-internal imports, so a finding's standalone repro script can inline
the exact function that produced the number (see ``mic3.audit.report``). Units are in every name or docstring.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, optimize, signal


# ---------------------------------------------------------------------------------------------------------
# Fourier-space image analysis (Thon rings, envelopes)
# ---------------------------------------------------------------------------------------------------------
def power_spectrum(image: np.ndarray, window: bool = True) -> np.ndarray:
    """|FFT|^2 of the mean-subtracted image (Hann-windowed), zero frequency at the array centre."""
    a = np.asarray(image, dtype=float)
    a = a - a.mean()
    if window:
        a = a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    return np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2


def radial_average(arr2d: np.ndarray, dk: float, center=None, nbins: int | None = None):
    """Azimuthal average of a centred 2-D array. Returns (k, mean) with k = radius_px * dk (bin centres)."""
    ny, nx = arr2d.shape
    cy, cx = (ny // 2, nx // 2) if center is None else center
    y, x = np.indices(arr2d.shape)
    r = np.hypot(y - cy, x - cx)
    nb = nbins or int(min(ny, nx) // 2)
    edges = np.linspace(0, nb, nb + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nb)
    s = np.bincount(idx[ok], weights=arr2d.ravel()[ok], minlength=nb)
    c = np.bincount(idx[ok], minlength=nb)
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return 0.5 * (edges[1:] + edges[:-1]) * dk, mean


def radial_power_spectrum(image: np.ndarray, pixel_A: float):
    """(k [1/Å], radially averaged power) of a square image with real-space pixel ``pixel_A``."""
    ps = power_spectrum(image)
    n = min(image.shape)
    return radial_average(ps, 1.0 / (n * pixel_A))


def nyquist_k(pixel_A: float) -> float:
    return 1.0 / (2.0 * pixel_A)


def _detrend_log(k: np.ndarray, p: np.ndarray, frac: float = 0.15) -> np.ndarray:
    """log(p) minus a broad running baseline (removes object spectrum and envelope, keeps ring modulation)."""
    lp = np.log(np.clip(p, np.nanmax(p) * 1e-30, None))
    w = max(5, int(len(k) * frac) | 1)
    base = ndimage.uniform_filter1d(ndimage.maximum_filter1d(lp, w), w)
    return lp - base


def thon_ring_minima(image: np.ndarray, pixel_A: float, k_min: float, k_max: float,
                     min_prominence: float = 1.0) -> np.ndarray:
    """Spatial frequencies (1/Å) of minima of the radial power spectrum between k_min and k_max.

    Minima positions are refined by a parabola through the three lowest samples (sub-bin precision).
    """
    k, p = radial_power_spectrum(image, pixel_A)
    sel = (k >= k_min) & (k <= min(k_max, nyquist_k(pixel_A))) & np.isfinite(p)
    kk, d = k[sel], _detrend_log(k[sel], p[sel])
    peaks, _ = signal.find_peaks(-d, prominence=min_prominence)
    out = []
    for i in peaks:
        if 0 < i < len(kk) - 1:
            y0, y1, y2 = d[i - 1], d[i], d[i + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            out.append(kk[i] + off * (kk[1] - kk[0]))
    return np.asarray(out)


def envelope_log_ratio(image: np.ndarray, ref_image: np.ndarray, pixel_A: float, k_min: float, k_max: float,
                       basis: np.ndarray | None = None, basis_fn=None):
    """Fit ln[PS(image)/PS(ref)](k) = c0 - c1 * b(k) over [k_min, k_max].

    Object spectrum, CTF oscillation and all envelopes common to both acquisitions cancel in the ratio, so c1
    isolates the *difference* of one damping term. With b(k) = pi^2 lam^2 k^4 (temporal envelope, rms
    convention) c1 = delta^2 - delta_ref^2 [Å^2]. Bins near CTF zeros are down-weighted by ref power.
    Returns dict(c0, c1, c1_err, k, log_ratio, weight).
    """
    k, p = radial_power_spectrum(image, pixel_A)
    _, pr = radial_power_spectrum(ref_image, pixel_A)
    sel = (k >= k_min) & (k <= min(k_max, nyquist_k(pixel_A))) & (p > 0) & (pr > 0)
    k, p, pr = k[sel], p[sel], pr[sel]
    b = basis_fn(k) if basis_fn is not None else (basis[sel] if basis is not None else k**4)
    y = np.log(p / pr)
    det = np.exp(_detrend_log(k, pr))  # ~1 at ring maxima, ~0 near zeros
    w = det**2
    A = np.vstack([np.ones_like(b), -b]).T
    AtW = A.T * w
    coef = np.linalg.solve(AtW @ A, AtW @ y)
    resid = y - A @ coef
    dof = max(1, len(y) - 2)
    cov = float(np.sum(w * resid**2) / dof) * np.linalg.inv(AtW @ A)
    return {"c0": float(coef[0]), "c1": float(coef[1]), "c1_err": float(math.sqrt(max(cov[1, 1], 0))),
            "k": k, "log_ratio": y, "weight": w}


def information_limit_from_ps(image: np.ndarray, pixel_A: float, k_min: float, noise_floor_frac: float = 0.1):
    """Highest k (1/Å) where ring modulation depth of the radial PS exceeds noise_floor_frac of its maximum."""
    k, p = radial_power_spectrum(image, pixel_A)
    sel = (k >= k_min) & (k <= nyquist_k(pixel_A)) & (p > 0)
    k, p = k[sel], p[sel]
    d = _detrend_log(k, p)
    depth = -ndimage.minimum_filter1d(d, 9)
    ok = np.nonzero(depth > noise_floor_frac * depth.max())[0]
    return float(k[ok[-1]]) if len(ok) else float("nan")


# ---------------------------------------------------------------------------------------------------------
# Diffraction
# ---------------------------------------------------------------------------------------------------------
def pattern_center(pattern: np.ndarray, box: int = 9) -> tuple[float, float]:
    """Centre of the direct beam: intensity-weighted centroid around the brightest pixel near the middle."""
    ny, nx = pattern.shape
    sub = pattern[ny // 4: 3 * ny // 4, nx // 4: 3 * nx // 4]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    iy += ny // 4
    ix += nx // 4
    h = box // 2
    win = pattern[max(0, iy - h): iy + h + 1, max(0, ix - h): ix + h + 1].astype(float)
    yy, xx = np.indices(win.shape)
    s = win.sum()
    return (float((yy * win).sum() / s + max(0, iy - h)), float((xx * win).sum() / s + max(0, ix - h)))


def bragg_peaks(pattern: np.ndarray, k_per_px: float, n_max: int = 60, min_sep_px: int = 4,
                rel_threshold: float = 1e-4, disk_px: int = 2, exclude_center_px: int = 3) -> list[dict]:
    """Local maxima of a diffraction pattern with background-subtracted integrated intensities.

    Each peak: kx, ky, k (1/Å), d (Å), intensity (disk sum minus annulus background), px (y, x).
    """
    a = np.asarray(pattern, dtype=float)
    cy, cx = pattern_center(a)
    mx = ndimage.maximum_filter(a, size=2 * min_sep_px + 1)
    cand = np.argwhere((a == mx) & (a > rel_threshold * a.max()))
    yy, xx = np.indices(a.shape)
    peaks = []
    for y, x in cand:
        r = math.hypot(y - cy, x - cx)
        if r < exclude_center_px:
            continue
        d2 = (yy - y) ** 2 + (xx - x) ** 2
        disk = d2 <= disk_px**2
        ann = (d2 > (disk_px + 1) ** 2) & (d2 <= (disk_px + 3) ** 2)
        inten = float(a[disk].sum() - np.median(a[ann]) * disk.sum())
        kx, ky = (x - cx) * k_per_px, (y - cy) * k_per_px
        kk = math.hypot(kx, ky)
        peaks.append({"kx": kx, "ky": ky, "k": kk, "d": 1 / kk if kk else float("inf"),
                      "intensity": inten, "px": (int(y), int(x))})
    peaks.sort(key=lambda p: -p["intensity"])
    return peaks[:n_max]


def friedel_pairs(peaks: list[dict], k_tol: float) -> list[dict]:
    """Match each g with -g (within k_tol, 1/Å). Returns pairs with asymmetry (I+ - I-)/(I+ + I-)."""
    out, used = [], set()
    for i, p in enumerate(peaks):
        if i in used:
            continue
        best, bd = None, k_tol
        for j, q in enumerate(peaks):
            if j == i or j in used:
                continue
            dd = math.hypot(p["kx"] + q["kx"], p["ky"] + q["ky"])
            if dd < bd:
                best, bd = j, dd
        if best is not None:
            used |= {i, best}
            q = peaks[best]
            s = p["intensity"] + q["intensity"]
            out.append({"k": 0.5 * (p["k"] + q["k"]), "I_plus": p["intensity"], "I_minus": q["intensity"],
                        "asymmetry": (p["intensity"] - q["intensity"]) / s if s else 0.0})
    return out


def ring_intensity(pattern: np.ndarray, k_per_px: float, g: float, half_width: float) -> float:
    """Background-subtracted intensity in an annulus |k - g| < half_width (1/Å) around the beam centre."""
    a = np.asarray(pattern, dtype=float)
    cy, cx = pattern_center(a)
    yy, xx = np.indices(a.shape)
    k = np.hypot(yy - cy, xx - cx) * k_per_px
    ring = np.abs(k - g) < half_width
    bg = (np.abs(k - g) >= 1.5 * half_width) & (np.abs(k - g) < 2.5 * half_width)
    return float(a[ring].sum() - np.median(a[bg]) * ring.sum())


# ---------------------------------------------------------------------------------------------------------
# Probe, STEM contrast
# ---------------------------------------------------------------------------------------------------------
def fwhm_2d(intensity: np.ndarray, pixel_A: float) -> float:
    """Equivalent-circle FWHM (Å): 2 sqrt(A_half / pi), A_half = area of the connected region >= max/2."""
    a = np.asarray(intensity, dtype=float)
    lab, _ = ndimage.label(a >= a.max() / 2)
    peak = lab[np.unravel_index(np.argmax(a), a.shape)]
    area = float((lab == peak).sum()) * pixel_A**2
    return 2 * math.sqrt(area / math.pi)


def fwhm_radial(intensity: np.ndarray, pixel_A: float) -> float:
    """FWHM (Å) from the azimuthal profile around the intensity maximum, linear interpolation at half max."""
    a = np.asarray(intensity, dtype=float)
    cy, cx = np.unravel_index(np.argmax(a), a.shape)
    r, prof = radial_average(a, pixel_A, center=(cy, cx))
    prof = prof / prof[0]
    i = int(np.argmax(prof < 0.5))
    if i == 0:
        return float("nan")
    r0, r1, p0, p1 = r[i - 1], r[i], prof[i - 1], prof[i]
    r_half = r0 + (0.5 - p0) * (r1 - r0) / (p1 - p0)
    # radial_average puts the centre pixel at bin centre 0.5*dk: shift so that r=0 is the maximum
    return float(2 * (r_half - 0.5 * pixel_A))


def fit_power_law(x, y, yerr=None) -> dict:
    """Fit y = A x^n in log space; returns n, n_err, A."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = None if yerr is None else (np.asarray(y) / np.asarray(yerr))
    p, cov = np.polyfit(np.log(x), np.log(y), 1, w=w, cov=len(x) > 3)
    n_err = float(math.sqrt(cov[0, 0])) if len(x) > 3 else float("nan")
    return {"n": float(p[0]), "n_err": n_err, "A": float(math.exp(p[1]))}


# ---------------------------------------------------------------------------------------------------------
# Counting statistics
# ---------------------------------------------------------------------------------------------------------
def noise_pair_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Two exposures of the same area: noise variance var(a-b)/2, mean, and N_eff = mean^2 / var_noise.

    For Poisson-limited data normalised to the mean, N_eff equals the electrons per pixel. ``identical``
    flags exposures whose noise realisations are the same (no independent shot noise).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    var = float(np.var(a - b) / 2)
    mean = float(np.mean((a + b) / 2))
    return {"var_noise": var, "mean": mean, "N_eff": mean**2 / var if var > 0 else float("inf"),
            "identical": bool(np.array_equal(a, b))}


def noise_highpass_stats(img: np.ndarray, sigma_px: float = 2.0) -> dict:
    """Single-exposure noise estimate from the residual after Gaussian smoothing (white-noise correction)."""
    a = np.asarray(img, float)
    r = a - ndimage.gaussian_filter(a, sigma_px)
    # fraction of white-noise variance kept by (1 - G_sigma): 1 - 1/(4 pi sigma^2) + ... (exact for 2-D):
    keep = 1 - 2 / (4 * math.pi * sigma_px**2) + 1 / (8 * math.pi * sigma_px**2)
    var = float(np.var(r) / keep)
    mean = float(a.mean())
    return {"var_noise": var, "mean": mean, "N_eff": mean**2 / var if var > 0 else float("inf")}


# ---------------------------------------------------------------------------------------------------------
# Spectroscopy
# ---------------------------------------------------------------------------------------------------------
def energy_axis(n: int, start_eV: float, eV_per_channel: float) -> np.ndarray:
    return start_eV + eV_per_channel * np.arange(n)


def eels_lowloss_ratios(spectrum: np.ndarray, E_eV: np.ndarray, zlp_half_window_eV: float, plasmon_eV: float,
                        n_max: int = 3) -> dict:
    """Integrals I_0 (ZLP), I_n (windows [(n-1/2)Ep, (n+1/2)Ep]), total; log-ratio t/lambda and I_n/I_0."""
    s, E = np.asarray(spectrum, float), np.asarray(E_eV, float)
    dE = float(E[1] - E[0])
    I0 = float(s[np.abs(E) <= zlp_half_window_eV].sum() * dE)
    It = float(s.sum() * dE)
    out = {"I0": I0, "I_total": It, "t_over_lambda": math.log(It / I0) if I0 > 0 and It > 0 else float("nan")}
    for n in range(1, n_max + 1):
        lo, hi = max((n - 0.5) * plasmon_eV, zlp_half_window_eV), (n + 0.5) * plasmon_eV
        In = float(s[(E > lo) & (E <= hi)].sum() * dE)
        out[f"I{n}"] = In
        out[f"P{n}_over_P0"] = In / I0 if I0 > 0 else float("nan")
    return out


def gaussian_peak_fit(spectrum: np.ndarray, E: np.ndarray, center: float, half_window: float) -> dict:
    """Gaussian + linear background fit in [center +- half_window]; returns center, fwhm, area (same units as E)."""
    s, E = np.asarray(spectrum, float), np.asarray(E, float)
    m = np.abs(E - center) <= half_window
    x, y = E[m], s[m]

    def model(x, A, mu, sig, b0, b1):
        return A * np.exp(-0.5 * ((x - mu) / sig) ** 2) + b0 + b1 * (x - center)

    sig0 = half_window / 4
    p0 = [max(y.max() - np.median(y), 1e-12), x[np.argmax(y)], sig0, np.median(y), 0.0]
    p, cov = optimize.curve_fit(model, x, y, p0=p0, maxfev=20000)
    perr = np.sqrt(np.clip(np.diag(cov), 0, None))
    fw = 2 * math.sqrt(2 * math.log(2))
    return {"center": float(p[1]), "fwhm": float(abs(p[2]) * fw), "fwhm_err": float(perr[2] * fw),
            "area": float(p[0] * abs(p[2]) * math.sqrt(2 * math.pi)), "amplitude": float(p[0])}


# ---------------------------------------------------------------------------------------------------------
# Ronchigram
# ---------------------------------------------------------------------------------------------------------
def aperture_radius_px(pattern: np.ndarray, frac: float = 0.2) -> tuple[float, tuple[float, float]]:
    """Radius (px) and centre of the bright illuminated disc (area of pixels above frac * 99th percentile)."""
    a = np.asarray(pattern, float)
    m = a > frac * np.percentile(a, 99)
    lab, _ = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, lab.max() + 1))
    disc = lab == (1 + int(np.argmax(sizes)))
    cy, cx = ndimage.center_of_mass(disc)
    return float(math.sqrt(disc.sum() / math.pi)), (float(cy), float(cx))


def ronchigram_texture_profile(pattern: np.ndarray, center, r_max_px: float, smooth_px: float = 1.0):
    """Azimuthal mean of the normalised local gradient energy |grad I|^2 / <I>^2 vs radius (px).

    Inside the flat-phase region the specimen is imaged at large, uniform magnification (low gradient energy);
    outside, aberrations demagnify/streak the speckle and the gradient energy rises.
    """
    a = ndimage.gaussian_filter(np.asarray(pattern, float), smooth_px)
    gy, gx = np.gradient(a)
    g = (gx**2 + gy**2) / np.mean(a[a > 0]) ** 2
    r, prof = radial_average(g, 1.0, center=center, nbins=int(r_max_px))
    return r, prof


def ronchigram_flat_radius_px(pattern: np.ndarray, rise: float = 0.5) -> dict:
    """Radius (px) where the texture profile first rises above min + rise*(max-min) inside the aperture."""
    R, c = aperture_radius_px(pattern)
    r, prof = ronchigram_texture_profile(pattern, c, 0.9 * R)
    sm = ndimage.uniform_filter1d(np.nan_to_num(prof), 5)
    lo, hi = np.nanmin(sm[: max(3, len(sm) // 3)]), np.nanmax(sm)
    i = int(np.argmax(sm > lo + rise * (hi - lo)))
    return {"flat_radius_px": float(r[i]), "aperture_radius_px": R, "center": c}
