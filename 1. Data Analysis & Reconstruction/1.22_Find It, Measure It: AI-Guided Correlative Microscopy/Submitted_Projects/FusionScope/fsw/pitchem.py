"""Brass pit chemistry: native-pixel EDS statistics, controls and an absorption model.

Every statistic here is computed on the *native* 90 x 90 EDS pixels.  Masks
drawn on the fine SEM grid (from AFM topography) are converted into a
per-EDS-pixel *purity* (fraction of that pixel's X-ray source footprint that
lies inside the mask); nothing is ever interpolated onto a finer grid and then
counted as extra measurements.

Main pieces
-----------
* :func:`purity_on_eds`      mask on SEM grid -> footprint-weighted fraction per EDS pixel
* :func:`snip_background`    SNIP continuum estimate (Ryan et al. 1988)
* :func:`fit_peaks`          Poisson-weighted linear peak fit on a background-subtracted spectrum
* :func:`currie_ld`          detection limit (Currie 1968)
* :func:`roi_statistics`     measured vs expected composition for one footprint, several control rules
* :func:`raytrace_transmission`  X-ray exit-path absorption through the AFM surface (relative to flat)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

# ---------------------------------------------------------------- line list (keV)
LINES = {
    "C Ka": 0.277, "N Ka": 0.392, "O Ka": 0.525, "F Ka": 0.677, "Na Ka": 1.041, "Mg Ka": 1.254,
    "Al Ka": 1.487, "Si Ka": 1.740, "P Ka": 2.013, "S Ka": 2.307, "Pb Ma": 2.342, "Cl Ka": 2.622,
    "K Ka": 3.313, "Sn La": 3.444, "Ca Ka": 3.691, "Mn Ka": 5.899, "Fe Ka": 6.404, "Ni Ka": 7.478,
    "Cu L": 0.935, "Zn L": 1.018, "Cu Ka": 8.046, "Cu Kb": 8.905, "Zn Ka": 8.637, "Zn Kb": 9.572,
    # detector artefacts (Si escape = parent - 1.740 keV; pile-up sums)
    "Cu Ka esc": 6.306, "Zn Ka esc": 6.897, "Cu Kb esc": 7.165,
    "Cu Ka+Cu Ka sum": 16.092, "Cu Ka+Zn Ka sum": 16.683, "Zn Ka+Zn Ka sum": 17.274,
}
MAJOR = ("Cu L", "Zn L", "Cu Ka", "Cu Kb", "Zn Ka", "Zn Kb")


def fwhm_kev(E_keV, fwhm_mnka_eV=125.0):
    """SDD resolution model (Fiori & Newbury): FWHM^2 = noise^2 + 2.5*E (eV)."""
    noise2 = fwhm_mnka_eV ** 2 - 2.5 * 5895.0
    return np.sqrt(np.maximum(noise2 + 2.5 * np.asarray(E_keV) * 1000.0, 1.0)) / 1000.0


# ---------------------------------------------------------------- footprints
def footprint_kernel(sem_px_um, eds_px_um, sigma_um):
    """Box (one EDS pixel) convolved with a Gaussian X-ray source spread, on the SEM grid."""
    half = eds_px_um / 2.0
    r = int(np.ceil((half + 3 * sigma_um) / sem_px_um))
    x = np.arange(-r, r + 1) * sem_px_um
    from scipy.special import erf
    s = max(sigma_um, 1e-6) * np.sqrt(2)
    k1 = 0.5 * (erf((x + half) / s) - erf((x - half) / s))
    k = np.outer(k1, k1)
    return k / k.sum()


def purity_on_eds(mask_sem, valid_sem, sem_frame, eds_xy_world, eds_px_um, sigma_um):
    """Fraction of each EDS pixel's footprint inside ``mask_sem``.

    ``eds_xy_world`` = (X, Y) stage coordinates of EDS pixel centres *after*
    registration.  Pixels whose footprint is not fully covered by ``valid_sem``
    are returned as NaN.
    """
    k = footprint_kernel(sem_frame.px, eds_px_um, sigma_um)
    m = ndi.convolve(mask_sem.astype(float) * valid_sem, k, mode="constant")
    v = ndi.convolve(valid_sem.astype(float), k, mode="constant")
    c, r = sem_frame.to_pix(*eds_xy_world)
    pm = ndi.map_coordinates(m, [r, c], order=1, cval=0.0)
    pv = ndi.map_coordinates(v, [r, c], order=1, cval=0.0)
    out = np.where(pv > 0.98, pm / np.maximum(pv, 1e-9), np.nan)
    return out


def mean_on_eds(img_sem, valid_sem, sem_frame, eds_xy_world, eds_px_um, sigma_um):
    """Footprint-weighted mean of a SEM-grid image at each EDS pixel (NaN outside coverage)."""
    k = footprint_kernel(sem_frame.px, eds_px_um, sigma_um)
    a = np.where(valid_sem, img_sem, 0.0)
    num = ndi.convolve(a, k, mode="constant")
    den = ndi.convolve(valid_sem.astype(float), k, mode="constant")
    c, r = sem_frame.to_pix(*eds_xy_world)
    pn = ndi.map_coordinates(num, [r, c], order=1, cval=0.0)
    pd = ndi.map_coordinates(den, [r, c], order=1, cval=0.0)
    return np.where(pd > 0.98, pn / np.maximum(pd, 1e-9), np.nan)


# ---------------------------------------------------------------- spectra
def snip_background(y, m=20, iterations=None):
    """SNIP background (Ryan et al., NIM B 34 (1988) 396) on the LLS-transformed spectrum."""
    y = np.asarray(y, float)
    v = np.log(np.log(np.sqrt(np.maximum(y, 0) + 1) + 1) + 1)
    n = len(v)
    for p in range(1, (iterations or m) + 1):
        a = v.copy()
        a[p:n - p] = np.minimum(v[p:n - p], 0.5 * (v[:n - 2 * p] + v[2 * p:]))
        v = a
    return (np.exp(np.exp(v) - 1) - 1) ** 2 - 1


def fit_peaks(E_keV, y, bg, lines, fwhm_mnka_eV=125.0, gain=1.0, offset=0.0, window_fwhm=2.5):
    """Linear least squares of unit-area Gaussians on (y - bg).

    Variance per channel = max(y, 1) (Poisson, the stored counts are integers);
    background uncertainty is added through the SNIP estimate variance
    approximation var_bg = bg / n_eff with n_eff ~ 10 channels.
    Returns dict line -> (net counts, s.d., background counts in +-1 FWHM, L_D).
    """
    y = np.asarray(y, float)
    E = np.asarray(E_keV, float)
    sel = np.zeros_like(E, bool)
    cols = []
    for l in lines:
        mu = LINES[l] * gain + offset
        sig = fwhm_kev(LINES[l], fwhm_mnka_eV) / 2.3548
        sel |= np.abs(E - mu) < window_fwhm * 2.3548 * sig
    x = E[sel]
    for l in lines:
        mu = LINES[l] * gain + offset
        sig = fwhm_kev(LINES[l], fwhm_mnka_eV) / 2.3548
        g = np.exp(-0.5 * ((x - mu) / sig) ** 2)
        g_full = np.exp(-0.5 * ((E - mu) / sig) ** 2)
        cols.append(g / max(g_full.sum(), 1e-12))
    D = np.stack(cols, 1)
    r = (y - bg)[sel]
    var = np.maximum(y[sel], 1.0) + np.maximum(bg[sel], 0) / 10.0
    W = 1.0 / var
    A = D.T @ (D * W[:, None])
    cov = np.linalg.pinv(A)
    coef = cov @ (D.T @ (W * r))
    out = {}
    for i, l in enumerate(lines):
        mu = LINES[l] * gain + offset
        fw = fwhm_kev(LINES[l], fwhm_mnka_eV)
        win = np.abs(E - mu) <= fw
        B = float(np.maximum(bg[win], 0).sum())
        out[l] = {"net": float(coef[i]), "sd": float(np.sqrt(max(cov[i, i], 0))), "bg_1fwhm": B,
                  "LD_counts": currie_ld(B)}
    return out


def currie_ld(B):
    """Currie (Anal. Chem. 40 (1968) 586) detection limit, paired-blank form: L_D = 2.71 + 4.65 sqrt(B)."""
    return float(2.71 + 4.65 * np.sqrt(max(B, 0.0)))


def overlaps_major(line, fwhm_mnka_eV=125.0):
    if line in MAJOR:
        return False
    return any(abs(LINES[line] - LINES[m]) < 1.2 * fwhm_kev(LINES[m], fwhm_mnka_eV) for m in MAJOR)


# ---------------------------------------------------------------- spatial helpers
def neighbour_mean(img, valid, radius=2):
    """Leave-self-out neighbourhood mean (ring kernel excludes the centre pixel)."""
    r = radius
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = ((xx ** 2 + yy ** 2) <= r * r).astype(float)
    k[r, r] = 0.0
    a = np.where(valid, img, 0.0)
    num = ndi.convolve(a, k, mode="constant")
    den = ndi.convolve(valid.astype(float), k, mode="constant")
    return np.where(den > 0.5 * k.sum(), num / np.maximum(den, 1e-9), np.nan)


def inpaint_expected(img, known, window_slice):
    """Biharmonic inpainting of ``img`` where ``known`` is False, inside ``window_slice`` only."""
    from skimage.restoration import inpaint_biharmonic
    sub = img[window_slice].copy()
    kn = known[window_slice]
    if kn.all():
        return img.copy()
    fill = np.nanmedian(sub[kn])
    sub = np.where(kn, sub, fill)
    out = inpaint_biharmonic(sub, ~kn)
    res = img.copy()
    res[window_slice] = np.where(kn, img[window_slice], out)
    return res


# ---------------------------------------------------------------- absorption ray trace
def raytrace_transmission(h_um, px_um, points_rc, depths_um, depth_w, mu_rho_cm2g, rho_gcm3,
                          azimuth_deg, takeoff_deg, step_um=0.04, n_steps=110):
    """Relative exit-path transmission T = <exp(-mu rho L)> / <exp(-mu rho z/sin psi)>.

    h_um        surface height map (µm) on a regular grid (px_um spacing), rows = +y.
    points_rc   (N, 2) source columns (row, col) where X-rays are generated below the surface.
    depths_um   generation depths below the local surface (vertical), weights ``depth_w``.
    mu_rho      dict name -> mass attenuation coefficient (cm^2/g); returns dict name -> (N,) T.
    The ray leaves toward the detector: direction (cos psi cos phi, cos psi sin phi, sin psi)
    in (x=col, y=row, z=up) coordinates; the path length counted is the part below the surface.
    """
    psi = np.deg2rad(takeoff_deg)
    phi = np.deg2rad(azimuth_deg)
    dx, dy, dz = np.cos(psi) * np.cos(phi), np.cos(psi) * np.sin(phi), np.sin(psi)
    ny, nx = h_um.shape
    s = (np.arange(n_steps) + 0.5) * step_um
    r0 = points_rc[:, 0].astype(float)
    c0 = points_rc[:, 1].astype(float)
    h0 = h_um[points_rc[:, 0], points_rc[:, 1]]
    rr = r0[:, None] + (dy * s / px_um)[None, :]
    cc = c0[:, None] + (dx * s / px_um)[None, :]
    inside = (rr >= 0) & (rr <= ny - 1) & (cc >= 0) & (cc <= nx - 1)
    hs = h_um[np.clip(np.rint(rr), 0, ny - 1).astype(int), np.clip(np.rint(cc), 0, nx - 1).astype(int)]
    hs = np.where(inside, hs, np.median(h_um))  # outside the window: assume mean plane
    out = {}
    L = []
    for z in depths_um:
        zr = (h0 - z)[:, None] + dz * s[None, :]
        L.append(((zr < hs).sum(1)) * step_um)  # path length below the surface
    L = np.stack(L, 1)  # (N, nz)
    flat = np.asarray(depths_um)[None, :] / np.sin(psi)
    w = np.asarray(depth_w, float)
    w = w / w.sum()
    for name, mr in mu_rho_cm2g.items():
        mu = mr * rho_gcm3 * 1e-4  # 1/µm
        t = (np.exp(-mu * L) * w).sum(1) / (np.exp(-mu * flat) * w).sum(1)
        out[name] = t
    return out


def generation_depths(R_um, n=8):
    """Depth samples and weights for a simple phi(rho z)-like profile peaking at ~0.25 R."""
    z = (np.arange(n) + 0.5) / n * R_um
    w = np.exp(-((z - 0.25 * R_um) / (0.45 * R_um)) ** 2)
    return z, w


def kanaya_okayama_um(E0_keV, A, Z, rho, Ec_keV=0.0):
    """Kanaya-Okayama (J. Phys. D 5 (1972) 43) range; with Ec>0 the X-ray generation range."""
    return 0.0276 * A * (E0_keV ** 1.67 - Ec_keV ** 1.67) / (Z ** 0.889 * rho)


# ---------------------------------------------------------------- statistics
def tost(diff, se, margin, alpha=0.05):
    """Two one-sided tests; returns p-value of equivalence and the (1-2 alpha) CI."""
    from scipy.stats import norm
    lo = diff - norm.ppf(1 - alpha) * se
    hi = diff + norm.ppf(1 - alpha) * se
    p1 = 1 - norm.cdf((diff + margin) / se)
    p2 = norm.cdf((diff - margin) / se)
    return float(max(p1, p2)), (float(lo), float(hi))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def sideband_net(E_keV, y, center_keV, fwhm_keV, inner=1.5, outer=3.0):
    """Net peak counts with a straight-line background from two side windows.

    Peak window |E - c| <= 1 FWHM (98 % of a Gaussian); side windows inner..outer FWHM
    on both sides.  Returns net, s.d. (Poisson on gross + propagated background),
    background counts B under the window and the Currie (1968) detection limit.
    """
    E = np.asarray(E_keV, float); y = np.asarray(y, float)
    d = np.abs(E - center_keV) / fwhm_keV
    win = d <= 1.0
    side = (d >= inner) & (d <= outer)
    A = np.c_[np.ones(side.sum()), E[side] - center_keV]
    coef, *_ = np.linalg.lstsq(A, y[side], rcond=None)
    bgw = coef[0] + coef[1] * (E[win] - center_keV)
    B = float(np.maximum(bgw, 0).sum())
    G = float(y[win].sum())
    var_b = B * win.sum() / max(side.sum(), 1)
    return {"net": G - B, "sd": float(np.sqrt(G + var_b)), "bg": B, "LD_counts": currie_ld(B),
            "detected": bool(G - B > currie_ld(B))}
