"""EDS spectrum-image analysis: peak fitting, composition, uncertainty.

* Per-pixel net intensities of overlapping K lines (Cu Ka/Kb, Zn Ka/Kb) are
  obtained by linear least squares with Gaussian peak templates and a linear
  background (templates calibrated once on the cumulative spectrum).  This
  handles Cu Kb / Zn Ka overlap that simple window integration misses.
* Composition: Cu/(Cu+Zn) from K-line k-ratios with a first-principles
  standardless sensitivity factor (ionisation cross-section x fluorescence
  yield x line fraction / atomic weight).  For adjacent elements (Z=29/30)
  matrix (ZAF) factors nearly cancel, so the *relative* phase contrast is
  robust; the absolute value carries an estimated +-5 wt% systematic error
  that is reported.
* Poisson uncertainty is propagated to every pixel and ROI.
* Minor/trace elements in an ROI are screened by comparing the ROI spectrum
  with a continuum-matched reference spectrum, line by line (z-scores).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

# keV
LINES = {
    "C Ka": 0.277, "N Ka": 0.392, "O Ka": 0.525, "F Ka": 0.677, "Na Ka": 1.041, "Mg Ka": 1.254,
    "Al Ka": 1.487, "Si Ka": 1.740, "P Ka": 2.013, "S Ka": 2.307, "Cl Ka": 2.622, "K Ka": 3.313,
    "Ca Ka": 3.691, "Ti Ka": 4.511, "Cr Ka": 5.415, "Mn Ka": 5.899, "Fe Ka": 6.404, "Co Ka": 6.930,
    "Ni Ka": 7.478, "Cu La": 0.930, "Cu Ka": 8.048, "Cu Kb": 8.905, "Zn La": 1.012, "Zn Ka": 8.639,
    "Zn Kb": 9.572, "Sn La": 3.444, "Pb Ma": 2.342, "Pb La": 10.551, "Nb La": 2.166, "Ta Ma": 1.710,
    "Bi Ma": 2.423,
    # detector artefacts worth naming explicitly
    "Si Ka sum peak": 3.480, "Cu Ka sum peak": 16.096,
}


def kanaya_okayama_range_um(E0_keV, A, Z, rho):
    """Electron range (µm), Kanaya-Okayama: R = 0.0276 A E^1.67 / (Z^0.889 rho)."""
    return 0.0276 * A * E0_keV ** 1.67 / (Z ** 0.889 * rho)

# atomic data for the standardless Cu/Zn sensitivity
ATOM = {
    "Cu": {"A": 63.546, "Ec": 8.979, "omega": 0.445, "ka_frac": 0.882},
    "Zn": {"A": 65.38, "Ec": 9.659, "omega": 0.474, "ka_frac": 0.880},
}


def fwhm_ev(E_keV, fwhm_mnka=130.0):
    """Si-detector energy resolution model (Fiori & Newbury)."""
    noise = fwhm_mnka ** 2 - 2.5 * 5.895 * 1000
    return np.sqrt(np.maximum(noise + 2.5 * E_keV * 1000, 1))


def k_sensitivity(el, E0_keV):
    a = ATOM[el]
    U = E0_keV / a["Ec"]
    Q = np.log(U) / (U * a["Ec"] ** 2)  # Bethe-like ionisation cross-section shape
    return Q * a["omega"] * a["ka_frac"] / a["A"]


def calibrate_k_templates(E_eV, spec, lines=("Cu Ka", "Cu Kb", "Zn Ka", "Zn Kb"), window=(7.5, 10.2)):
    """Fit centre shift, gain and resolution on a high-count spectrum."""
    E = E_eV / 1000.0
    m = (E > window[0]) & (E < window[1])
    x, y = E[m], spec[m]
    cent = np.array([LINES[l] for l in lines])

    def model(p):
        off, gain, fw = p[:3]
        amps = p[3:3 + len(lines)]
        b0, b1 = p[3 + len(lines):]
        out = b0 + b1 * (x - x.mean())
        for c, a in zip(cent, amps):
            mu = c * gain + off
            sig = fwhm_ev(c, fw) / 1000 / 2.3548
            out = out + a * np.exp(-0.5 * ((x - mu) / sig) ** 2)
        return out

    p0 = [0.0, 1.0, 130.0] + [y.max()] * len(lines) + [np.median(y), 0.0]
    r = least_squares(lambda p: (model(p) - y) / np.sqrt(np.maximum(y, 1)), p0,
                      bounds=([-0.05, 0.98, 90] + [0] * len(lines) + [-np.inf, -np.inf],
                              [0.05, 1.02, 200] + [np.inf] * len(lines) + [np.inf, np.inf]))
    off, gain, fw = r.x[:3]
    return {"lines": list(lines), "offset_keV": float(off), "gain": float(gain), "fwhm_MnKa_eV": float(fw),
            "window_keV": list(window), "amps": r.x[3:3 + len(lines)].tolist(),
            "redchi2": float(np.sum(r.fun ** 2) / (len(y) - len(r.x)))}


def design_matrix(E_eV, cal):
    E = E_eV / 1000.0
    m = (E > cal["window_keV"][0]) & (E < cal["window_keV"][1])
    x = E[m]
    cols = []
    for l in cal["lines"]:
        c = LINES[l]
        mu = c * cal["gain"] + cal["offset_keV"]
        sig = fwhm_ev(c, cal["fwhm_MnKa_eV"]) / 1000 / 2.3548
        g = np.exp(-0.5 * ((x - mu) / sig) ** 2)
        cols.append(g / g.sum())  # unit-area template -> amplitude = net counts
    cols += [np.ones_like(x), x - x.mean()]
    return m, np.stack(cols, 1)


def fit_lines_cube(cube, E_eV, cal, bin_sigma=0.0):
    """Linear LSQ of templates for every pixel -> net counts + Poisson s.d."""
    m, D = design_matrix(E_eV, cal)
    Y = np.asarray(cube[..., m], float)
    if bin_sigma > 0:
        Y = ndi.gaussian_filter(Y, (bin_sigma, bin_sigma, 0))
    shp = Y.shape[:-1]
    Y2 = Y.reshape(-1, Y.shape[-1])
    # weighted by the mean spectrum (stable Poisson weights)
    w = 1.0 / np.maximum(Y2.mean(0), 1.0)
    Dw = D * w[:, None]
    P = np.linalg.solve(D.T @ Dw, Dw.T)  # (k, nE)
    coef = Y2 @ P.T
    # Poisson variance of each coefficient: sum_e P^2 * mu_e (mu from fit)
    mu = np.clip(coef @ D.T, 1e-6, None)
    var = mu @ (P.T ** 2)
    out = {}
    for i, l in enumerate(cal["lines"]):
        out[l] = coef[:, i].reshape(shp)
        out[l + "_sd"] = np.sqrt(var[:, i]).reshape(shp)
    return out


def cu_fraction(I_cu, I_zn, sd_cu, sd_zn, E0_keV=15.0):
    """Approximate Cu weight fraction Cu/(Cu+Zn) and its 1-sigma (Poisson)."""
    s_cu, s_zn = k_sensitivity("Cu", E0_keV), k_sensitivity("Zn", E0_keV)
    c_cu = I_cu / s_cu
    c_zn = I_zn / s_zn
    f = c_cu / (c_cu + c_zn)
    # error propagation
    dfdcu = c_zn / (c_cu + c_zn) ** 2 / s_cu
    dfdzn = -c_cu / (c_cu + c_zn) ** 2 / s_zn
    sd = np.sqrt((dfdcu * sd_cu) ** 2 + (dfdzn * sd_zn) ** 2)
    return f, sd, {"sensitivity_Zn_over_Cu": float(s_zn / s_cu),
                   "systematic_note": "standardless; adjacent-Z ZAF ~cancels; absolute wt% +-5% systematic"}


def window_net(spec, E_eV, line, half_width_eV=None, bg_gap_eV=60, bg_width_eV=120):
    """Simple background-subtracted window counts for one line (1-D or cube)."""
    c = LINES[line] * 1000
    hw = half_width_eV or 1.0 * fwhm_ev(LINES[line])
    E = E_eV
    pk = (E >= c - hw) & (E <= c + hw)
    lo = (E >= c - hw - bg_gap_eV - bg_width_eV) & (E < c - hw - bg_gap_eV)
    hi = (E > c + hw + bg_gap_eV) & (E <= c + hw + bg_gap_eV + bg_width_eV)
    s = np.asarray(spec, float)
    P = s[..., pk].sum(-1)
    bl = s[..., lo].mean(-1)
    bh = s[..., hi].mean(-1)
    bg = 0.5 * (bl + bh) * pk.sum()
    var = P + (pk.sum() ** 2) * 0.25 * (s[..., lo].sum(-1) / max(lo.sum(), 1) ** 2 + s[..., hi].sum(-1) / max(hi.sum(), 1) ** 2)
    return P - bg, np.sqrt(np.maximum(var, 1))


def screen_elements(roi_spec, ref_spec, E_eV, continuum_keV=(2.5, 7.5), lines=None):
    """Excess counts of each line in ROI vs continuum-scaled reference.

    Returns list of (line, excess, z, roi_net, ref_net, overlaps_major_line)
    sorted by |z|; lines overlapping a major Cu/Zn line are flagged because
    their windows mostly measure the major line's shape change.  z>4 is reported as
    a detected difference, z<-4 as a depletion.
    """
    lines = lines or [l for l in LINES if LINES[l] < E_eV.max() / 1000 - 0.3]
    majors = [l for l in ("Cu La", "Zn La", "Cu Ka", "Cu Kb", "Zn Ka", "Zn Kb") if l in LINES]
    E = E_eV / 1000
    cm = (E > continuum_keV[0]) & (E < continuum_keV[1])
    k = roi_spec[cm].sum() / max(ref_spec[cm].sum(), 1)
    out = []
    for l in lines:
        nr, sr = window_net(roi_spec, E_eV, l)
        nf, sf = window_net(ref_spec * k, E_eV, l)
        sf = sf * np.sqrt(k)
        z = (nr - nf) / np.sqrt(sr ** 2 + sf ** 2)
        overlap = any(abs(LINES[l] - LINES[m]) < 1.5 * fwhm_ev(LINES[m]) / 1000 for m in majors if m != l)
        out.append((l, float(nr - nf), float(z), float(nr), float(nf), bool(overlap)))
    return sorted(out, key=lambda t: -abs(t[2])), float(k)


def total_counts(cube):
    return np.asarray(cube).sum(-1)


def gmm_1d(x, w=None, k=2, n_iter=200, seed=0):
    """Tiny 1-D Gaussian mixture (EM) returning means, sds, weights, posterior fn."""
    x = np.asarray(x, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    q = np.quantile(x, np.linspace(0.2, 0.8, k))
    mu, sd, pi = q.copy(), np.full(k, x.std() / k), np.full(k, 1 / k)
    for _ in range(n_iter):
        ll = np.stack([pi[j] * np.exp(-0.5 * ((x - mu[j]) / sd[j]) ** 2) / sd[j] for j in range(k)], 1) + 1e-300
        r = ll / ll.sum(1, keepdims=True) * w[:, None]
        nk = r.sum(0)
        mu = (r * x[:, None]).sum(0) / nk
        sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / nk) + 1e-9
        pi = nk / nk.sum()
    order = np.argsort(mu)
    mu, sd, pi = mu[order], sd[order], pi[order]

    def posterior(v):
        v = np.asarray(v, float)
        ll = np.stack([pi[j] * np.exp(-0.5 * ((v - mu[j]) / sd[j]) ** 2) / sd[j] for j in range(k)], -1) + 1e-300
        return ll / ll.sum(-1, keepdims=True)

    return mu, sd, pi, posterior
