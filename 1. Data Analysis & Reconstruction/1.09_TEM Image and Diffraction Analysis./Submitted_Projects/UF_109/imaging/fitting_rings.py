import pandas as pd
import numpy as np, matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.optimize import curve_fit


def waterfall_to_array(df, ang_sq, plot=True):
    """
    DataFrame of integrated dataset (rows = x axis units, essentially the radius of the rings, & columns = angle labels from rotate-and-integrate)
    convert to array (n_r, n_angles), angles in radians
    """

    A = df.to_numpy(dtype=float).copy()
    theta = np.deg2rad(df.columns.astype(float).to_numpy())

    for j in range(A.shape[1]):
        bad = ~np.isfinite(A[:, j])
        if bad.any() and (~bad).sum() > 1:
            A[bad, j] = np.interp(ang_sq[bad], ang_sq[~bad], A[~bad, j])

    if plot:
        low, high = np.nanpercentile(df, [1, 99])
        plt.figure(figsize=(6, 6))
        plt.imshow(A.T, aspect='auto', origin='lower', cmap='magma', vmin=low, vmax=high, extent=[ang_sq[0], ang_sq[-1], np.degrees(theta[0]), np.degrees(theta[-1])])
        plt.xlabel('ang_sq'); plt.ylabel('rotation angle (deg)')
        plt.show()

    return A, theta


def values_per_image(entry):
    """
    Wavelength (Å), Cs (Å) and Å⁻¹ per spectrum pixel for one power_spectra entry.
    """
    ## convert to V
    V = entry["kV"] * 1e3 
    ## equation from doi 10.1016/j.jsb.2006.07.021 -- used more sig figs
    lam = 12.264 / np.sqrt(V + (0.97848e-6 * V ** 2))
    ## convert Cs from mm to Å
    Cs = entry["Cs_mm"] * 1e7
    ## per pixel image convert 
    k_per_px = 1 / (entry["ps"].shape[0] * entry["pixel_A"])
    
    return lam, Cs, k_per_px


def gauss(x, amp, mu, sigma, b0, b1):
    """Gaussian on a sloped background: amp > 0 is a bright ring, amp < 0 a dark ring."""
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + b0 + b1 * (x - mu)


def fit_gauss_center(x, y, center, half_width=6, dark=True):
    """
    Fits a Gaussian dip (dark=True) or peak (dark=False)
    Returns the ring position, or nan if there's no clear ring in the window
    """

    selected_range = np.abs(x - center) <= half_width
    x, y = x[selected_range], y[selected_range]

    if len(x) < 6:
        return np.nan
    
    ## dip: amplitude <= 0 (fit dark rings); peak: amplitude >= 0 (fit bright bands)
    a0, a_low, a_high = (y.min() - y.max(), -np.inf, 0) if dark else (y.max() - y.min(), 0, np.inf)

    ## scipy curve fit
    try:
        p, _ = curve_fit(gauss, x, y, p0=[a0, center, half_width / 2, np.median(y), 0], maxfev=200, bounds=([a_low, center - half_width, 0.5, -np.inf, -np.inf], [a_high, center + half_width, half_width, np.inf, np.inf]))
    except (RuntimeError, ValueError):
        return np.nan
    ## center pushed to the window edge = the ring isn't in this window

    return p[1] if abs(p[1] - center) < 0.8 * half_width else np.nan


def fit_sine_robust(y, theta, nsig=3):
    """
    Fits y = c0 + c1 cos 2theta + c2 sin 2theta. Drops points with n-sigma stdev off the curve and refits until nothing changes
    Returns (c0, c1, c2) coeffs & which points were kept
    """
    kept_points = np.isfinite(y)

    for _ in range(10):
        if kept_points.sum() < 10:
            return np.full(3, np.nan), kept_points
        
        X = np.column_stack([np.ones(kept_points.sum()), np.cos(2 * theta[kept_points]), np.sin(2 * theta[kept_points])])
        c, *_ = np.linalg.lstsq(X, y[kept_points], rcond=None)

        sine_fit = y - (c[0] + c[1] * np.cos(2 * theta) + c[2] * np.sin(2 * theta))

        ## standard deviation from median 
        mad = 1.4826 * np.median(np.abs(sine_fit[kept_points] - np.median(sine_fit[kept_points])))
        kept_data = np.isfinite(y) & (np.abs(sine_fit) < nsig * mad)

        if (kept_data == kept_points).all():
            break
        kept_points = kept_data

    return c, kept_points


def seed_rings(A, r, theta, r_range, dark=True, side=3, max_amp=20, min_z=4.5, max_rings=10):
    """
    Try curves r = c0 + amp·cos 2(θ−φ) and then score how much darker (or brighter) the waterfall is along it than pixels either side, averaged over all angles.
    Returns [(curve (n_angles,), z score)] for curves scoring at least min_z std 
    """
    def mean_along(R):
        ## mean of A along curves R (n_curves, n_angles), nearest radius bin in each column
        i = np.rint((R - r[0]) / (r[1] - r[0])).astype(int)
        v = A[np.clip(i, 0, len(r) - 1), np.arange(A.shape[1])]
        return np.nanmean(np.where((i >= 0) & (i < len(r)), v, np.nan), axis=1)

    sign = -1 if dark else 1

    ## range c0 values to try
    c0 = np.arange(r_range[0], r_range[1] + 1.0)

    curves, score = [], []

    for amp in range(max_amp + 1):
        for phi in np.radians(np.arange(0, 180, 6) if amp else [0]):
            ## approximation
            R = c0[:, None] + amp * np.cos(2 * (theta - phi))
            curves.append(R)
            score.append(sign * (mean_along(R) - (mean_along(R - side) + mean_along(R + side)) / 2))
    curves, score = np.vstack(curves), np.concatenate(score)

    ## z score from median absolute deviation used before
    z = (score - np.nanmedian(score)) / (1.4826 * np.nanmedian(np.abs(score - np.nanmedian(score))))

    rings = []

    while len(rings) < max_rings and np.nanmax(z) >= min_z:
        b = np.nanargmax(z)
        rings.append((curves[b], z[b]))

        ## drop curves that share this ring posiiton over more than 30% of the angles
        z[np.mean(np.abs(curves - curves[b]) < 3, axis=1) > 0.3] = np.nan

    return rings


def fit_ring(A, r, theta, start, half_width=6, dark=True, n_iter=2, step=2):
    """
    Gaussian fit at every angle (neighbouring angles share most of their pixels), window center on the curve then refit the curve and repeat. 
    Returns ring radius per angle (nan where not fitted or rejected) and (c0, c1, c2).
    """
    cols = np.arange(0, A.shape[1], step)

    pred = start

    for _ in range(n_iter):
        mu = np.full(A.shape[1], np.nan)
        mu[cols] = [fit_gauss_center(r, A[:, j], pred[j], half_width, dark) for j in cols]
        c, keep = fit_sine_robust(mu, theta)
        ## c0+c1cos+c2sin
        pred = c[0] + c[1] * np.cos(2 * theta) + c[2] * np.sin(2 * theta)

    return np.where(keep, mu, np.nan), c


def find_rings(A, r, theta, r_range, dark=True, half_width=6, min_z=4.5):
    """
    Finds dark (dark=True) or bright rings in the waterfall A (n_r, n_angles). gets rid of outliers
    Returns:
        radius per angle (n_rings, n_angles), nan where not fitted or rejected
        sine coefficients (n_rings, 3): r = c0 + c1 cos2θ + c2 sin2θ
        z score of each ring (how clear the ring is / for reference)
    """
    ## c0+c1cos+c2sin
    curve = lambda c: c[0] + c[1] * np.cos(2 * theta) + c[2] * np.sin(2 * theta)
    radii, coeffs, zs = [], [], []

    for start, z in seed_rings(A, r, theta, r_range, dark, min_z=min_z):
        mu, c = fit_ring(A, r, theta, start, half_width, dark)
        if np.isnan(c).any():
            continue

        ## make sure rings don't overlap -- skip one that crosses (or lands within 1 px of) a stronger ring already found
        if any(not ((curve(c) - curve(c2)).min() > 1 or (curve(c) - curve(c2)).max() < -1) for c2 in coeffs):
            continue

        radii.append(mu); coeffs.append(c); zs.append(z)

    if not coeffs:
        return np.empty((0, A.shape[1])), np.empty((0, 3)), np.empty(0)
    
    order = np.argsort([c[0] for c in coeffs])

    return np.array(radii)[order], np.array(coeffs)[order], np.array(zs)[order]


def defocus_from_ring(radius_px, n, entry):
    """
    Defocus (A) at each point of a dark ring of order n: solves chi = n*pi for defocus.
    """
    lam, Cs, k_per_pix = values_per_image(entry)

    k = radius_px * k_per_pix

    ## equation from doi:10.1016/j.jsb.2006.07.021 (eq.2) , rearranged to solve for defocus (delta f) instead of chi
    return (n - 0.5 * Cs * lam**3 * k**4) / (lam * k**2)



def ring_radius(defocus, n, entry, near):
    """
    Radius (px) where chi = n*pi for defocus (A). can be two (inside and outside the turning point, call one near)
    """
    lam, Cs, k_per_pix = values_per_image(entry)

    ## constants from defocus for a quadratic
    a = 0.5 * Cs * lam**3 
    b = lam * defocus
    
    with np.errstate(invalid="ignore"):
        k2 = np.stack([(-b + np.sqrt(b**2 + 4 * a * n)) / (2 * a), (-b - np.sqrt(b**2 + 4 * a * n)) / (2 * a)])
        roots = np.sqrt(k2) / k_per_pix
        ## quadratic

    pick = np.argmin(np.abs(np.nan_to_num(roots, nan=1e9) - near), axis=0)
    ## picked a nan value very large so it gets skipped if the other is good

    return roots[pick, np.arange(roots.shape[1])]




def astigmatism_from_rings(radii, ring_z, theta, entry, orders=range(-10, 11), defocus_range=(-1600, -200)):
    """
    Numbers the rings, converts every ring point to defocus, fits defocus(θ); rank the solutions by how well they predict the ring radii.
    Returns a list of dicts with keys: order of the rings, miss_px (px distance between gauss center and this solve), defocus_nm, astigmatism_nm, axis_deg
    """

    ## use the strongest ring as a reference
    ref = np.argmax(ring_z)
    sols = {}

    for n_ref in orders:
        c_ref, _ = fit_sine_robust(defocus_from_ring(radii[ref], n_ref, entry), theta)
        if np.isnan(c_ref).any():
            continue

        ## just take c0+c1cos+c2sin
        first_guess = c_ref[0] + c_ref[1] * np.cos(2 * theta) + c_ref[2] * np.sin(2 * theta)

        ## every ring takes the order w/ defocus agree best with the strongest ring
        ns = tuple(min(orders, key=lambda n: np.nanmedian(np.abs(defocus_from_ring(rad, n, entry) - first_guess))) for rad in radii)
        if ns in sols:
            continue

        ## one defocus curve through all ring points
        defocus = np.concatenate([defocus_from_ring(rad, n, entry) for rad, n in zip(radii, ns)])
        c, kept_points = fit_sine_robust(defocus, np.tile(theta, len(radii)))

        ## defocus range values taken from challenge readme (but as -160 lower bound instead of -150 because some cases on the edge were getting left out); input in A (rather than nm)
        if np.isnan(c).any() or not (defocus_range[0] <= c[0] <= defocus_range[1]):
            continue

        ## how far off (in pixels): where does this defocus curve put each ring, vs. the gauss center measured 
        ## c0+c1cos+c2sin
        defocus_theta = c[0] + c[1] * np.cos(2 * theta) + c[2] * np.sin(2 * theta)
        miss = np.concatenate([rad[np.isfinite(rad)] - ring_radius(defocus_theta[np.isfinite(rad)], n, entry, rad[np.isfinite(rad)]) for rad, n in zip(radii, ns)])

        #defocus_nm = c[0] / 10 -- mean defocus, convert A to nm
        #astigmatism_nm = np.hypot(c[1], c[2]) / 10  -- sqrt of summed coefficient squares gives the astigmatism in nm, convert A to nm
        #axis_deg = np.degrees(0.5 * np.arctan2(c[2], c[1])) % 180 -- angle of astigmatism, convert radians to degrees

        sols[ns] = dict(orders=list(ns), miss_px=np.median(np.abs(np.nan_to_num(miss, nan=20.0))), defocus_nm=c[0] / 10, astigmatism_nm=np.hypot(c[1], c[2]) / 10, axis_deg=np.degrees(0.5 * np.arctan2(c[2], c[1])) % 180)
        
    return sorted(sols.values(), key=lambda s: s["miss_px"])
