"""Helpers for the 3.7 fit: TEM-view's focal spread, a first guess of the STEM scan geometry from the lattice, and the
choice of Cc and dE once only their focal spread is known.

The fits themselves are in pixels.py: each acquisition is fitted by simulation, at the level of single pixels.
"""
import math

import numpy as np
from scipy import optimize

KV = 200.0
MC2 = 510998.95  # eV
STO_A = 3.905
STEM_PX_NOM = 50.0 / 224  # Å, README.json


def focal_spread(Cc_mm, dE_eV, dVV=1e-6, dII=5e-7, kV=KV):
    """TEM-view's focal spread in Å (js/profile.js); dVV and dII are the profile's defaults."""
    E = kV * 1e3
    sE = dE_eV / 2.355 / E
    rel = (1 + E / MC2) / (1 + E / (2 * MC2))
    return Cc_mm * 1e7 * rel * math.sqrt(sE * sE + dVV * dVV + 4 * dII * dII)


# ----------------------------------------------------------------------------------------------- STEM lattice
def _fft_peaks(img, pad=4):
    a = img - img.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    N = a.shape[0] * pad
    F = np.fft.fftshift(np.fft.fft2(a * w, s=(N, N)))
    return np.abs(F), N


def lattice_peaks(img, pad=4, hk_max=4):
    """Measured reciprocal-lattice points (cycles per image pixel) of the square lattice, indexed (h, k) on a
    right-handed basis, with their amplitudes."""
    from scipy import ndimage
    A, N = _fft_peaks(img, pad)
    c = N // 2
    k_exp = STEM_PX_NOM / STO_A  # cycles per pixel for magCal = 1
    yy, xx = np.indices(A.shape)
    kr = np.hypot(yy - c, xx - c) / N
    ring = (kr > 0.85 * k_exp) & (kr < 1.15 * k_exp)
    peaks = (A == ndimage.maximum_filter(A, size=2 * pad + 1)) & ring
    iy, ix = np.nonzero(peaks)
    order = np.argsort(A[iy, ix])[::-1][:4]
    vecs = [np.array([(ix[i] - c) / N, (iy[i] - c) / N]) for i in order]
    ang = [math.atan2(v[1], v[0]) for v in vecs]
    # v1: the peak nearest the +x axis; v2: the one nearest v1 turned by +90 degrees, so the basis is right-handed
    i1 = int(np.argmin([abs(a) for a in ang]))
    v1 = vecs[i1]
    want = ang[i1] + math.pi / 2
    i2 = int(np.argmin([abs((a - want + math.pi) % (2 * math.pi) - math.pi) for a in ang]))
    v2 = vecs[i2]
    pts = []
    for h in range(-hk_max, hk_max + 1):
        for k in range(-hk_max, hk_max + 1):
            if (h, k) == (0, 0) or h * h + k * k > hk_max * hk_max:
                continue
            g = h * v1 + k * v2
            if abs(g[0]) > 0.45 or abs(g[1]) > 0.45:
                continue
            px, py = c + g[0] * N, c + g[1] * N
            ix, iy = int(round(px)), int(round(py))
            if not (3 <= ix < N - 3 and 3 <= iy < N - 3):
                continue
            win = A[iy - 3:iy + 4, ix - 3:ix + 4]
            j = np.unravel_index(np.argmax(win), win.shape)
            jy, jx = iy - 3 + j[0], ix - 3 + j[1]
            if not (1 <= jx < N - 1 and 1 <= jy < N - 1):
                continue
            # refine with a log-parabola through the 3x3 neighbourhood (Gaussian peak)
            L = np.log(A[jy - 1:jy + 2, jx - 1:jx + 2] + 1e-12)
            dx_ = 0.5 * (L[1, 0] - L[1, 2]) / (L[1, 0] - 2 * L[1, 1] + L[1, 2])
            dy_ = 0.5 * (L[0, 1] - L[2, 1]) / (L[0, 1] - 2 * L[1, 1] + L[2, 1])
            if abs(dx_) > 1 or abs(dy_) > 1:
                continue
            kx, ky = (jx + dx_ - c) / N, (jy + dy_ - c) / N
            # noise level around the peak for a signal-to-noise weight
            ring_noise = np.median(A[max(jy - 12, 0):jy + 13, max(jx - 12, 0):jx + 13])
            snr = A[jy, jx] / max(ring_noise, 1e-12)
            if snr < 4:
                continue
            pts.append(dict(h=h, k=k, kx=kx, ky=ky, amp=float(A[jy, jx]), snr=float(snr)))
    return pts


def fit_lattice(img):
    """magCal, scanAspect, scanShear (deg) and the lattice rotation, from the STEM image of SrTiO3 [001].
    TEM-view draws specimen point s at image pixel d with s - c = M (d - c), M = [[1, tan γ], [0, a]], so an image
    reciprocal vector k is related to the specimen's by k = Mᵀ g."""
    pts = lattice_peaks(img)
    H = np.array([[p["h"], p["k"]] for p in pts], float)
    K = np.array([[p["kx"], p["ky"]] for p in pts])
    w = np.sqrt(np.array([min(p["snr"], 200.0) for p in pts]))

    def model(q):
        mag, a, gam, th = q
        L = STO_A / (STEM_PX_NOM * mag)  # specimen lattice constant in specimen pixels
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        G = (H @ R.T) / L  # specimen reciprocal vectors, cycles per specimen pixel
        t = math.tan(math.radians(gam))
        MT = np.array([[1.0, 0.0], [t, a]])
        return G @ MT.T

    def res(q):
        return ((model(q) - K) * w[:, None]).ravel()
    k10 = next((p for p in pts if (p["h"], p["k"]) == (1, 0)), None)
    th0 = math.atan2(k10["ky"], k10["kx"]) if k10 else 0.0
    best = optimize.least_squares(res, [1.0, 1.0, 0.0, th0], x_scale=[0.01, 0.01, 0.5, 0.05])
    J = best.jac
    dof = max(len(best.fun) - 4, 1)
    cov = np.linalg.pinv(J.T @ J) * (best.fun @ best.fun) / dof
    mag, a, gam, th = best.x
    return dict(magCal=float(mag), scanAspect=float(a), scanShear=float(gam), rotation_deg=float(math.degrees(th)),
                sd=dict(magCal=float(math.sqrt(cov[0, 0])), scanAspect=float(math.sqrt(cov[1, 1])),
                        scanShear=float(math.sqrt(cov[2, 2]))), n_peaks=len(pts))


# ----------------------------------------------------------------------------------------------- Cc and dE
def split_focal_spread(D, D_sd, allowed, tol=dict(Cc=0.15, dE=0.08), n=200000, seed=0, on_ridge=True):
    """Only the focal spread D is identifiable. Sample (Cc, dE) uniformly over the allowed box, weight by the
    likelihood of the measured D, and choose the values that maximise the expected challenge score. With
    on_ridge=True the choice is restricted to points that reproduce D exactly, so the profile still makes the
    same images."""
    rng = np.random.default_rng(seed)
    Cc = rng.uniform(*allowed["Cc"], n)
    dE = rng.uniform(*allowed["dE"], n)
    Dm = np.array([focal_spread(c, e) for c, e in zip(Cc, dE)])
    wts = np.exp(-0.5 * ((Dm - D) / D_sd) ** 2)
    wts /= wts.sum()
    keep = wts > 1e-9
    Cc, dE, wts = Cc[keep], dE[keep], wts[keep]

    def exp_score(c, e):
        return float(np.sum(wts * (100 * np.exp(-np.abs(Cc - c) / tol["Cc"]) + 100 * np.exp(-np.abs(dE - e) / tol["dE"])) / 2))
    cands = []
    for e in np.linspace(*allowed["dE"], 181):
        c = D / focal_spread(1.0, e)
        if on_ridge and not (allowed["Cc"][0] <= c <= allowed["Cc"][1]):
            continue
        if on_ridge:
            cands.append((exp_score(c, e), c, e))
    if not on_ridge:
        for c in np.linspace(*allowed["Cc"], 81):
            for e in np.linspace(*allowed["dE"], 46):
                cands.append((exp_score(c, e), c, e))
    s, c, e = max(cands)
    # posterior spread along the ridge, for an honest interval
    q = lambda x: [float(np.interp(p, np.cumsum(wts[np.argsort(x)]), np.sort(x))) for p in (0.16, 0.5, 0.84)]
    return dict(Cc=float(c), dE=float(e), expected_mean_score_of_pair=s, Cc_posterior_16_50_84=q(Cc), dE_posterior_16_50_84=q(dE))


def ridge_expected_scores(D, D_sd, allowed, tol=dict(Cc=0.15, dE=0.08), n=200000, seed=0, points=61):
    """Expected challenge score for Cc and for dE at points along the curve of constant focal spread, with Cc and dE
    uniform over the allowed ranges and the measured D as the only information."""
    rng = np.random.default_rng(seed)
    Cc = rng.uniform(*allowed["Cc"], n)
    dE = rng.uniform(*allowed["dE"], n)
    Dm = np.array([focal_spread(c, e) for c, e in zip(Cc, dE)])
    w = np.exp(-0.5 * ((Dm - D) / max(D_sd, 1e-3)) ** 2)
    w /= w.sum()
    out = []
    for e in np.linspace(*allowed["dE"], points):
        c = D / focal_spread(1.0, e)
        if not (allowed["Cc"][0] <= c <= allowed["Cc"][1]):
            continue
        sc = float(np.sum(w * 100 * np.exp(-np.abs(Cc - c) / tol["Cc"])))
        se = float(np.sum(w * 100 * np.exp(-np.abs(dE - e) / tol["dE"])))
        out.append(dict(dE=float(e), Cc=float(c), score_Cc=sc, score_dE=se))
    return out
