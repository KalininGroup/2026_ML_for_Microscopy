# fine stage after Lupini et al. 2010: local CTF of Ronchigram segments.
# at a large defocus each segment is an in-line hologram of the film, seen through the local Hessian H of the
# aberration function W (Angstrom per rad^2). its power spectrum carries Thon rings sin^2(pi lam u^T H^-1 u),
# u the detector spatial frequency in 1/rad. ring positions give H absolutely, with no specimen scale, so
# H - D*I at every segment is a linear problem in the coefficients.
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter
from measure import pix2th, W
from sawada import hess

LAM = 0.025079
PX = 2 * 45 * 1.08e-3 / W


def flat_spec(a):
    # power spectrum with the smooth background divided out, minus 1: oscillates around 0
    a = a - a.mean()
    n = a.shape[0]
    P = np.abs(np.fft.fft2(a * np.outer(np.hanning(n), np.hanning(n))))**2
    P = np.fft.fftshift(P)
    lp = np.log(P + P.mean() * 1e-8)
    bg = gaussian_filter(lp, 3)
    return np.fft.fftshift(np.exp(lp - bg) - 1)


def fit_seg(a, D, umin, umax):
    # best H for one segment, starting from D*I. D in Angstrom (sign known)
    n = a.shape[0]
    S = flat_spec(a)
    f = np.fft.fftfreq(n, PX)
    ux, uy = np.meshgrid(f, f)
    U = np.hypot(ux, uy)
    m = (U > umin) & (U < umax)
    ux, uy, S = ux[m], uy[m], S[m]
    S = S / (S.std() + 1e-12)
    def neg(p):
        # p = relative change of M = H^-1 from I/D: M = (I + [[p0, p1], [p1, p2]]) / D
        q = (ux**2 * (1 + p[0]) + 2 * ux * uy * p[1] + uy**2 * (1 + p[2])) / D
        return np.mean(S * np.cos(2 * np.pi * LAM * q))   # rings: S high where cos is -1
    best = None
    # a coarse start over the isotropic part, rings can be off by a lot early on
    for p0 in np.linspace(-0.1, 0.1, 9):
        v = neg([p0, 0, p0])
        if best is None or v < best[0]:
            best = (v, p0)
    r = minimize(neg, [best[1], 0, best[1]], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 600})
    p = r.x
    M = np.array([[1 + p[0], p[1]], [p[1], 1 + p[2]]]) / D
    return np.linalg.inv(M), -r.fun


def local_H(im, D, half=32, step=16, rmax=0.85, ap_mrad=45, umin=None, umax=1250):
    umin = np.sqrt(0.6 * abs(D) / LAM) if umin is None else umin   # just inside the first ring
    th, H, q = [], [], []
    for j in range(half, W - half, step):
        for i in range(half, W - half, step):
            tx, ty = pix2th(i, ap_mrad), pix2th(j, ap_mrad)
            if np.hypot(tx, ty) > rmax * ap_mrad * 1e-3:
                continue
            h, qual = fit_seg(im[j - half:j + half, i - half:i + half].astype(float), D, umin, umax)
            th.append((tx, ty)); H.append((h[0, 0], h[0, 1], h[1, 1])); q.append(qual)
    return np.array(th), np.array(H), np.array(q)


def fit(images, terms=None, **kw):
    # images: {D in Angstrom: Ronchigram at knob C1 + D}. returns coefficients (Angstrom) of the residual
    terms = list(range(10)) if terms is None else terms
    A, b = [], []
    for D, im in images.items():
        th, H, q = local_H(im, D, **kw)
        Hk = hess(th[:, 0], th[:, 1])[:, :, terms]
        A.append(np.concatenate([Hk[0], Hk[1], Hk[2]]))
        b.append(np.concatenate([H[:, 0] - D, H[:, 1], H[:, 2] - D]))
    A, b = np.concatenate(A), np.concatenate(b)
    u = np.ones(len(b))
    for _ in range(6):
        p, *_ = np.linalg.lstsq(A * u[:, None], b * u, rcond=None)
        r = np.abs(A @ p - b)
        sc = 1.4826 * np.median(r) + 1e-12
        u = np.sqrt(np.minimum(1, 2 * sc / (r + 1e-12)))
    c = np.zeros(10)
    c[terms] = p
    return c


TU = np.array([7, 7, 7, 116, 116, 348, 348, 15500, 15500, 15500])   # one pi/4 at 30 mrad, Angstrom


def segments(im, D, half=32, step=16, rmax=0.85, ap_mrad=45, umax=1250):
    umin = np.sqrt(0.6 * abs(D) / LAM)
    f = np.fft.fftfreq(2 * half, PX)
    ux, uy = np.meshgrid(f, f)
    U = np.hypot(ux, uy)
    m = (U > umin) & (U < umax)
    out = []
    for j in range(half, W - half, step):
        for i in range(half, W - half, step):
            tx, ty = pix2th(i, ap_mrad), pix2th(j, ap_mrad)
            if np.hypot(tx, ty) > rmax * ap_mrad * 1e-3:
                continue
            S = flat_spec(im[j - half:j + half, i - half:i + half].astype(float))[m]
            out.append((tx, ty, S / (S.std() + 1e-12)))
    th = np.array([(o[0], o[1]) for o in out])
    return th, np.array([o[2] for o in out]), ux[m], uy[m]


def fit_global(images, c0=None, terms=None, **kw):
    # all segments of all images at once: maximize sum S * -cos(2 pi lam u^T H^-1 u) over the coefficients
    terms = list(range(10)) if terms is None else terms
    c0 = np.zeros(10) if c0 is None else c0
    data = []
    for D, im in images.items():
        th, S, ux, uy = segments(im, D, **kw)
        data.append((D, S, ux, uy, hess(th[:, 0], th[:, 1])))
    def cost(x):
        c = c0.copy()
        c[terms] += x * TU[terms]
        tot = 0
        for D, S, ux, uy, Hk in data:
            h = Hk @ c        # (3, nseg)
            a, b, d = h[0] + D, h[1], h[2] + D
            det = a * d - b**2
            q = (np.outer(d, ux**2) - 2 * np.outer(b, ux * uy) + np.outer(a, uy**2)) / det[:, None]
            tot += np.mean(S * np.cos(2 * np.pi * LAM * q))
        return tot / len(data)
    r = minimize(cost, np.zeros(len(terms)), method="Powell", options={"xtol": 0.01, "ftol": 1e-7, "maxfev": 4000})
    c = c0.copy()
    c[terms] += r.x * TU[terms]
    return c, -r.fun
