"""Physical Thon-ring CTF fitter: whitened power spectrum correlated with -cos(2*chi), global grid + local refine.
defocus_nm negative = underfocus. Astigmatism convention (CFAC, AOFF) is calibrated on simulator truth.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

CFAC = 1.0  # df_eff(phi) = df + CFAC*A*cos(2(phi - alpha - AOFF))
AOFF = 0.0


def wavelength_A(kV):
    return 12.2643 / np.sqrt(kV * 1e3 * (1 + 0.97845e-6 * kV * 1e3))


HP_DEFAULT = dict(kmin=0.035, kmax=0.62, clip_hi=3.0, bgsig=2.5, A_bias=0.0, wk=0.0)
HP = dict(HP_DEFAULT)


def whiten(img, pixA):
    kmin, kmax = HP["kmin"], HP["kmax"]
    n = img.shape[0]
    x = img.astype(np.float64)
    x = (x - x.mean())
    w = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    ps = np.abs(np.fft.fftshift(np.fft.fft2(x * w))) ** 2
    ky, kx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(n, pixA)), np.fft.fftshift(np.fft.fftfreq(n, pixA)), indexing="ij")
    k = np.hypot(kx, ky)
    # radial mean background (log-domain robust): bin by radius
    dk = 1.0 / (n * pixA)
    b = (k / dk).astype(int)
    nb = b.max() + 1
    cnt = np.bincount(b.ravel(), minlength=nb)
    mean = np.bincount(b.ravel(), ps.ravel(), minlength=nb) / np.maximum(cnt, 1)
    mean = gaussian_filter1d(mean, HP["bgsig"])
    r = ps / (mean[b] + 1e-30) - 1.0
    r = np.clip(r, -1.5, HP["clip_hi"])  # tame Bragg spots
    m = (k > kmin) & (k < kmax) & (ky >= 0) & ~((ky == 0) & (kx < 0))
    return kx[m], ky[m], r[m]


def chi(kx, ky, df, A, alpha, lam, Cs_A):
    cfac, aoff = CFAC, AOFF
    k2 = kx ** 2 + ky ** 2
    phi = np.arctan2(ky, kx)
    d = df * 10.0 + cfac * A * 10.0 * np.cos(2 * (phi - np.deg2rad(alpha + aoff)))
    return np.pi * lam * k2 * (0.5 * Cs_A * lam ** 2 * k2 + d)


def ncc(kx, ky, r, p, lam, Cs_A, om):
    df, A, al = p
    model = -np.cos(2 * chi(kx, ky, df, A, al, lam, Cs_A) + om)
    w = (kx ** 2 + ky ** 2) ** (HP["wk"] / 2) if HP["wk"] else 1.0
    return float((w * r * model).sum() / (np.sqrt((w * model ** 2).sum()) * np.sqrt((w * r ** 2).sum()) + 1e-30))


def fit(img, pixA, kV=200, Cs_mm=1.2, om=-0.2, return_all=False):
    lam, Cs_A = wavelength_A(kV), Cs_mm * 1e7
    kx, ky, r = whiten(img, pixA)
    # subsample for grid
    idx = np.random.default_rng(0).choice(len(r), min(len(r), 5000), replace=False)
    gx, gy, gr = kx[idx], ky[idx], r[idx]
    best = []
    for df in np.arange(-220, 5, 2.0):
        for A in np.arange(0, 48, 6.0):
            for al in np.arange(0, 180, 15.0):
                best.append((ncc(gx, gy, gr, (df, A, al), lam, Cs_A, om), df, A, al))
    best.sort(reverse=True)
    cands = []
    for s, df, A, al in best[:12]:
        res = minimize(lambda p: -ncc(kx, ky, r, p, lam, Cs_A, om), (df, A, al), method="Nelder-Mead",
                       options=dict(xatol=0.05, fatol=1e-6, initial_simplex=[(df, A, al), (df + 3, A, al), (df, A + 3, al), (df, A, al + 10)]))
        cands.append((-res.fun, *res.x))
    cands.sort(reverse=True)
    s, df, A, al = cands[0]
    A = A - HP["A_bias"]
    if A < 0:
        A, al = -A, al + 90
    out = dict(defocus_nm=float(df), astigmatism_nm=float(A), astigmatism_deg=float(al % 180), score=float(s))
    return (out, cands) if return_all else out
