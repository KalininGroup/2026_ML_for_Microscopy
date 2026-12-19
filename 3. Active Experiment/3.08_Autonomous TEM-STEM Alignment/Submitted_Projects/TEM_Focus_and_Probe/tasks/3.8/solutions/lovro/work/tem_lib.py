"""Joint focus-series CTF fit with the specimen spectrum eliminated per pixel."""
import numpy as np
from scipy.optimize import minimize

LAM = 0.02507942208287545
DX = 200 / 224  # Å/px at fov 20 nm
FOCAL_SPREAD = 28.647605504894656
CONV = 0.08e-3


def cs_from_scherzer(df_nm):
    # TEM-view scherzerDefocus: -1.2 sqrt(Cs lam)  ->  Cs = (df/1.2)^2 / lam  (Å)
    return (df_nm * 10 / 1.2) ** 2 / LAM


def spectrum(img):
    n = img.shape[0]
    w = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    a = (img - img.mean()) * w
    return np.abs(np.fft.fft2(a)) ** 2


def kgrid(n, dx=DX):
    k = np.fft.fftfreq(n, dx)
    KX, KY = np.meshgrid(k, k)
    return KX, KY


def transfer2(KX, KY, df, Cs, a1x, a1y, psi=0.0):
    """sin^2 chi * spatial-coherence envelope^2 (temporal envelope common to all images)."""
    k2 = KX ** 2 + KY ** 2
    chi = np.pi * LAM * (k2 * df + KX ** 2 * a1x - KY ** 2 * a1x + 2 * KX * KY * a1y) + 0.5 * np.pi * Cs * LAM ** 3 * k2 ** 2
    k = np.sqrt(k2)
    g = df * LAM * k + Cs * LAM ** 3 * k * k2
    Es = np.exp(-((np.pi * CONV / LAM) ** 2) * g * g)
    return (np.sin(chi + psi) * Es) ** 2


def joint_cost(params, Ps, knobs_A, KX, KY, Cs, mask):
    off, a1x, a1y = params[:3]
    psi = params[3] if len(params) > 3 else 0.0
    T = np.array([transfer2(KX[mask], KY[mask], k + off, Cs, a1x, a1y, psi) for k in knobs_A])  # (J, N)
    P = np.array([p[mask] for p in Ps])
    S = (P * T).sum(0) / ((T * T).sum(0) + 1e-6)
    r = P - S * T
    return (r * r).sum() / (P * P).sum()


def fit_series(imgs, knobs_nm, Cs, init, kmin=0.08, kmax=0.5):
    """imgs at defocus knob settings knobs_nm (A1 knob unchanged between them). Returns (offset_nm, a1x_nm, a1y_nm)
    where true defocus = knob + offset and the true two-fold astigmatism vector is (a1x, a1y) (nm, 2θ convention)."""
    n = imgs[0].shape[0]
    KX, KY = kgrid(n)
    k = np.hypot(KX, KY)
    mask = (k > kmin) & (k < kmax) & (KY >= 0)
    Ps = [spectrum(i) for i in imgs]
    Ps = [p / np.median(p[mask]) for p in Ps]
    kA = [kk * 10 for kk in knobs_nm]
    x0 = np.r_[np.array(init[:3]) * 10, init[3] if len(init) > 3 else []]
    f = lambda x: joint_cost(x, Ps, kA, KX, KY, Cs, mask)
    best = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=0.01, fatol=1e-12, maxiter=2000))
    x = best.x.copy(); x[:3] /= 10
    return x, best.fun


def chi_and_env(KX, KY, df, Cs, a1x, a1y):
    k2 = KX ** 2 + KY ** 2
    chi = np.pi * LAM * (k2 * df + KX ** 2 * a1x - KY ** 2 * a1x + 2 * KX * KY * a1y) + 0.5 * np.pi * Cs * LAM ** 3 * k2 ** 2
    k = np.sqrt(k2)
    g = df * LAM * k + Cs * LAM ** 3 * k * k2
    return chi, np.exp(-2 * ((np.pi * CONV / LAM) ** 2) * g * g)


def general_cost(params, P, KX, KY, kA, Cs):
    """per pixel: P_j = a + E_j (b cos 2chi_j + c sin 2chi_j); a, b, c solved per pixel. P (J, N)."""
    off, a1x, a1y = params
    J, N = P.shape
    B = np.empty((J, N, 3))
    for j, k in enumerate(kA):
        chi, E = chi_and_env(KX, KY, k + off, Cs, a1x, a1y)
        B[j, :, 0] = 1; B[j, :, 1] = E * np.cos(2 * chi); B[j, :, 2] = E * np.sin(2 * chi)
    BtB = np.einsum("jni,jnk->nik", B, B) + 1e-9 * np.eye(3)
    Btp = np.einsum("jni,jn->ni", B, P)
    coef = np.linalg.solve(BtB, Btp[..., None])[..., 0]
    r = P - np.einsum("jni,ni->jn", B, coef)
    return (r * r).sum() / ((P - P.mean(0)) ** 2).sum()


def fit_series_general(imgs, knobs_nm, Cs, init, kmin=0.06, kmax=0.5):
    n = imgs[0].shape[0]
    KX, KY = kgrid(n)
    k = np.hypot(KX, KY)
    mask = (k > kmin) & (k < kmax) & (KY >= 0)
    P = np.array([spectrum(i)[mask] for i in imgs])
    P /= np.median(P)
    kA = [kk * 10 for kk in knobs_nm]
    f = lambda x: general_cost(x, P, KX[mask], KY[mask], kA, Cs)
    best = minimize(f, np.array(init) * 10, method="Nelder-Mead", options=dict(xatol=0.01, fatol=1e-12, maxiter=2000))
    return best.x / 10, best.fun
