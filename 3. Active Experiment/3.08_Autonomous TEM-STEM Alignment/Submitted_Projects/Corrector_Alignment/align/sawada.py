# fine stage after Sawada et al. 2008: local magnification from the autocorrelation of Ronchigram segments.
# geometric optics: detector angle th sees specimen point x = grad W(th), so near th the shadow image is the
# specimen stretched by the Hessian H(th) of W. for a specimen with isotropic correlation length s the
# segment autocorrelation peak is exp(-r^T H H r / 2s^2). fit Q = H H / s^2 per segment, take the square root,
# and H/s is linear in the coefficients. the unknown s cancels with two images at known defoci +D and -D.
import numpy as np
from scipy.linalg import sqrtm
from measure import pix2th, W

PX = 2 * 45 * 1.08e-3 / W   # rad per detector pixel


def hess(tx, ty):
    # second derivatives of each basis function (same order as measure.NAMES): (3, n, 10) for xx, xy, yy
    hxx = [1 + 0 * tx, 1 + 0 * tx, 0 * tx, 6 * tx, 2 * ty, 2 * tx, 2 * ty, 3 * tx**2 + ty**2,
           3 * tx**2 - 3 * ty**2, 6 * tx * ty]
    hxy = [0 * tx, 0 * tx, 1 + 0 * tx, 2 * ty, 2 * tx, -2 * ty, 2 * tx, 2 * tx * ty,
           -6 * tx * ty, 3 * tx**2 - 3 * ty**2]
    hyy = [1 + 0 * tx, -1 + 0 * tx, 0 * tx, 2 * tx, 6 * ty, -2 * tx, -2 * ty, tx**2 + 3 * ty**2,
           3 * ty**2 - 3 * tx**2, -6 * tx * ty]
    return np.stack([np.stack(hxx, -1), np.stack(hxy, -1), np.stack(hyy, -1)])


def seg_Q(a, rfit=4):
    # autocorrelation of one segment, quadratic fit to log of the peak (r=0 left out, it carries the noise)
    a = a - a.mean()
    n = a.shape[0]
    win = np.outer(np.hanning(n), np.hanning(n))
    F = np.fft.fft2(a * win)
    ac = np.fft.fftshift(np.fft.ifft2(np.abs(F)**2).real)
    c = n // 2
    y, x = np.mgrid[-rfit:rfit + 1, -rfit:rfit + 1]
    m = (x**2 + y**2 <= rfit**2) & ((x != 0) | (y != 0))
    v = ac[c + y[m], c + x[m]] / ac[c, c]
    ok = v > 0.05
    if ok.sum() < 8:
        return None
    xx, yy = x[m][ok], y[m][ok]
    A = np.stack([np.ones(ok.sum()), -0.5 * xx**2, -xx * yy, -0.5 * yy**2], 1)
    p, *_ = np.linalg.lstsq(A, np.log(v[ok]), rcond=None)
    Q = np.array([[p[1], p[2]], [p[2], p[3]]])
    if np.linalg.eigvalsh(Q).min() <= 0:
        return None
    return Q


def local_H(im, half=24, step=12, rmax=0.85, ap_mrad=45):
    # H/s in rad^-1 (scaled by 1/s) at segment centers. returns th (n,2) and G (n,3) = xx, xy, yy
    th, G = [], []
    for j in range(half, W - half, step):
        for i in range(half, W - half, step):
            tx, ty = pix2th(i, ap_mrad), pix2th(j, ap_mrad)
            if np.hypot(tx, ty) > rmax * ap_mrad * 1e-3:
                continue
            Q = seg_Q(im[j - half:j + half, i - half:i + half].astype(float))
            if Q is None:
                continue
            h = sqrtm(Q).real / PX
            th.append((tx, ty))
            G.append((h[0, 0], h[0, 1], h[1, 1]))
    return np.array(th), np.array(G)


def fit_pair(imp, imm, D, terms=None, half=24, step=12):
    # imp at C1 + D, imm at C1 - D (D in Angstrom). returns the coefficient vector (Angstrom) of what's left
    # with D taken out, and the per-segment residuals. at -D the Hessian is negative definite: flip the sign.
    terms = list(range(10)) if terms is None else terms
    t1, G1 = local_H(imp, half, step)
    t2, G2 = local_H(imm, half, step)
    G2 = -G2
    H1 = hess(t1[:, 0], t1[:, 1])[:, :, terms]
    H2 = hess(t2[:, 0], t2[:, 1])[:, :, terms]
    # unknowns: b = c/s for the terms, and u = 1/s. model G = H b + u D on the diagonal
    def rows(H, G, sgn):
        n = len(G)
        A = np.concatenate([H[0], H[1], H[2]])
        dcol = np.concatenate([np.ones(n), np.zeros(n), np.ones(n)]) * sgn * D
        return np.concatenate([A, dcol[:, None]], 1), np.concatenate([G[:, 0], G[:, 1], G[:, 2]])
    A1, b1 = rows(H1, G1, 1)
    A2, b2 = rows(H2, G2, -1)
    A = np.concatenate([A1, A2])
    b = np.concatenate([b1, b2])
    # Huber reweighting like measure.fit_robust
    u = np.ones(len(b))
    for _ in range(6):
        p, *_ = np.linalg.lstsq(A * u[:, None], b * u, rcond=None)
        r = np.abs(A @ p - b)
        sc = 1.4826 * np.median(r) + 1e-12
        u = np.sqrt(np.minimum(1, 2 * sc / (r + 1e-12)))
    c = np.zeros(10)
    c[terms] = p[:-1] / p[-1]
    return c, 1 / p[-1]
