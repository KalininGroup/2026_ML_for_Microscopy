# aberrations from two Ronchigrams that differ by a known defocus step.
# geometric optics: detector angle th sees specimen point x = grad W(th). after the defocus step
# (W -> W + d*t2/2) the same specimen point shows up at th2:  grad W(th) = grad W(th2) + d*th2.
# W is linear in the coefficients, so the matched points give a linear least-squares problem.
import numpy as np
from skimage.registration import phase_cross_correlation

NAMES = ["C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y", "C3", "A3x", "A3y"]
W = 256


def grad(tx, ty):
    # d/dthx and d/dthy of each basis function, shape (2, n, 10). coefficients in Angstrom
    t2 = tx**2 + ty**2
    gx = [tx, tx, ty, 3 * tx**2 + ty**2, 2 * tx * ty, tx**2 - ty**2, 2 * tx * ty, t2 * tx,
          tx**3 - 3 * tx * ty**2, 3 * tx**2 * ty - ty**3]
    gy = [ty, -ty, tx, 2 * tx * ty, tx**2 + 3 * ty**2, -2 * tx * ty, tx**2 - ty**2, t2 * ty,
          ty**3 - 3 * tx**2 * ty, tx**3 - 3 * tx * ty**2]
    return np.stack([np.stack(gx, -1), np.stack(gy, -1)])


def to_vec(ab):
    # knob-unit dict (magnitude, angle) -> cartesian coefficients in Angstrom
    d = np.pi / 180
    return np.array([ab["C1"] * 10,
                     ab["A1"] * 10 * np.cos(2 * ab["A1a"] * d), ab["A1"] * 10 * np.sin(2 * ab["A1a"] * d),
                     ab["B2"] * 10 * np.cos(ab["B2a"] * d), ab["B2"] * 10 * np.sin(ab["B2a"] * d),
                     ab["A2"] * 10 * np.cos(3 * ab["A2a"] * d), ab["A2"] * 10 * np.sin(3 * ab["A2a"] * d),
                     ab["C3"] * 1e4,
                     ab["A3"] * 1e4 * np.cos(4 * ab["A3a"] * d), ab["A3"] * 1e4 * np.sin(4 * ab["A3a"] * d)])


def to_ab(c):
    p = lambda x, y, n: (float(np.hypot(x, y)), float(np.degrees(np.arctan2(y, x)) / n % (360 / n)))
    A1, A1a = p(c[1], c[2], 2)
    B2, B2a = p(c[3], c[4], 1)
    A2, A2a = p(c[5], c[6], 3)
    A3, A3a = p(c[8], c[9], 4)
    return {"C1": c[0] / 10, "A1": A1 / 10, "A1a": A1a, "B2": B2 / 10, "B2a": B2a, "A2": A2 / 10, "A2a": A2a,
            "C3": c[7] / 1e4, "A3": A3 / 1e4, "A3a": A3a}


def pix2th(i, ap_mrad=45):
    return ((i + 0.5) / W * 2 - 1) * ap_mrad * 1.08e-3


def match(im1, im2, ap_mrad=45, step=12, half=16, rmax=0.85, up=10):
    # local shifts on a grid. returns th1 (n,2) and th2 (n,2) in rad, plus a quality weight
    px = 2 * ap_mrad * 1.08e-3 / W
    out = []
    for j in range(half, W - half, step):
        for i in range(half, W - half, step):
            tx, ty = pix2th(i, ap_mrad), pix2th(j, ap_mrad)
            if np.hypot(tx, ty) > rmax * ap_mrad * 1e-3:
                continue
            a = im1[j - half:j + half, i - half:i + half]
            b = im2[j - half:j + half, i - half:i + half]
            if a.std() < 1e-6 or b.std() < 1e-6:
                continue
            sh, err, _ = phase_cross_correlation(a, b, upsample_factor=up, normalization=None)
            # sh is how far to move b to line it up with a: the feature at (i,j) in im1 sits at (i,j)-sh in im2
            out.append((tx, ty, tx - sh[1] * px, ty - sh[0] * px, 1 - err))
    o = np.array(out)
    return o[:, :2], o[:, 2:4], o[:, 4]


def fit(th1, th2, d, w=None, sign=1):
    # (grad W(th1) - grad W(th2)) c = d * th2, both components stacked. d in Angstrom
    G = grad(th1[:, 0], th1[:, 1]) - grad(th2[:, 0], th2[:, 1])
    A = np.concatenate([G[0], G[1]])
    b = sign * d * np.concatenate([th2[:, 0], th2[:, 1]])
    if w is not None:
        ww = np.concatenate([w, w])
        A, b = A * ww[:, None], b * ww
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return c


def fit_robust(th1, th2, d, w=None, k=2.0, iters=8):
    # same least squares, reweighted (Huber) so badly matched patches stop pulling the fit
    G = grad(th1[:, 0], th1[:, 1]) - grad(th2[:, 0], th2[:, 1])
    A = np.concatenate([G[0], G[1]])
    b = d * np.concatenate([th2[:, 0], th2[:, 1]])
    n = len(th1)
    w0 = np.ones(n) if w is None else np.clip(w, 0, None)
    u = np.ones(n)
    for _ in range(iters):
        ww = np.sqrt(np.concatenate([w0 * u, w0 * u]))
        c, *_ = np.linalg.lstsq(A * ww[:, None], b * ww, rcond=None)
        r = A @ c - b
        rp = np.hypot(r[:n], r[n:])
        s = 1.4826 * np.median(rp) + 1e-12
        u = np.minimum(1, k * s / (rp + 1e-12))
    return c, u
