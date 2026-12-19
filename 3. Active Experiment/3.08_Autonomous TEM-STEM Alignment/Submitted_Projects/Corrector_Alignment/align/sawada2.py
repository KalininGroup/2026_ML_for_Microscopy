# Sawada segments matched by specimen footprint. a segment at th1 in the image at defocus D1 and one at
# th2 = th1*D1/D2 in the image at D2 look at the same patch of specimen (x = D*th), if the window scales by
# |D1/D2|. the patch's own texture T is then shared: Q = H T H in both, and to first order
#   (logm Q2 - logm Q1)/2 - log|D2/D1| I = Hres(th2)/D2 - Hres(th1)/D1
# which is linear in the coefficients and has no specimen term. +D/-D pairs only see even terms (C1, A1, C3, A3);
# same-sign pairs at different |D| also see B2 and A2.
import numpy as np
from measure import pix2th, W
from sawada import hess

H0, R0, DREF = 24, 4, 600   # window half size and fit radius in px at 60 nm


def logQ(im, i, j, half, rfit):
    a = im[j - half:j + half, i - half:i + half].astype(float)
    a = a - a.mean()
    n = a.shape[0]
    win = np.outer(np.hanning(n), np.hanning(n))
    ac = np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(a * win))**2).real)
    c = n // 2
    R = int(np.ceil(rfit))
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    m = (x**2 + y**2 <= rfit**2) & ((x != 0) | (y != 0))
    v = ac[c + y[m], c + x[m]] / ac[c, c]
    ok = v > 0.05
    if ok.sum() < 8:
        return None
    xx, yy = x[m][ok], y[m][ok]
    A = np.stack([np.ones(ok.sum()), -0.5 * xx**2, -xx * yy, -0.5 * yy**2], 1)
    p, *_ = np.linalg.lstsq(A, np.log(v[ok]), rcond=None)
    w, V = np.linalg.eigh(np.array([[p[1], p[2]], [p[2], p[3]]]))
    if w.min() <= 0:
        return None
    return V @ np.diag(np.log(w)) @ V.T


def pair_rows(ima, Da, imb, Db, step=8, rmax=0.85, ap_mrad=45):
    # grid on the image with the smaller |D| (bigger angles for the same specimen patch)
    if abs(Da) > abs(Db):
        ima, Da, imb, Db = imb, Db, ima, Da
    ha, hb = H0 * DREF / abs(Da), H0 * DREF / abs(Db)
    ra, rb = R0 * DREF / abs(Da), R0 * DREF / abs(Db)
    ha, hb = int(round(ha)), int(round(hb))
    rows, rhs = [], []
    for j in range(ha, W - ha, step):
        for i in range(ha, W - ha, step):
            ta = np.array([pix2th(i, ap_mrad), pix2th(j, ap_mrad)])
            if np.hypot(*ta) > rmax * ap_mrad * 1e-3:
                continue
            tb = ta * Da / Db
            # back to pixels in image b
            ib = int(round((tb[0] / (ap_mrad * 1.08e-3) + 1) * W / 2 - 0.5))
            jb = int(round((tb[1] / (ap_mrad * 1.08e-3) + 1) * W / 2 - 0.5))
            if min(ib, jb) < hb or max(ib, jb) > W - hb:
                continue
            La, Lb = logQ(ima, i, j, ha, ra), logQ(imb, ib, jb, hb, rb)
            if La is None or Lb is None:
                continue
            L = (Lb - La) / 2 - np.log(abs(Db / Da)) * np.eye(2)
            tb = np.array([pix2th(ib, ap_mrad), pix2th(jb, ap_mrad)])
            Hb = hess(np.array([tb[0]]), np.array([tb[1]]))[:, 0, :] / Db
            Ha = hess(np.array([ta[0]]), np.array([ta[1]]))[:, 0, :] / Da
            rows.append(Hb - Ha)
            rhs.append((L[0, 0], L[0, 1], L[1, 1]))
    return np.concatenate(rows), np.concatenate(rhs)


def fit(images, terms=None, step=8):
    # images: {D in Angstrom: Ronchigram at knob C1 + D}. every pair of images contributes
    terms = list(range(10)) if terms is None else terms
    Ds = list(images)
    A, b = [], []
    for x in range(len(Ds)):
        for y in range(x + 1, len(Ds)):
            a_, b_ = pair_rows(images[Ds[x]], Ds[x], images[Ds[y]], Ds[y], step)
            A.append(a_[:, terms])
            b.append(b_)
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
