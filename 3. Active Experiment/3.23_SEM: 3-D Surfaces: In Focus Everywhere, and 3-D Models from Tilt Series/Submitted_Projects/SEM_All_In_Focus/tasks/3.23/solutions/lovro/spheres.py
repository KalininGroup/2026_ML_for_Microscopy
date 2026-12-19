"""Tin-ball height model: substrate plane (from depth-from-focus) + full spheres resting on it, found in the
all-in-focus image (segmentation -> distance-transform peaks = inscribed disks)."""
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.feature import peak_local_max
from dff import focus_measure, depth

def fuse(stack, win=15):
    F = np.array([focus_measure(f, 1.0, win) for f in stack])
    k = ndi.median_filter(np.argmax(F, 0), 9)
    return np.take_along_axis(stack.astype(np.float32), k[None], 0)[0], k

def segment(img, sigma=1.5, thr=None, min_area=4):
    g = ndi.gaussian_filter(img.astype(np.float32), sigma)
    t = threshold_otsu(g) if thr is None else thr
    m = g > t
    m = ndi.binary_opening(m, iterations=1)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    m = np.isin(lab, 1 + np.nonzero(sizes >= min_area)[0])
    return m, t

def circle_fit(y, x):
    """Algebraic (Kasa) circle fit; returns (yc, xc, R, rms residual)."""
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]; b = x * x + y * y
    (xc, yc, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    R = np.sqrt(max(c + xc * xc + yc * yc, 0))
    return yc, xc, R, float(np.sqrt(np.mean((np.hypot(x - xc, y - yc) - R) ** 2)))


RANSAC = True


def edge_balls(mask, min_area=400, border=3):
    """Balls cut by the field edge: the distance transform sees only the visible part. Fit a circle to the visible
    arc (boundary pixels away from the field edge); accept if it is a clean circle."""
    lab, n = ndi.label(mask)
    H, W = mask.shape
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if not (y0 == 0 or x0 == 0 or y1 == H or x1 == W):
            continue
        m = lab[sl] == i + 1
        if m.sum() < min_area:
            continue
        bd = m & ~ndi.binary_erosion(m)
        yy, xx = np.nonzero(bd); yy = yy + y0; xx = xx + x0
        keep = (yy > border) & (xx > border) & (yy < H - 1 - border) & (xx < W - 1 - border)
        if keep.sum() < 30:
            continue
        Y, X = yy[keep].astype(float), xx[keep].astype(float)
        yc, xc, R, rms = circle_fit(Y, X)
        if RANSAC:   # the ball's arc may be merged with neighbours' outlines: consensus circle, then refine
            rng = np.random.default_rng(0); best = None; rmin = ndi.distance_transform_edt(m).max()
            for _ in range(400):
                i3 = rng.choice(len(X), 3, replace=False)
                c3 = circle_fit(Y[i3], X[i3])
                if not np.isfinite(c3[2]) or c3[2] < 0.9 * rmin or c3[2] > 4000:
                    continue
                inl = np.abs(np.hypot(X - c3[1], Y - c3[0]) - c3[2]) < 1.5
                if best is None or inl.sum() > best[0].sum():
                    best = (inl, c3)
            if best is not None and best[0].sum() >= max(40, 0.15 * len(X)):
                yc, xc, R, rms = circle_fit(Y[best[0]], X[best[0]])
                Y, X = Y[best[0]], X[best[0]]
        for _ in range(6):   # attached particles bulge outwards: trim outward outliers, refit
            res = np.hypot(X - xc, Y - yc) - R
            ok = res < max(1.0, 1.5 * np.median(np.abs(res)))
            if ok.sum() < 20: break
            yc, xc, R, rms = circle_fit(Y[ok], X[ok])
        if rms < 1.5 + 0.03 * R:
            # a real ball's visible disk is (almost) all tin: reject circles that cover substrate
            Ri = int(np.ceil(R)); yA, yB = max(0, int(yc) - Ri), min(H, int(yc) + Ri + 1); xA, xB = max(0, int(xc) - Ri), min(W, int(xc) + Ri + 1)
            if yB <= yA or xB <= xA:
                continue
            gy, gx = np.mgrid[yA:yB, xA:xB]
            inside = (gy - yc) ** 2 + (gx - xc) ** 2 <= (R - 2) ** 2
            if inside.sum() and mask[yA:yB, xA:xB][inside].mean() >= 0.93:
                out.append(((int(round(yc)), int(round(xc))), float(R) + 0.5))
    return out


def disks(mask, min_r=1.5):
    eb = edge_balls(mask)
    edt = ndi.distance_transform_edt(mask)
    pk = peak_local_max(edt, min_distance=2, threshold_abs=min_r, labels=ndi.label(mask)[0], exclude_border=False)
    r = edt[pk[:, 0], pk[:, 1]] + 0.5
    o = np.argsort(-r); pk, r = pk[o], r[o]
    keep = sorted(eb, key=lambda d: -d[1])
    for (y, x), rr in zip(pk, r):   # drop peaks inside a larger disk (ridge maxima of the same ball)
        if all((y - Y) ** 2 + (x - X) ** 2 > (0.6 * R) ** 2 for (Y, X), R in keep[:2000] if R > rr):
            keep.append(((y, x), rr))
    return keep

def render(shape, ds, px_um, plane):
    """plane(y,x) -> substrate height (um). Height = plane + max over spheres of R + sqrt(R^2 - r^2)."""
    H = np.zeros(shape, np.float32)
    for (y, x), R in ds:
        Ri = int(np.ceil(R)); y0, y1, x0, x1 = max(0, y - Ri), min(shape[0], y + Ri + 1), max(0, x - Ri), min(shape[1], x + Ri + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (yy - y) ** 2 + (xx - x) ** 2
        cap = np.where(d2 <= R * R, (R + np.sqrt(np.clip(R * R - d2, 0, None))) * px_um, 0)
        H[y0:y1, x0:x1] = np.maximum(H[y0:y1, x0:x1], cap)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return H + plane(yy, xx)
