"""Two CPU baselines with independent initializations, both on a reference grid."""
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

RADIUS = 20
SEARCH = 40
TOL = 1e-3
MAX_ITER = 60
PAD = 6  # four for Gaussian filtering and two for interpolation
MIN_ZNCC = .75
MAX_FB = .5
NEIGHBOR_TOL = 3.0
SIDE = 2*RADIUS + 1


def support(roi, margin):
    # Square support, including the original frame border.
    k = 2*margin+1
    return cv.erode(roi, np.ones((k, k), np.uint8),
                    borderType=cv.BORDER_CONSTANT, borderValue=0).astype(bool)


def grid(roi, step):
    y, x = np.mgrid[RADIUS+PAD:roi.shape[0]:step, RADIUS+PAD:roi.shape[1]:step]
    keep = support(roi, RADIUS+PAD)[y, x]
    return np.column_stack((x[keep], y[keep])).astype(np.float32)


def inside(mask, xy):
    x, y = np.rint(np.nan_to_num(xy)).astype(np.int64).T
    h, w = mask.shape
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ok[ok] = mask[y[ok], x[ok]]
    return ok


def tracking_image(im, roi):
    # Suppress the footer and marker at coarse pyramid levels too.
    a = im.copy()
    a[roi == 0] = round(cv.mean(im, mask=roi)[0])
    return cv.GaussianBlur(a, (9, 9), 1.5)


def lk(ref, target, roi0, roi1, p):
    a, b = tracking_image(ref, roi0), tracking_image(target, roi1)
    opts = dict(winSize=(SIDE, SIDE), maxLevel=4, criteria=(3, 30, .001))
    q, status, _ = cv.calcOpticalFlowPyrLK(a, b, p, None, **opts)
    back, reverse, _ = cv.calcOpticalFlowPyrLK(b, a, q, None, **opts)
    fb = np.linalg.norm(back-p, axis=1)
    matched = status.ravel().astype(bool) & reverse.ravel().astype(bool)
    covered = inside(support(roi1, RADIUS+PAD), q)
    valid = matched & covered & (fb <= MAX_FB)
    return dict(lk_uv=np.where(valid[:, None], q-p, np.nan),
                lk_valid=valid, lk_fb=fb, lk_supported=covered, lk_tracked=matched)


def integer_search(ref, target, centers, p):
    """Integer ZNCC search around each reference point, no LK or temporal prior."""
    h, w = target.shape
    seeds = np.zeros_like(p)
    scores = np.full(len(p), -np.inf, np.float32)
    r = RADIUS
    for i, (x, y) in enumerate(p.astype(int)):
        x0, x1 = max(r, x-SEARCH), min(w-r, x+SEARCH+1)
        y0, y1 = max(r, y-SEARCH), min(h-r, y+SEARCH+1)
        ok = centers[y0:y1, x0:x1]
        if not ok.any():
            continue
        template = ref[y-r:y+r+1, x-r:x+r+1]
        area = target[y0-r:y1+r, x0-r:x1+r]
        corr = cv.matchTemplate(area, template, cv.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv.minMaxLoc(corr)
        if not ok[dy, dx]:
            continue
        scores[i] = score
        seeds[i] = (x0 + dx - x, y0 + dy - y)
    return seeds, scores


def normalized(values):
    z = values-values.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return z/np.maximum(norm, 1e-10), norm


def refine(p, seeds, initial, ref, gx, gy, coeff, margin):
    """Inverse-compositional Gauss–Newton for six affine parameters and ZNSSD.

    The two translations are in pixels. Linear increments use subset radius as
    length scale. The template Jacobian includes the normalization derivative.
    """
    r = RADIUS
    v, u = np.mgrid[-r:r+1, -r:r+1].reshape(2, -1)
    x, y = p.astype(int).T
    ix, iy = x[:, None]+u, y[:, None]+v
    f, fn = normalized(ref[iy, ix])
    a, b = gx[iy, ix], gy[iy, ix]
    basis = np.stack((np.ones_like(u), u/r, v/r)).astype('f')
    jac = np.concatenate((a[:, None]*basis, b[:, None]*basis), axis=1)
    jac -= jac.mean(axis=2, keepdims=True)
    jac -= np.einsum('bik,bk->bi', jac, f)[:, :, None]*f[:, None]
    jac /= np.maximum(fn[:, None], 1e-10)
    hess = jac @ jac.transpose(0, 2, 1)
    eig = np.linalg.eigvalsh(hess)
    conditioned = (fn[:, 0] > 1e-5) & (eig[:, 0] > 1e-6*eig[:, -1])
    hess[~conditioned] = np.eye(6)
    pinv = np.linalg.inv(hess) @ jac
    offsets = np.stack((u, v)).astype('f')
    A = np.tile(np.eye(2), (len(p), 1, 1))
    t = seeds.astype(float)
    zncc = np.full(len(p), np.nan, 'f')
    update = np.full(len(p), np.nan, 'f')
    iterations = np.zeros(len(p), np.int16)
    supported = np.isfinite(initial)
    converged = np.zeros(len(p), bool)
    ids = np.where(conditioned & supported)[0]
    for k in range(MAX_ITER):
        if not len(ids):
            break
        # The largest axis extent bounds the entire warped patch, including
        # cubic interpolation and the rounding of the central coordinate.
        center = p[ids]+t[ids]
        reach = r*np.abs(A[ids]).sum(axis=2).max(axis=1)
        cx, cy = np.rint(center).astype(int).T
        fits = (cx>=0)&(cx<margin.shape[1])&(cy>=0)&(cy<margin.shape[0])
        fits[fits] = margin[cy[fits], cx[fits]] > reach[fits]+PAD
        supported[ids[~fits]] = False
        ids = ids[fits]
        if not len(ids):
            break
        loc = (A[ids] @ offsets) + center[fits, :, None]
        g = ndi.map_coordinates(coeff, (loc[:, 1], loc[:, 0]), order=3,
                                prefilter=False, output=np.float32)
        g, _ = normalized(g)
        zncc[ids] = np.einsum('bi,bi->b', f[ids], g)
        delta = np.einsum('bij,bj->bi', pinv[ids], g-f[ids]).reshape(-1, 2, 3)
        iterations[ids] = k+1
        update[ids] = np.linalg.norm(delta, axis=(1, 2))
        converged[ids] = update[ids] < TOL
        active = ~converged[ids] & (update[ids] < r)
        ids, delta = ids[active], delta[active]
        if k+1 == MAX_ITER or not len(ids):
            break
        inc = np.eye(2)+delta[:, :, 1:]/r
        safe = np.linalg.det(inc) > .25
        ids, delta = ids[safe], delta[safe]
        A[ids] = A[ids] @ np.linalg.inv(inc[safe])
        t[ids] -= np.einsum('bij,bj->bi', A[ids], delta[:, :, 0])
    valid = converged & supported & (zncc >= MIN_ZNCC)
    return dict(dic_uv=np.where(valid[:, None], t, np.nan).astype('f'),
                dic_F=np.where(valid[:, None, None], A, np.nan).astype('f'),
                dic_valid=valid, dic_converged=converged, dic_supported=supported,
                dic_conditioned=conditioned, dic_zncc=zncc, dic_iterations=iterations,
                dic_update=update, dic_seed_uv=seeds, dic_seed_score=initial)


def affine_dic(ref, target, roi1, p, workers=4):
    ref = cv.GaussianBlur(ref, (9, 9), 1.5)
    target = cv.GaussianBlur(target, (9, 9), 1.5)
    # Reference gradients at integer coordinates of the cubic spline interpolant.
    c = ndi.spline_filter1d(ref, order=3, axis=1, output=np.float32)
    gx = ndi.correlate1d(c, [-.5, 0, .5], axis=1)
    c = ndi.spline_filter1d(ref, order=3, axis=0, output=np.float32)
    gy = ndi.correlate1d(c, [-.5, 0, .5], axis=0)
    coeff = ndi.spline_filter(target, order=3, output=np.float32)
    margin = cv.distanceTransform(np.pad(roi1, 1), cv.DIST_C, 3)[1:-1, 1:-1]
    centers = margin > RADIUS+PAD

    def block(points):
        seeds, scores = integer_search(ref, target, centers, points)
        return refine(points, seeds, scores, ref, gx, gy, coeff, margin)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = list(pool.map(block, (p[i:i+96] for i in range(0, len(p), 96))))
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def flag_isolated(fields, p, step):
    """Keep the original fits and abstain if fewer than two adjacent fits agree.

    Unlike a median filter this never replaces a displacement or averages sides.
    """
    raw = fields["dic_uv"]
    valid = fields["dic_valid"]
    edges = cKDTree(p).query_pairs(1.42*step, output_type="ndarray")
    i, j = edges.T
    agree = np.linalg.norm(raw[i]-raw[j], axis=1) <= NEIGHBOR_TOL
    keep = valid.copy()
    # A chain of three spurious matches can leave the middle point supported
    # only by its two rejected neighbours. Recheck until support is stable.
    while True:
        pairs = edges[agree & keep[i] & keep[j]]
        count = np.bincount(pairs.ravel(), minlength=len(p))
        drop = keep & (count < 2)
        if not drop.any():
            break
        keep[drop] = False
    fields["dic_isolated"] = valid & ~keep
    fields["dic_valid"] = keep
    for k in ("dic_uv", "dic_F"):
        fields[k+"_before_screen"] = fields[k]
        fields[k] = fields[k].copy()
        fields[k][~fields["dic_valid"]] = np.nan
