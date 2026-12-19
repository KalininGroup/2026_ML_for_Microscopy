"""S3-a sphere model: detect circles in every InLens view, triangulate sphere centres with the known cameras,
refine centre and radius against the outer rim in all views, add a flat substrate, keep only surface that can be seen
from tilts 0/30/60 deg and 8 rotations. Uses images and stage metadata only. Shape prior: spheres on a plane.

usage: python spheres.py DATA out.ply"""
import sys, os
from pathlib import Path
import numpy as np, cv2
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("EDMORE", str(HERE.parents[1] / "EDMORE"))
from cams import load_series, STAGE_R_SIGN

meta, cams, imgs = load_series(HERE / "data" / sys.argv[1])
px = cams[0].px
half = meta["roi_size_um"] / 2
blur = [cv2.GaussianBlur(i.astype(np.float32), (0, 0), 0.8) for i in imgs]
ANG = np.linspace(0, 2 * np.pi, 90, endpoint=False)
N = np.stack([np.cos(ANG), np.sin(ANG)], 1)


def edges(img, c, r, lo, hi, step=0.25):
    """Outer rim: steepest bright-to-dark step along each radius within [r+lo, r+hi] px -> radius, strength, at_bound."""
    rad = np.arange(r + lo, r + hi + step / 2, step)
    x = c[0] + np.outer(N[:, 0], rad)
    y = c[1] + np.outer(N[:, 1], rad)
    v = map_coordinates(img, [y, x], order=1, mode="constant", cval=np.nan)
    g = -np.gradient(v, step, axis=1)
    g = np.where(np.isfinite(g), g, -1e9)
    k = np.clip(g.argmax(1), 1, len(rad) - 2)
    i = np.arange(len(N))
    a, b, cc = g[i, k - 1], g[i, k], g[i, k + 1]
    den = a - 2 * b + cc
    off = np.clip(0.5 * (a - cc) / np.where(np.abs(den) < 1e-6, -1e-6, den), -1, 1)
    inner = (g.argmax(1) > 0) & (g.argmax(1) < len(rad) - 1)
    return rad[k] + off * step, b, inner


# 1. circles per view, with the outer-rim radius
det = []
for img, b in zip(imgs, blur):
    c = cv2.HoughCircles(cv2.GaussianBlur(img, (0, 0), 1.0), cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=14,
                         param1=200, param2=0.75, minRadius=9, maxRadius=34)
    out = []
    for x, y, r in (c[0] if c is not None else []):
        re, s, inner = edges(b, (x, y), r, 0.5, 8.0)
        m = inner & (s > 8)
        if m.sum() > 20:
            out.append((x, y, np.median(re[m])))
    det.append(np.array(out).reshape(-1, 3))
print("circles per view: %d to %d" % (min(map(len, det)), max(map(len, det))))
trees = [cKDTree(d[:, :2]) for d in det]

# 2. candidate centres: slide each detection along its ray, count the views that see a matching circle there
hs = np.arange(-0.6, 1.2, 0.004)
cand = []
for v, (cam, d) in enumerate(zip(cams, det)):
    X = cam.backproject(d[:, 0][:, None] + 0 * hs, d[:, 1][:, None] + 0 * hs, hs[None, :] + 0 * d[:, :1])  # (nd, nh, 3)
    ok = (np.abs(X[..., 0]) < half + 0.15) & (np.abs(X[..., 1]) < half + 0.15) & (X[..., 2] > -0.05) & (X[..., 2] < 0.8)
    score = np.where(ok, 0.0, -1e9)
    for w, (cw, dw, t) in enumerate(zip(cams, det, trees)):
        col, row, _ = cw.project(X)
        dist, j = t.query(np.stack([col, row], -1), distance_upper_bound=3.0, workers=-1)
        m = np.isfinite(dist)
        rr = np.where(m, dw[np.minimum(j, len(dw) - 1), 2], 1e9)
        m &= np.abs(rr - d[:, 2][:, None]) < 3.0
        score += np.where(m, 1.0 - 0.15 * np.where(m, dist, 0) , 0.0)
    best = score.argmax(1)
    for i in range(len(d)):
        if score[i, best[i]] >= 5:
            cand.append((score[i, best[i]], *X[i, best[i]], d[i, 2] * px))
cand.sort(reverse=True)
sph = []
for c in cand:
    if all(np.linalg.norm(np.array(c[1:4]) - s[:3]) > 0.8 * (c[4] + s[3]) for s in sph):
        sph.append(np.array(c[1:5]))
sph = np.array(sph)
print(len(cand), "candidates ->", len(sph), "spheres")


# 3. refine centre and radius on the outer rim in all views (robust least squares, shrinking search window)
def hidden(cam, col, row, dep, others):
    """True where a pixel at depth dep (um) is covered by the front face of one of the other spheres."""
    out = np.zeros(np.shape(col), bool)
    if not len(others):
        return out
    cc, rr, hh = cam.project(others[:, :3])
    R = others[:, 3]
    for c, r, h, Rt in zip(cc, rr, hh, R):
        d2 = ((col - c) ** 2 + (row - r) ** 2) * px * px
        m = d2 < (Rt + 0.004) ** 2
        out |= m & (h + np.sqrt(np.maximum(Rt ** 2 - d2, 0)) > dep + 0.004)
    return out


def refine(s, others=np.zeros((0, 4))):
    X, R = s[:3].copy(), s[3]
    frac = 0.0
    for it, win in enumerate((5.0, 4.0, 3.0, 2.0, 1.5, 1.5, 1.2, 1.2)):
        A, b, w = [], [], []
        for cam, img in zip(cams, blur):
            col, row, dep = cam.project(X)
            r = R / px
            if not (-r < col < 512 + r and -r < row < 384 + r):
                continue
            re, st, inner = edges(img, (col, row), r, -win, win)
            m = inner & (st > 8)
            m &= ~hidden(cam, col + r * N[:, 0], row + r * N[:, 1], dep, others)
            res = re[m] - r
            A.append(np.column_stack([N[m] @ cam.K[:2], np.full(m.sum(), 1.0 / px)]))
            b.append(res)
            w.append(np.minimum(st[m], 40.0))
        if not A:
            return None
        A, b, w = np.concatenate(A), np.concatenate(b), np.concatenate(w)
        u = b / max(0.6 * win, 0.8)
        w = w * np.clip(1 - u ** 2, 0, 1) ** 2
        AtA = (A * w[:, None]).T @ A
        d = np.linalg.solve(AtA + 1e-6 * np.trace(AtA) / 4 * np.eye(4), (A * w[:, None]).T @ b)
        X, R = X + d[:3], R + d[3]
        if not 0.04 < R < 0.2 or np.linalg.norm(X - s[:3]) > 0.08:
            return None
        frac = float((np.abs(b) < 1.0).sum()) / max(len(b), 1)
        seen_n = len(b)
    return np.array([*X, R, frac, seen_n])


ref = [r for r in (refine(s) for s in sph) if r is not None]
ref.sort(key=lambda r: -r[4])
sph = []
for r in ref:
    if r[4] * r[5] > 0.12 * len(cams) * len(N) and all(np.linalg.norm(r[:3] - s[:3]) > 0.8 * (r[3] + s[3]) for s in sph):
        sph.append(r)
sph = np.array(sph)
print("refined spheres: %d | radius um median %.4f (5-95%%: %.4f-%.4f) | rim support median %.2f"
      % (len(sph), np.median(sph[:, 3]), *np.percentile(sph[:, 3], [5, 95]), np.median(sph[:, 4])))

# 4a. completion: a sphere on the substrate (or in a hollow of the first layer) has a known centre height
grad = [(cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3) / 8) for b in blur]


def rim_score(C, R, others):
    """Share of the uncovered rim samples (all views) that show a bright-to-dark step, for candidate centres C."""
    good, total = np.zeros(len(C)), np.zeros(len(C))
    r = R / px
    for cam, (gx, gy) in zip(cams, grad):
        col, row, dep = cam.project(C)
        x = col[:, None] + r * N[:, 0]
        y = row[:, None] + r * N[:, 1]
        inside = (x > 1) & (x < 510) & (y > 1) & (y < 382)
        near = np.zeros(x.shape, bool)
        if len(others):
            cc, rr, hh = cam.project(others[:, :3])
            cover = np.full((384, 512), -1e9, np.float32)          # front depth of the known spheres, per pixel
            for c, q, h, Rt in zip(cc, rr, hh, others[:, 3]):
                rt = Rt / px + 1.0
                x0, x1 = max(int(c - rt), 0), min(int(c + rt) + 2, 512)
                y0, y1 = max(int(q - rt), 0), min(int(q + rt) + 2, 384)
                if x1 <= x0 or y1 <= y0:
                    continue
                XX, YY = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
                d2 = ((XX - c) ** 2 + (YY - q) ** 2) * px * px
                f = np.where(d2 < (Rt + 0.005) ** 2, h + np.sqrt(np.maximum(Rt ** 2 - d2, 0)), -1e9)
                cover[y0:y1, x0:x1] = np.maximum(cover[y0:y1, x0:x1], f)
            near = cover[np.clip(np.rint(y).astype(int), 0, 383), np.clip(np.rint(x).astype(int), 0, 511)] > dep[:, None] + 0.004
        vis = inside & ~near
        xi = np.clip(np.rint(x).astype(int), 0, 511)
        yi = np.clip(np.rint(y).astype(int), 0, 383)
        g = -(gx[yi, xi] * N[:, 0] + gy[yi, xi] * N[:, 1])
        good += (vis & (g > 10)).sum(1)
        total += vis.sum(1)
    return good / np.maximum(total, 1), total


R0 = float(np.median(sph[:, 3]))
for round_ in range(3):
    bottom = sph[:, 2] - sph[:, 3]
    z0 = float(np.median(bottom[bottom < np.percentile(bottom, 20) + 0.05]))
    base, base_n = rim_score(sph[:, :3], R0, np.zeros((0, 4)))
    found = []
    g = np.arange(-half - 0.05, half + 0.05, 0.008)
    gxx, gyy = np.meshgrid(g, g)
    for layer in (z0 + R0, z0 + R0 * (1 + 2 * np.sqrt(2 / 3))):
        C = np.column_stack([gxx.ravel(), gyy.ravel(), np.full(gxx.size, layer)])
        C = C[cKDTree(sph[:, :3]).query(C)[0] > 1.7 * R0]
        sc, tot = [], []
        for i in range(0, len(C), 4000):
            a, b = rim_score(C[i:i + 4000], R0, sph)
            sc.append(a)
            tot.append(b)
        sc, tot = np.concatenate(sc), np.concatenate(tot)
        for i in np.argsort(-sc):
            if sc[i] < 0.45:
                break
            if tot[i] < 250:
                continue
            if all(np.linalg.norm(C[i] - f[:3]) > 1.7 * R0 for f in found):
                found.append(np.array([*C[i], R0]))
    new = []
    for f in found:
        q = refine(f, sph[:, :4])
        if q is not None and q[4] > 0.35 and q[5] > 250 and all(np.linalg.norm(q[:3] - s[:3]) > 1.6 * R0 for s in list(sph) + new):
            new.append(q)
    print("completion round %d: %d candidates, %d new spheres (rim score of known ones, median %.2f)" % (round_, len(found), len(new), np.median(base)))
    if not new:
        break
    sph = np.concatenate([sph, np.array(new)])

# 4. substrate: the spheres of the bottom layer rest on it
bottom = sph[:, 2] - sph[:, 3]
low = bottom[bottom < np.percentile(bottom, 20) + 0.05]
z0 = float(np.median(low))
print("substrate z %.4f um (spread of bottom layer %.4f)" % (z0, np.std(low)))


# 5. surface points, then visibility from the scored directions
def sphere_points(c, R, step):
    n = int(4 * np.pi * R * R / step ** 2)
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    ph = i * np.pi * (3 - np.sqrt(5))
    return c + R * np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], 1)


step = 0.0035
P = [sphere_points(s[:3], s[3], step) for s in sph]
gx = np.arange(-half - 0.15, half + 0.15, step)
gx, gy = np.meshgrid(gx, gx)
P.append(np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z0)]))
P = np.concatenate(P)
keep = P[:, 2] >= z0 - 1e-4
for s in sph:
    keep &= np.linalg.norm(P - s[:3], axis=1) > s[3] - 0.002
P = P[keep]
seen = np.zeros(len(P), bool)
for tilt in (0, 30, 60):
    for rot in range(0, 360, 45):
        t, r = np.radians(tilt), np.radians(STAGE_R_SIGN * rot)
        Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        q = P @ (Rx @ Rz).T
        ij = np.floor(q[:, :2] / 0.005).astype(np.int64)
        ij -= ij.min(0)
        key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
        top = np.full(key.max() + 1, -1e9)
        np.maximum.at(top, key, q[:, 2])
        seen |= q[:, 2] >= top[key] - 0.012
P = P[seen & (np.abs(P[:, 0]) <= half) & (np.abs(P[:, 1]) <= half)]
print(len(P), "surface points")
from plyio import save_ply
save_ply(sys.argv[2], P)
np.save(Path(sys.argv[2]).with_suffix(".npy"), P)
np.save(Path(sys.argv[2]).with_name("spheres_xyzr.npy"), sph[:, :4])
