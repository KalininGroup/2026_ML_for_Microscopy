"""Image-only focus checker for the UCF browser TEM (gold particle, lab 03).

Idea: the gold particle has straight edges facing three directions. A fringe runs along each edge and its width
depends on the focus *in that direction*. With perfect optics all directions agree. With astigmatism they don't.
It reads camera images only. It never reads a knob, a display value or the simulator's truth."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, label
A0 = 35.26                                   # gold {111} facets seen along [110], degrees
EDGES = [(s * 0 + a, k) for a, k, s in [(A0, "slant", 1), (-A0, "slant", 1), (180 - A0, "slant", 1), (180 + A0, "slant", 1), (90, "flat", 1), (-90, "flat", 1)]]
U = np.arange(-1.6, 1.6001, 0.05)            # distance from the edge, nm (positive = outside the gold)
HALF = {"slant": 2.2, "flat": 1.3}           # half length averaged along the edge, nm

def locate(im, dx):
    s = gaussian_filter(im.astype(float), 0.35 / dx); lo, hi = np.percentile(s, [10, 90]); lab, n = label(s < (lo + hi) / 2)
    if n == 0: return None
    k = np.argmax(np.bincount(lab.ravel())[1:]) + 1; yy, xx = np.nonzero(lab == k)
    return xx, yy

def profiles(im, dx):
    """{edge index: mean brightness across that edge}, for edges that lie inside the picture."""
    im = im.astype(float); loc = locate(im, dx); out = {}
    if loc is None: return out
    xx, yy = loc; N = im.shape[0]
    for i, (a, kind) in enumerate(EDGES):
        t = np.deg2rad(a); nx, ny = np.cos(t), -np.sin(t)          # image y runs downwards
        d = xx * nx + yy * ny; e = np.percentile(d, 99.5); near = d > e - 0.5 / dx
        c = np.median(-xx[near] * ny + yy[near] * nx)              # centre along the edge
        v = np.arange(-HALF[kind], HALF[kind], 0.06) / dx; u = np.arange(-2.6, 2.6001, 0.05) / dx
        uu, vv = np.meshgrid(u + e, v + c, indexing="ij"); X = uu * nx - vv * ny; Y = uu * ny + vv * nx
        inside = (X > 2) & (X < N - 3) & (Y > 2) & (Y < N - 3) & ~((Y > .84 * N) & (X < .32 * N))   # scale bar
        if inside.mean(1).min() < .5: continue
        z = np.where(inside, map_coordinates(im, [Y, X], order=1, mode="nearest"), np.nan); p = np.nanmean(z, 1)
        out[i] = p
    return out

def residuals(p, kind, lib):
    """Misfit of one edge profile to the reference edge at every reference focus (gain, offset, position free)."""
    R = lib[kind]; best = np.full(len(R), np.inf); m = len(U)
    for s in range(0, len(p) - m + 1):
        w = p[s:s + m]; w = w - w.mean(); sw = w @ w
        if sw <= 0: continue
        c = np.clip(R @ w / np.sqrt(sw), 0, 1); best = np.minimum(best, 1 - c * c)
    return best

def build_library(shots):
    """shots: [(focus nm, image, dx)] from a healthy instrument. Aligns and averages the edges."""
    F = sorted({f for f, _, _ in shots}); lib = {"F": np.array(F, float)}; m = len(U)
    for kind in ("slant", "flat"):
        rows = []
        for f in F:
            P = [p for g, im, dx in shots if g == f for i, p in profiles(im, dx).items() if EDGES[i][1] == kind]
            ref = P[0][(len(P[0]) - m) // 2:][:m]
            for _ in range(4):
                al = []
                for p in P:
                    c = [np.corrcoef(p[s:s + m], ref)[0, 1] for s in range(len(p) - m + 1)]; s = int(np.argmax(c)); q = p[s:s + m]; al.append((q - q.mean()) / q.std())
                ref = np.mean(al, 0)
            ref = ref - ref.mean(); rows.append(ref / np.sqrt(ref @ ref))
        lib[kind] = np.array(rows)
    return lib

def measure(shots, lib, a_max=130, c_lo=-170, c_hi=60):
    """shots: [(image, dx, nudge nm)], nudge = the focus change the agent itself made since the first image."""
    F = lib["F"]; T = []
    for im, dx, nud in shots:
        for i, p in profiles(im, dx).items(): T.append((np.deg2rad(-2 * EDGES[i][0]), nud, residuals(p, EDGES[i][1], lib)))
    dirs = {round(np.rad2deg(t[0])) % 360 for t in T}
    if len(T) < 3 or len(dirs) < 3: return None            # not enough edges in view: move the stage and retry
    def cost(c, x, y): return sum(np.interp(c + n + x * np.cos(th) + y * np.sin(th), F, r, left=1, right=1) for th, n, r in T) / len(T)
    def grid(C, X, Y):
        c, x, y = np.meshgrid(C, X, Y, indexing="ij"); z = cost(c, x, y); z = np.where(np.hypot(x, y) > a_max, 9, z); k = np.unravel_index(z.argmin(), z.shape); return c[k], x[k], y[k], z[k]
    c, x, y, v = grid(np.arange(c_lo, c_hi + 1, 5), np.arange(-a_max, a_max + 1, 10), np.arange(-a_max, a_max + 1, 10))
    for st in (2.5, 1): c, x, y, v = grid(c + st * np.arange(-4, 5), x + st * np.arange(-5, 6), y + st * np.arange(-5, 6))
    return dict(defocus=float(c), a1x=float(x), a1y=float(y), astig=float(np.hypot(x, y)), misfit=float(v), edges=len(T))

def verdict(m, target=-60, tol=20, astig_max=20):
    if m is None or m["misfit"] > 0.3: return "cannot tell"     # too few edges, or nothing like a gold edge (tiny particle)
    return "in focus" if abs(m["defocus"] - target) <= tol and m["astig"] <= astig_max else "not in focus"
