"""Brass: refine the AFM->SEM registration by maximising correlation with BSD height (shift + isotropic scale),
then redo the slope / height comparison. The anchor-only registration shipped in the package gives r~0.03-0.18."""
import numpy as np, tifffile as tf
from scipy.ndimage import gaussian_filter, shift as ndshift, affine_transform, binary_erosion
exec(open("c1p22/brass_geom.py").read().split("# ---- slopes")[0])

afm_fill = np.where(np.isfinite(afm), afm, 0.0); afm_m = np.isfinite(afm).astype(float)
ref = hsfs.copy(); refm = np.isfinite(ref)
sig = 30


def hp2(a, m):
    f = np.where(m > 0, a, 0.0)
    return (f - gaussian_filter(f, sig) / np.maximum(gaussian_filter(m.astype(float), sig), 1e-6)) * m


def ncc(a, b, m):
    a, b = a[m], b[m]
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


Rh = hp2(np.nan_to_num(ref), refm)


def warp(dx, dy, s):
    # output (sem) pixel p samples input at (p - c)/s + c - d : isotropic scale s about the image centre, then shift
    c = np.array([499.5, 499.5])
    M = np.eye(2) / s
    off = c - M @ c - np.array([dy, dx]) / s
    a = affine_transform(afm_fill, M, offset=off, order=1, cval=0.0)
    m = affine_transform(afm_m, M, offset=off, order=1, cval=0.0) > 0.99
    return a, m


def score(dx, dy, s):
    a, m = warp(dx, dy, s)
    m = binary_erosion(m & refm, iterations=15)
    if m.sum() < 1e5: return -1
    return ncc(hp2(a, m), Rh, m)


best = (score(0, 0, 1.0), 0, 0, 1.0)
print("anchor registration ncc(height, high-passed) = %.3f" % best[0])
for dx in range(-100, 101, 10):
    for dy in range(-100, 101, 10):
        v = score(dx, dy, 1.0)
        if v > best[0]: best = (v, dx, dy, 1.0)
for it in range(3):
    v0, dx0, dy0, s0 = best
    for ddx in np.linspace(-8, 8, 9) / (it + 1):
        for ddy in np.linspace(-8, 8, 9) / (it + 1):
            for ss in (s0 - 0.02 / (it + 1), s0, s0 + 0.02 / (it + 1)):
                v = score(dx0 + ddx, dy0 + ddy, ss)
                if v > best[0]: best = (v, dx0 + ddx, dy0 + ddy, ss)
print("refined: ncc %.3f  shift (%.1f, %.1f) px = (%.2f, %.2f) um  scale %.3f" % (best[0], best[1], best[2], best[1] * PX, best[2] * PX, best[3]))
a, m = warp(best[1], best[2], best[3]); m = binary_erosion(m & refm, iterations=40)
np.save("c1p22/brass_afm_refined.npy", np.where(m, a, np.nan))
# slope comparison at refined registration
sm = 6
a_s = gaussian_filter(a, sm); gy_a, gx_a = np.gradient(a_s, PX)
gx_b = gaussian_filter((NE + SE) - (NW + SW), sm); gy_b = gaussian_filter((NE + NW) - (SE + SW), sm)
gx_b = np.nan_to_num(gx_b); gy_b = np.nan_to_num(gy_b)
print("slope corr: Ex-vs-gx %.3f  Ny-vs-gy %.3f  (cross: %.3f %.3f)" % (corr(gx_b, gx_a, m), corr(gy_b, gy_a, m), corr(gx_b, gy_a, m), corr(gy_b, gx_a, m)))
for s in (30, 60, 120):
    print("sigma %d: saved SfS vs AFM r=%.3f" % (s, corr(hp(hsfs, s), hp(np.where(m, a, np.nan), s), m)))
