"""Shared helpers for Track B: spot detection, Friedel centre, crystal lattices, and the
TEM-view projector model (sim.js resampleDiff): detector k = camLCal * M(e, ang) * true k, with
M stretching by (1 + e/2) along ellipAng and (1 - e/2) across (angle from +x towards +y, y down).
Velox calibration k_nom (1/A per px) assumes the nominal camera length, so a spot at r px has
nominal |g| = r * k_nom and camLCal = (r * k_nom) / |g_true| for an undistorted pattern.
"""
import itertools
import numpy as np
from scipy import ndimage as nd

SI_A = 5.431                     # A, room temperature
MNTE_A, MNTE_C = 4.148, 6.711    # A, NiAs-type hexagonal MnTe


def load(name):
    d = np.load(f"cache/trackB/{name}.npz")
    return {k: d[k] for k in d.files}


def detect(img, sigma_bg=6.0, size=7, nsig=8.0, rmin=10):
    """Local maxima of the background-subtracted image with sub-pixel centroids (x, y), intensity."""
    hp = img - nd.gaussian_filter(img, sigma_bg)
    noise = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    pk = np.argwhere((hp == nd.maximum_filter(hp, size)) & (hp > nsig * noise))
    c0 = np.array(np.unravel_index(nd.gaussian_filter(img, 2).argmax(), img.shape))
    out = []
    for y, x in pk:
        if np.hypot(y - c0[0], x - c0[1]) < rmin:
            continue
        y0, y1, x0, x1 = max(y - 2, 0), y + 3, max(x - 2, 0), x + 3
        w = np.clip(hp[y0:y1, x0:x1], 0, None)
        if w.sum() <= 0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out.append(((xx * w).sum() / w.sum(), (yy * w).sum() / w.sum(), w.sum()))
    return np.array(out), c0[::-1].astype(float), noise


def friedel_centre(xy, c0, search=12, tol=1.5):
    """Centre that makes the most spots have a partner at 2c - p; refined as the mean pair midpoint."""
    best = None
    for dx in np.arange(-search, search + 0.01, 0.5):
        for dy in np.arange(-search, search + 0.01, 0.5):
            c = c0 + (dx, dy)
            q = 2 * c - xy
            d = np.min(np.hypot(*(q[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)), axis=1)
            s = (d < tol).sum()
            if best is None or s > best[0]:
                best = (s, c)
    c = best[1]
    for _ in range(3):
        q = 2 * c - xy
        dd = np.hypot(*(q[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
        j = dd.argmin(1)
        ok = dd[np.arange(len(xy)), j] < tol
        c = ((xy[ok] + xy[j[ok]]) / 2).mean(0)
    return c, int(ok.sum())


def M(e, ang_deg):
    a = np.deg2rad(ang_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return R @ np.diag([1 + e / 2, 1 - e / 2]) @ R.T


def rot(t_deg):
    t = np.deg2rad(t_deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def si_allowed(h, k, l):
    """Diamond structure factor non-zero."""
    if all(v % 2 for v in (h, k, l)):
        return True
    return all(v % 2 == 0 for v in (h, k, l)) and (h + k + l) % 4 == 0


def fcc_allowed(h, k, l):
    return all(v % 2 for v in (h, k, l)) or all(v % 2 == 0 for v in (h, k, l))


def zone_basis(z):
    z = np.asarray(z, float); z /= np.linalg.norm(z)
    t = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(z, t); e1 /= np.linalg.norm(e1)
    e2 = np.cross(z, e1)
    return e1, e2


def si_zone_reflections(z, gmax, rule=fcc_allowed, nmax=8):
    """ZOLZ reflections of Si in zone z with |g| < gmax (1/A): list of (hkl, 2D g in the zone basis)."""
    e1, e2 = zone_basis(z)
    out = []
    for h, k, l in itertools.product(range(-nmax, nmax + 1), repeat=3):
        if (h, k, l) == (0, 0, 0) or h * z[0] + k * z[1] + l * z[2] != 0 or not rule(h, k, l):
            continue
        g = np.array([h, k, l]) / SI_A
        if np.linalg.norm(g) < gmax:
            out.append(((h, k, l), np.array([g @ e1, g @ e2])))
    return out


def mnte_d():
    """NiAs-type MnTe (P6_3/mmc): reflections hkl with l odd and h - k = 3n are extinct (2c site of Te)."""
    out = {}
    for h, k, l in itertools.product(range(0, 5), range(-4, 5), range(0, 7)):
        if (h, k, l) == (0, 0, 0):
            continue
        if l % 2 == 1 and (h - k) % 3 == 0:
            continue
        inv_d2 = 4 / 3 * (h * h + h * k + k * k) / MNTE_A ** 2 + l * l / MNTE_C ** 2
        if inv_d2 <= 0:
            continue
        d = round(1 / np.sqrt(inv_d2), 4)
        out.setdefault(d, (h, k, l))
    return dict(sorted(out.items(), reverse=True))
