"""Zone axis in a large-angle CBED (LACBED) pattern.

There a plane (hkl) does not make a filled band but two thin dark lines, the Bragg conditions of +g and -g. They run parallel, at the
same distance on either side of the zone axis. So:

1. bright round aperture -> its centre is the beam;
2. darkness along straight lines of every direction (Radon transform of the high-passed image);
3. in each direction the zone axis is the point about which the line pattern is symmetric: correlation of the profile with its mirror
   image. The scores of all directions are added up for every point of the picture, the best point is the pole;
4. directions with clear pairs become bands: centre line and width, as for an ordinary Kikuchi pattern.

If the axis is close to the rim or outside the picture, too few bands show both edges. Then the crystal is used (`_match`): its lines
around [0 1 1] are known, and the whole set is laid over the picture for every position (up to twice the radius) and every rotation.

The holder tilt is never used here.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import minimize

from .band_detection import Band
from .pole_detection import Pole

N_DIR = 360
COARSE_LINES, COARSE_TURN = 24, 2
W_POWER, D_CLIP, FINE, K_MAX = 0.35, (-2, 4), 0.8, 18.0          # line weight F^0.35, clipping, smoothing (px), finest lines (1/nm); chosen on 27 test patterns


def find_aperture(img) -> tuple[np.ndarray, float]:
    """Centre (column, row) and radius of the bright disk, from its edge."""
    a = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), 1.0)
    m = (a > 0.08 * np.percentile(a, 99)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        raise ValueError("No bright disk found.")
    p = cv2.convexHull(max(cs, key=cv2.contourArea))[:, 0].astype(float)
    keep = np.ones(len(p), bool)
    for _ in range(4):                                             # circle fit, without dark bites
        A = np.c_[2 * p[keep], np.ones(keep.sum())]
        x, y, c = np.linalg.lstsq(A, (p[keep] ** 2).sum(1), rcond=None)[0]
        r = np.sqrt(c + x * x + y * y)
        e = np.abs(np.hypot(p[:, 0] - x, p[:, 1] - y) - r)
        keep = e < max(1.0, 2.5 * np.median(e[keep]))
    return np.array([x, y]), float(r)


def _profiles(z, mask, centre, radius):
    """Mean darkness along straight lines: rows = directions of the normal (0 to 180 deg, right to DOWN), columns = distance from the centre."""
    n = 2 * int(np.ceil(radius)) + 1
    h = (n - 1) / 2
    P, L = np.zeros((N_DIR, n), np.float32), np.zeros((N_DIR, n), np.float32)
    for i in range(N_DIR):
        t = np.pi * i / N_DIR
        c, s = np.cos(t), np.sin(t)
        M = np.array([[c, -s, centre[0] - c * h + s * h], [s, c, centre[1] - s * h - c * h]])      # output (rho, along) -> image
        q = cv2.warpAffine(z, M, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        w = cv2.warpAffine(mask, M, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        P[i], L[i] = (q * w).sum(0), w.sum(0)
    ok = L > 0.25 * L.max()
    P = np.where(ok, P / np.sqrt(np.maximum(L, 1)), 0)              # noise is then equal everywhere
    mean = (P * ok).sum(1, keepdims=True) / np.maximum(ok.sum(1, keepdims=True), 1)
    return np.where(ok, P - mean, 0), ok


def _symmetry(P, ok, reach):
    """score[direction, position]: how many dark lines have a twin at the same distance on the other side of that position, up to
    `reach` px. Chance agreement gives zero on average, because the profiles have zero mean."""
    n = P.shape[1]
    sd = np.sqrt(np.mean(P[ok] ** 2)) + 1e-9
    q, o = np.pad(np.clip(P / sd, -3, 3), ((0, 0), (reach, reach))), np.pad(ok.astype(np.float32), ((0, 0), (reach, reach)))
    num, cnt = np.zeros_like(P), np.zeros_like(P)
    for d in range(2, reach + 1):
        num += q[:, reach + d: reach + d + n] * q[:, reach - d: reach - d + n]
        cnt += o[:, reach + d: reach + d + n] * o[:, reach - d: reach - d + n]
    return num / np.sqrt(np.maximum(cnt, 0.25 * reach))


def _add_up(S, xs, ys):
    """Sum over all directions of the score at the point (x, y), relative to the aperture centre."""
    h = (S.shape[1] - 1) / 2
    X, Y = np.meshgrid(xs, ys)
    out = np.zeros(X.shape)
    k = np.arange(S.shape[1])
    for i in range(N_DIR):
        t = np.pi * i / N_DIR
        out += np.interp(X * np.cos(t) + Y * np.sin(t) + h, k, S[i], left=0, right=0)
    return out / N_DIR


def detect(img, by_hand=None, crystal=None, per_px=None, kv=None) -> tuple[np.ndarray, list[Band], list[Pole]]:
    """Beam (column, row), bands and the pole, in the form used for ordinary Kikuchi patterns. by_hand: beam position set by the
    user. crystal, per_px (1/nm), kv: allow poles near the rim and outside the picture."""
    a = np.asarray(img, np.float32)
    beam, R = find_aperture(a)
    y, x = np.indices(a.shape, dtype=np.float32)
    mask = (np.hypot(x - beam[0], y - beam[1]) < R - 5).astype(np.float32)
    blur = lambda s: cv2.GaussianBlur(a * mask, (0, 0), s) / np.maximum(cv2.GaussianBlur(mask, (0, 0), s), 1e-3)
    wide = blur(9.0)
    z = (wide - blur(0.8)) / np.maximum(wide, 0.02 * np.percentile(wide, 99)) * mask             # dark lines positive, relative to their surroundings
    z = np.clip(z, -0.6, 0.6)
    P, ok = _profiles(z, mask, beam, R)
    S = _symmetry(P, ok, int(0.36 * R))
    p, lead = _symmetry_centre(S, R)
    conf, sigma, bands = float(np.clip((lead - 1.5) / 0.5, 0, 1)), 0.5, None          # clear, and well inside: nothing else is needed
    if np.hypot(*p) > 0.68 * R:
        conf = 0.0
    if conf < 0.5 and crystal is not None and crystal.is_cubic:
        p, conf, bands, lead = _match(P, ok, R, crystal, per_px, kv)
        sigma = 1.0 + 2.5 * max(0.0, np.hypot(*p) / R - 0.6)
    if bands is None:
        bands = _bands(P, p)
    if by_hand is not None:
        off = beam - np.asarray(by_hand, float)
        beam, p = np.asarray(by_hand, float), p + off
        for b in bands:
            b.rho += off[0] * np.cos(b.theta) + off[1] * np.sin(b.theta)
    pole = Pole(p, np.eye(2) * sigma ** 2, bands, 1.0, conf, bool(np.hypot(*p) < R), f"lead {lead:.2f}")
    return beam, bands, [pole] if len(bands) else []


def _symmetry_centre(S, R):
    g = np.arange(-R, R + 1, 2.0)
    M = _add_up(S, g, g)
    M[np.hypot(*np.meshgrid(g, g)) > R - 8] = -1
    j = np.unravel_index(np.argmax(M), M.shape)
    rival = float(M[np.hypot(g[None, :] - g[j[1]], g[:, None] - g[j[0]]) > 0.12 * R].max())
    p, step = np.array([g[j[1]], g[j[0]]]), 0.25
    f = np.arange(-3, 3.01, step)
    F = _add_up(S, p[0] + f, p[1] + f)
    r, c = np.unravel_index(np.argmax(F), F.shape)
    return p + [f[c] + _vertex(F[r], c) * step, f[r] + _vertex(F[:, c], r) * step], float(M[j] / max(rival, 1e-6))


def _zone_lines(crystal, zone=(0, 1, 1), kmax=11.0, min_f=0.02):
    """Planes that contain the zone axis: direction of the normal, 1/d (1/nm), strength."""
    z = crystal.direction(zone)
    e = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0])
    e /= np.linalg.norm(e)
    f = np.cross(z, e)
    L = [(np.arctan2(r.normal @ f, r.normal @ e) % np.pi, r.inv_d, r.F) for r in crystal.reflections(kmax, min_F=min_f) if abs(r.normal @ z) < 1e-6]
    return (np.array(v) for v in zip(*L))


def _match(P, ok, R, crystal, per_px, kv, reach=2.1, step=5.0):
    """Best position and rotation of the crystal's own line pattern. Returns (pole, confidence, bands)."""
    from kikuchialign.optics.detector_projection import wavelength_nm
    ang, inv_d, F = _zone_lines(crystal, kmax=K_MAX)
    d = np.arcsin(wavelength_nm(kv) * inv_d / 2) / (wavelength_nm(kv) * per_px)         # Bragg angle in px
    w = F ** W_POWER
    h = (P.shape[1] - 1) / 2
    D = np.clip(P / np.sqrt(np.mean(P[ok] ** 2)), D_CLIP[0], D_CLIP[1])
    pad = int((1.02 * reach - 1) * R) + int(d.max()) + 5
    wide = np.pad(gaussian_filter1d(D, 1.8, axis=1), ((0, 0), (pad, pad)))
    seen = np.pad(ok.astype(np.float32), ((0, 0), (pad, pad)))
    g = np.arange(-reach * R, reach * R + 1, step)
    X, Y = np.meshgrid(g, g)
    keep = np.hypot(X, Y) < reach * R
    X, Y = X[keep], Y[keep]
    t = np.pi * np.arange(N_DIR) / N_DIR
    at = np.rint(np.cos(t)[:, None] * X + np.sin(t)[:, None] * Y + h + pad).astype(np.int32)
    main = np.argsort(-w)[:COARSE_LINES]
    size = np.rint(d).astype(int)

    def coarse(part):
        top, turn = np.full(len(X), -np.inf, np.float32), np.zeros(len(X), np.int32)
        for q in part:
            num, den = np.zeros(len(X), np.float32), np.full(len(X), 0.15 * (w[main] ** 2).sum(), np.float32)
            for m in main:
                a, wi = int(round((ang[m] / np.pi + q / N_DIR) * N_DIR)) % N_DIR, np.float32(w[m])
                j = at[a]
                both, vis = wide[a], seen[a]
                both = both[size[m] + pad0: size[m] + pad0 + len0] + both[pad0 - size[m]: pad0 - size[m] + len0]
                vis = vis[size[m] + pad0: size[m] + pad0 + len0] + vis[pad0 - size[m]: pad0 - size[m] + len0]
                num += wi * both[j]
                den += wi * wi * vis[j]
            v = num / np.sqrt(den)
            up = v > top
            top[up], turn[up] = v[up], q
        return top, turn
    pad0 = int(d.max()) + 2                                              # edges of both sides added first, then read once per place
    len0 = wide.shape[1] - 2 * pad0
    at -= pad0
    k = min(4, os.cpu_count() or 2)
    with ThreadPoolExecutor(k) as pool:
        parts = list(pool.map(coarse, [range(i, N_DIR, COARSE_TURN * k) for i in range(0, COARSE_TURN * k, COARSE_TURN)]))
    top, turn = parts[0]
    for t2, u2 in parts[1:]:
        up = t2 > top
        top, turn = np.where(up, t2, top), np.where(up, u2, turn)
    # the best few places, each adjusted continuously on the sharper profiles
    fine = np.pad(gaussian_filter1d(D, FINE, axis=1), ((2, 2), (pad, pad)), mode="constant")
    fine[:2], fine[-2:] = fine[-4:-2, ::-1], fine[2:4, ::-1]                                             # direction + 180 deg = mirrored
    sn = np.pad(seen, ((2, 2), (0, 0)), mode="edge")

    def score(v):
        a = (ang + v[2]) % (2 * np.pi)
        c = v[0] * np.cos(a) + v[1] * np.sin(a)
        flip = a >= np.pi
        a, c = np.where(flip, a - np.pi, a), np.where(flip, -c, c)
        row = np.r_[a, a] / np.pi * N_DIR + 2
        col = np.r_[c + d, c - d] + h + pad
        f = map_coordinates(fine, [row, col], order=1, mode="constant")
        o = map_coordinates(sn, [row, col], order=1, mode="constant")
        ww = np.r_[w, w]
        return float((ww * f).sum() / np.sqrt(0.15 * (w ** 2).sum() + (ww ** 2 * o).sum())), f, o
    left, found = top.copy(), []
    for _ in range(6):
        j = int(np.argmax(left))
        if not np.isfinite(left[j]):
            break
        x0 = np.array([X[j], Y[j], np.pi * turn[j] / N_DIR])
        s0 = x0 + np.vstack([np.zeros(3), np.diag([4.0, 4.0, np.radians(0.5)])])
        r = minimize(lambda v: -score(v)[0], x0, method="Nelder-Mead", options=dict(initial_simplex=s0, xatol=0.01, fatol=1e-4, maxiter=250))
        found.append((-r.fun, r.x))
        left[np.hypot(X - X[j], Y - Y[j]) < 0.12 * R] = -np.inf
    found.sort(key=lambda q: -q[0])
    best, v = found[0]
    other = [f for f, u in found[1:] if np.hypot(*(u[:2] - v[:2])) > 0.06 * R]
    lead = best / max(other[0], 1e-6) if other else 2.0
    inside = np.hypot(*v[:2]) < (reach - 0.3) * R                     # at the limit of the search the true place may lie further out
    conf = float(np.clip((lead - 1.08) / 0.2, 0, 1)) if inside else 0.0
    p = v[:2].copy()
    _, f, o = score(v)
    n, bands, used = len(ang), [], []
    for i in np.argsort(d):                                                                              # the simplest plane of each direction
        a = (ang[i] + v[2]) % np.pi
        if any(min(abs(a - u), np.pi - abs(a - u)) < np.radians(1) for u in used) or o[i] + o[i + n] < 0.9 or f[i] + f[i + n] < 1.0 * (o[i] + o[i + n]):
            continue
        used.append(a)
        c = p[0] * np.cos(a) + p[1] * np.sin(a)
        along = -p[0] * np.sin(a) + p[1] * np.cos(a)
        half = np.sqrt(max(R * R - c * c, 1.0))
        bands.append(Band(float(a), float(c), float(2 * d[i]), float(f[i] + f[i + n]), np.diag([np.radians(0.1) ** 2, 0.5 ** 2]), 0.5, 0.0 if half > 1 else float(along), float(2 * half)))
    return p, conf, bands, lead


def _vertex(v, i):
    if not 0 < i < len(v) - 1:
        return 0.0
    d = v[i - 1] - 2 * v[i] + v[i + 1]
    return 0.0 if d >= 0 else float(np.clip(0.5 * (v[i - 1] - v[i + 1]) / d, -1, 1))


def _bands(P, p, most=8):
    """Directions in which both edges at the same distance from the pole are clear lines. Narrow pairs first: they belong to the
    simplest planes, which have the strongest bands."""
    n = P.shape[1]
    h, k = (n - 1) / 2, np.arange(n)
    d = np.arange(0.038 * h, 0.125 * h, 0.25)                        # half widths of 2.7 to 8.8 mrad in a 70 mrad pattern
    E = np.zeros((N_DIR, len(d)))
    sd = 1.4826 * np.median(np.abs(P[P != 0])) + 1e-9
    for i in range(N_DIR):
        t = np.pi * i / N_DIR
        c = p[0] * np.cos(t) + p[1] * np.sin(t) + h
        E[i] = np.minimum(np.interp(c + d, k, P[i], left=0, right=0), np.interp(c - d, k, P[i], left=0, right=0)) / sd
    out = []
    E0 = np.where(E > 6.5, E, 0) / d ** 1.5
    for _ in range(40):
        i, j = np.unravel_index(np.argmax(E0), E0.shape)
        if E0[i, j] <= 0 or len(out) >= most:
            break
        near = [(i + q) % N_DIR for q in range(-1, 2)]
        t = np.pi * (i + _vertex(E[near, j], 1)) / N_DIR
        E0[[(i + q) % N_DIR for q in range(-10, 11)]] = 0                                       # one band per direction (5 deg)
        t %= np.pi
        rho = p[0] * np.cos(t) + p[1] * np.sin(t)
        cov = np.diag([np.radians(0.25) ** 2, 0.5 ** 2])
        out.append(Band(float(t), float(rho), float(2 * d[j]), float(E[i, j]), cov, 0.7, float(-p[0] * np.sin(t) + p[1] * np.cos(t)), float(h)))
    return out
