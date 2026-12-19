"""Line-edge roughness of the instrument's image model, and how to take it out of a position.

PUBLIC-SIM. The image pass of the simulator displaces its lookup near every edge by a noise field that is fixed to the
specimen ("line-edge roughness": straight walls look wavy, a sphere looks lumpy):

    image(q) = ideal(q + warp(q))        where an edge is within a few pixels of q
    warp(q) = 2 * sum_k wk * amp * 0.6^k * (vn(q / lam_k), -vn(q / lam_k + 31.7)),   lam_k = lam / 2^k, k = 0..3

``vn`` is value noise on an integer lattice (period 289) whose hash is the same for every specimen except for one
integer offset per axis, ``off = (ox, oz)`` in 0..288, drawn with the specimen. ``amp`` and ``lam`` belong to the kind
of specimen (``EDGE``); ``wk`` fades an octave out when its wavelength falls under three pixels, and nothing is
displaced at all when the pixel is coarser than 7.3 * amp.

The field moves a 0.5 um particle by 10 to 20 nm as a whole, so the outline's center is that far from the true center
whatever the estimator. It is the same field that bends every straight wall in the frame, and those walls are long:
``find_offset`` reads ``off`` from them (a matched filter over all 289 x 289 offsets, one FFT), ``warp`` then gives the
displacement at any point, and a point seen at q belongs at q + warp(q).
"""
from __future__ import annotations

import math

import numpy as np

EDGE = {"soimems": (0.03, 0.5), "asic": (0.01, 0.125), "metalens": (0.008, 0.125), "photonic": (0.008, 0.125)}
N = 289
OCTAVES = 4
SHIFT_Z = 31.7                    # the second component of the field reads the lattice this far along both axes


def _lattice() -> np.ndarray:
    """The hash at every lattice cell, in the shader's single precision: where the permutation lands on a multiple
    of 41 the product with 0.0243902439 is within one rounding step of an integer, and ``fract`` of it is 0 for
    123, 205 and 246 but just under 1 for 41, 82, 164 and 287. Double precision gets one cell in a hundred wrong."""
    f = np.float32
    i = np.arange(N, dtype=np.float32)

    def perm(x):
        return np.mod((f(34.0) * x + f(1.0)) * x, f(289.0))
    v = (perm(perm(i[:, None]) + i[None, :]) * f(0.0243902439)).astype(np.float32)
    return (v - np.floor(v)).astype(np.float64) - 0.5


HT = _lattice()                   # HT[cx, cz]: the hash at lattice cell (cx, cz) for off = (0, 0), minus its mean
_HT_F = np.fft.rfft2(HT)


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def octaves(amp: float, lam: float, pix: float) -> list[tuple[float, float]]:
    """(weight [um], wavelength [um]) of the octaves that the image pass applies at pixel size ``pix`` [um]."""
    if amp * 2.2 / pix <= 0.3:
        return []
    out, a, l = [], amp, lam
    for _ in range(OCTAVES):
        wk = _smoothstep(pix, 3.0 * pix, l)
        if wk > 0.001:
            out.append((wk * a, l))
        l *= 0.5
        a *= 0.6
    return out


def _cells(q):
    i = np.floor(q)
    f = q - i
    return i.astype(np.int64), f * f * (3.0 - 2.0 * f)


def _vn(qx, qz, off) -> np.ndarray:
    ix, ux = _cells(qx)
    iz, uz = _cells(qz)
    ax, bx = np.mod(ix + off[0], N), np.mod(ix + 1 + off[0], N)
    az, bz = np.mod(iz + off[1], N), np.mod(iz + 1 + off[1], N)
    return (HT[ax, az] * (1 - ux) + HT[bx, az] * ux) * (1 - uz) + (HT[ax, bz] * (1 - ux) + HT[bx, bz] * ux) * uz


def warp(x, z, off, amp: float, lam: float, pix: float) -> tuple[np.ndarray, np.ndarray]:
    """Displacement [um] of the lookup at specimen points (x, z) [um]: what is seen there belongs at (x, z) + warp."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    wx, wz = np.zeros_like(x), np.zeros_like(z)
    for a, l in octaves(amp, lam, pix):
        wx += a * _vn(x / l, z / l, off)
        wz += a * _vn(x / l + SHIFT_Z, z / l + SHIFT_Z, off)
    return 2.0 * wx, -2.0 * wz


def _stamp(x, z, gx, gz, amp: float, lam: float, pix: float) -> np.ndarray:
    """S[cx, cz] with sum_i (gx_i, gz_i) . warp_i(off) = sum_c S[c] HT[c + off] for every offset."""
    S = np.zeros((N, N))
    for a, l in octaves(amp, lam, pix):
        for g, sh, sign in ((gx, 0.0, 2.0), (gz, SHIFT_Z, -2.0)):
            if g is None:
                continue
            ix, ux = _cells(x / l + sh)
            iz, uz = _cells(z / l + sh)
            for dx, dz, w in ((0, 0, (1 - ux) * (1 - uz)), (1, 0, ux * (1 - uz)), (0, 1, (1 - ux) * uz), (1, 1, ux * uz)):
                np.add.at(S, (np.mod(ix + dx, N), np.mod(iz + dz, N)), sign * a * w * g)
    return S


def find_offset(x, z, rx, rz, amp: float, lam: float, pix: float, part=None) -> dict:
    """The specimen's lattice offset from points on edges that are straight (or round) on the specimen.

    ``x, z``: where the edge points are seen [um]. ``rx, rz``: how far each one is seen from the straight edge, as a
    vector along the edge's normal [um] (for a wall along x: rx = 0 or None, rz = z - fitted line). The true offset
    makes ``warp`` the opposite of that: the filter is sum_i r_i . warp_i(off), most negative at the truth.

    Returns ``off``; the filter's z-score there (``z``), at the best of its kin (``z_kin``) and at the best offset that
    is no kin (``z_next``); and ``gain``, the fraction of the residual's energy that the field explains (1 = all).
    Kin: the offsets (ox + 17 k, oz + 17 m) with k + m = 12 j (mod 17) give the same lattice plus the constant -j / 41
    (17 * 12 = 5 * 41 - 1), wrapped; a wall's wiggles tell them apart only at the wrapped cells, and for a position
    they differ by 3 nm per step of j on the roughest specimen.

    ``part``: a label per point that splits the points into sets on different edges (the two walls of a slot). The
    offset is still the one that fits all points best; ``z_parts`` gives each set's own z-score at it and
    ``z_parts_next`` at the best offset that is no kin. A wrong offset that wins on the sum by chance has an ordinary
    score in at least one set, so "every set agrees" is a test that the sum's score alone cannot give (see ``clear``).
    """
    x, z = np.asarray(x, float), np.asarray(z, float)
    rx = None if rx is None else np.asarray(rx, float)
    rz = None if rz is None else np.asarray(rz, float)
    labels = [None] if part is None else list(np.unique(part))
    Cs = []
    for lab in labels:
        m = slice(None) if lab is None else (np.asarray(part) == lab)
        S = _stamp(x[m], z[m], None if rx is None else rx[m], None if rz is None else rz[m], amp, lam, pix)
        Cs.append(np.fft.irfft2(np.conj(np.fft.rfft2(S)) * _HT_F, s=(N, N)))
    C = Cs[0].copy() if len(Cs) == 1 else np.sum(Cs, axis=0)
    k = int(np.argmin(C))
    off = canonical((k // N, k % N))
    mean, sd = float(C.mean()), float(C.std()) or 1.0
    best = float(C.ravel()[k])
    zp = [float((Ci.ravel()[k] - Ci.mean()) / (Ci.std() or 1.0)) for Ci in Cs]
    C[(off[0] + 17 * _K17) % N, (off[1] - 17 * _K17) % N] = np.inf          # the same field under another name
    z_kin = (float(C[(off[0] + 17 * _K17[:, None]) % N, (off[1] + 17 * _K17[None, :]) % N].min()) - mean) / sd
    C[(off[0] + 17 * _K17[:, None]) % N, (off[1] + 17 * _K17[None, :]) % N] = np.inf
    k2 = int(np.argmin(C))
    wx, wz = warp(x, z, off, amp, lam, pix)
    r2 = (0.0 if rx is None else float(np.sum(rx ** 2))) + (0.0 if rz is None else float(np.sum(rz ** 2)))
    left = (0.0 if rx is None else float(np.sum((rx + wx) ** 2))) + (0.0 if rz is None else float(np.sum((rz + wz) ** 2)))
    out = {"off": off, "z": (best - mean) / sd, "z_kin": z_kin, "z_next": (float(C.ravel()[k2]) - mean) / sd,
           "gain": 1.0 - left / r2 if r2 > 0 else 0.0, "n": int(len(x))}
    if part is not None:
        out["z_parts"] = zp
        out["z_parts_next"] = [float((Ci.ravel()[k2] - Ci.mean()) / (Ci.std() or 1.0)) for Ci in Cs]
    return out


_K17 = np.arange(17)


def canonical(off) -> tuple[int, int]:
    """One name for each field: the permutation satisfies perm(x + 17 k) = perm(x) + 17 k (mod 289), so the offsets
    (ox + 17 k, oz - 17 k) all give the same lattice. The name with ox < 17 is used."""
    k = int(off[0]) // 17
    return int(off[0]) - 17 * k, (int(off[1]) + 17 * k) % N


def unwarp(x, z, off, amp: float, lam: float, pix: float) -> tuple[np.ndarray, np.ndarray]:
    """Where points seen at (x, z) are on the specimen."""
    wx, wz = warp(x, z, off, amp, lam, pix)
    return np.asarray(x, float) + wx, np.asarray(z, float) + wz


def seed_offset(seed: int) -> tuple[int, int]:
    """The offset the local page draws for a seed (for tests against the local page; a server never tells its seed)."""
    def imul(a, b):
        return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF
    s = (imul(seed, 2654435761) ^ imul(0x7E3, 40503)) & 0xFFFFFFFF
    out = []
    for _ in range(3):
        s = (s + 0x6D2B79F5) & 0xFFFFFFFF
        t = imul(s ^ (s >> 15), 1 | s)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & 0xFFFFFFFF) ^ t
        out.append(int(((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296 * N))
    return canonical((out[0], out[2]))


def wall_traces(img: np.ndarray, pix: float, min_len: float = 0.6, half_px: int | None = None, step: int = 2,
                skip: tuple[float, float, float] | None = None) -> list[dict]:
    """Bright lines that run along the image rows (the rims of walls along x), one sub-pixel row per column.

    Returns, per line, ``u`` (columns), ``v`` (rows, float) and ``r`` (v minus the line fitted through them, pixels).
    ``skip = (u, v, radius_px)``: columns within the radius of that point are left out (the target's own outline).
    """
    from scipy import ndimage as ndi
    H, W = img.shape
    a = img.astype(np.float32)
    rowmed = np.median(a[:, ::4], axis=1)
    base = float(np.median(rowmed))
    sd = 1.4826 * float(np.median(np.abs(rowmed - base))) + 1e-6
    hp = half_px or int(max(8, math.ceil(0.11 / pix)))
    sm = ndi.gaussian_filter1d(rowmed, 2.0)
    rows = [int(v) for v in range(hp + 2, H - hp - 2) if sm[v] == sm[max(0, v - hp): v + hp + 1].max() and sm[v] > base + 6 * sd]
    out = []
    g = ndi.gaussian_filter(a, (1.0, 1.5))
    for v0 in rows:
        us = np.arange(2, W - 2, step)
        band = g[v0 - hp: v0 + hp + 1][:, us]
        floor = np.percentile(band, 30, axis=0)
        w = np.clip(band - floor - 0.35 * (band.max(axis=0) - floor), 0, None)
        ok = w.sum(axis=0) > 0
        vv = (w * np.arange(v0 - hp, v0 + hp + 1)[:, None]).sum(axis=0) / np.where(ok, w.sum(axis=0), 1)
        if skip is not None:
            ok &= ~((np.abs(us - skip[0]) < skip[2]) & (abs(v0 - skip[1]) < skip[2] + hp))
        us, vv = us[ok], vv[ok]
        if len(us) * step * pix < min_len:
            continue
        keep = np.ones(len(us), bool)
        for _ in range(3):
            c = np.polyfit(us[keep], vv[keep], 1)
            r = vv - np.polyval(c, us)
            s = 1.4826 * np.median(np.abs(r[keep])) + 0.05
            keep = np.abs(r) < 4.0 * s
        if keep.sum() * step * pix < min_len:
            continue
        out.append({"u": us[keep].astype(float), "v": vv[keep], "r": r[keep], "row": v0, "slope": float(c[0])})
    return out


def circle_fit(x, y, w=None) -> tuple[float, float, float]:
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x * x + y * y
    if w is not None:
        A, b = A * w[:, None], b * w
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(c[0]), float(c[1]), math.sqrt(max(float(c[2] + c[0] ** 2 + c[1] ** 2), 0.0))


def robust_circle(x, y, floor: float) -> tuple[float, float, float]:
    """Circle through the points, outliers weighted down (Cauchy weights at 2.5 robust sd; ``floor`` in the units of x)."""
    w = np.ones(len(x))
    for _ in range(4):
        cx, cy, r = circle_fit(x, y, w)
        res = np.hypot(x - cx, y - cy) - r
        s = 1.4826 * float(np.median(np.abs(res))) + floor
        w = 1.0 / (1.0 + (res / (2.5 * s)) ** 2)
    return cx, cy, r


def outline_points(img: np.ndarray, u0: float, v0: float, pix: float, d_um: float, level: float = 0.5, sm: float = 0.7,
                   n: int = 72) -> np.ndarray:
    """Points (u, v) on a particle's outline: along ``n`` rays from (u0, v0), where the signal has fallen to ``level``
    of the ray's brightest point (the rim), outside it. This is the sphere's silhouette to 3 nm in the in-lens image
    (measured on the local page, 0.3 to 0.7 um particles), and it is the edge that the roughness displaces."""
    from scipy import ndimage as ndi
    H, W = img.shape
    hw = int(math.ceil((0.5 * d_um + 0.25) / pix)) + 2
    a0, b0 = int(round(v0)) - hw, int(round(u0)) - hw
    if a0 < 0 or b0 < 0 or a0 + 2 * hw + 1 > H or b0 + 2 * hw + 1 > W:
        return np.zeros((0, 2))
    w = img[a0: a0 + 2 * hw + 1, b0: b0 + 2 * hw + 1].astype(np.float64)
    w = ndi.gaussian_filter(w - np.median(w, axis=1)[:, None], sm)
    cx, cy = u0 - b0, v0 - a0
    step = 0.2
    rr = np.arange(0.15 * d_um / pix, (0.5 * d_um + 0.22) / pix, step)
    th = 2.0 * np.pi * np.arange(n) / n
    prof = ndi.map_coordinates(w, [cy + rr[None, :] * np.sin(th)[:, None], cx + rr[None, :] * np.cos(th)[:, None]], order=1, mode="nearest")
    pts = []
    for k in range(n):
        p = prof[k]
        j = int(np.argmax(p))
        if p[j] <= 0:
            continue
        idx = np.nonzero(p[j:] < level * p[j])[0]
        if len(idx) == 0:
            continue
        i = j + int(idx[0])
        r = rr[i - 1] + step * (p[i - 1] - level * p[j]) / max(p[i - 1] - p[i], 1e-9)
        pts.append((cx + r * math.cos(th[k]) + b0, cy + r * math.sin(th[k]) + a0))
    return np.array(pts) if pts else np.zeros((0, 2))


def outline_circle(img: np.ndarray, u0: float, v0: float, pix: float, d_um: float, iters: int = 3) -> np.ndarray:
    """``outline_points`` with the rays' origin moved to the fitted center ``iters`` times. Empty when it fails."""
    u, v = u0, v0
    pts = np.zeros((0, 2))
    for _ in range(iters):
        pts = outline_points(img, u, v, pix, d_um)
        if len(pts) < 24:
            return np.zeros((0, 2))
        u, v, _ = robust_circle(pts[:, 0], pts[:, 1], 0.05)
    return pts


def frame_offset(f, kind: str, skip_xz: tuple[float, float] | None = None, skip_um: float = 1.0) -> dict | None:
    """The specimen's offset from the wall rims of frame ``f`` (a ``scope.Frame`` at rot 0, walls along x), or None
    when the frame has no usable rim. ``skip_xz``: the target, left out with ``skip_um`` around it."""
    amp, lam = EDGE[kind]
    if not octaves(amp, lam, f.pix):
        return None
    skip = None
    if skip_xz is not None:
        us, vs = f.uv(*skip_xz)
        skip = (float(us), float(vs), skip_um / f.pix)
    tr = wall_traces(f.img, f.pix, skip=skip)
    if not tr:
        return None
    U, V = np.concatenate([t["u"] for t in tr]), np.concatenate([t["v"] for t in tr])
    X, Z = f.xz(U, V)
    fo = find_offset(X, Z, None, np.concatenate([t["r"] for t in tr]) * f.pix, amp, lam, f.pix)
    fo["walls"] = len(tr)
    return fo


def clear(fo: dict | None, z_max: float = -5.8, margin: float = 1.2, gain: float = 0.0, parts: float | None = None) -> bool:
    """Is the offset of ``find_offset`` to be used? The defaults ask for an offset beyond doubt: no offset that is no
    kin comes near it (noise alone reaches -4.7 over the 83 521 offsets), and the field explains a part of the wiggles.

    ``parts``: with ``find_offset(part=...)``, every set of points must also score below this on its own. That is a
    second, independent test, and with it the sum's score may be weaker (``z_max``, ``margin``): on the two walls of
    a pad slot the found offset was the true one in 48 of 48 local runs with scores from -5.2 to -8.8 (weaker wall
    -3.1 to -5.8), and the cost of leaving a true field unused there is larger than that of using a wrong one."""
    if fo is None or not (fo["z"] < z_max and fo["z"] < fo["z_next"] - margin and fo["gain"] > gain):
        return False
    return parts is None or ("z_parts" in fo and max(fo["z_parts"]) < parts)


def particle_center(f, u0: float, v0: float, d_um: float, off, kind: str) -> dict | None:
    """Center [um] of the round particle seen near pixel (u0, v0) of frame ``f``, with the roughness taken out of its
    outline: outline points -> specimen -> + warp -> circle. None when the outline is not found."""
    amp, lam = EDGE[kind]
    pts = outline_circle(f.img, u0, v0, f.pix, d_um)
    if len(pts) < 24:
        return None
    X, Z = f.xz(pts[:, 0], pts[:, 1])
    c0 = robust_circle(X, Z, 0.002)
    xu, zu = unwarp(X, Z, off, amp, lam, f.pix)
    c1 = robust_circle(xu, zu, 0.002)
    res0 = np.hypot(X - c0[0], Z - c0[1]) - c0[2]
    res1 = np.hypot(xu - c1[0], zu - c1[1]) - c1[2]
    return {"x": c1[0], "z": c1[1], "d": 2.0 * c1[2], "x_seen": c0[0], "z_seen": c0[1], "n": int(len(pts)),
            "rms_seen": float(np.sqrt(np.mean(res0 ** 2))), "rms": float(np.sqrt(np.mean(res1 ** 2)))}
