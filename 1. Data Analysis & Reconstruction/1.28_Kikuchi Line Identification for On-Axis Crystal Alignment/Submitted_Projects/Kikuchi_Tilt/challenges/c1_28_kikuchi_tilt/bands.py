"""Bands, pole and uncertainty from ONE Kikuchi pattern: no other frame, no recorded angle, no training.

1. The whole camera is searched for the point with the strongest set of straight bright strips through it.
2. Around it, every straight strip is tested: mean brightness inside minus just outside. Peaks over the noise are bands.
3. Each band is then free to leave the pole: its own angle and its own sideways offset are fitted.
4. The pole is the point closest to all bands; the scatter of the bands around it gives the uncertainty (as in Cattaneo et al. 2024).
5. The band angles are compared with the calculated star of GaAs [110] to name the planes."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from pole import flatten

SCALE = 21.5                        # pixels per degree, from crystal.py
WIDTHS = (7, 10, 13, 17)            # full band widths tried, pixels (GaAs 111 is 7.4, 220 is 12, 004 is 17)
RHO = np.arange(-28, 28.5, 1.)
ZMIN, NMAX, NEAR = 5., 14, 5      # least significance of a band; most bands kept; how far from the pole a band may pass, pixels


def disc(img, c):
    """Centre and radius of the direct beam: circle through the steepest fall of brightness in 90 directions, outliers dropped. Starts from c."""
    g = gaussian_filter(img, 1.).astype(np.float32); a = np.linspace(0, 2 * np.pi, 90, endpoint=False); r = np.arange(18, 48, .5); c = np.array(c, float); A = np.c_[np.cos(a), np.sin(a), np.ones(90)]
    for _ in range(4):
        v = cv2.remap(g, (c[0] + r * np.cos(a)[:, None]).astype(np.float32), (c[1] + r * np.sin(a)[:, None]).astype(np.float32), cv2.INTER_LINEAR); e = r[np.gradient(v, axis=1).argmin(1)]; w = np.ones(90)
        for _ in range(15): s = np.linalg.lstsq(A * w[:, None], e * w, rcond=None)[0]; z = e - A @ s; w = np.clip(1 - (z / (4.7 * max(1.48 * np.median(np.abs(z)), .3))) ** 2, 0, None)
        c = c + s[:2]
    return c, s[2]


def prepare(img):
    d, w, beam = flatten(img); beam = disc(img, beam)[0]; y, x = np.indices(d.shape); r = np.hypot(x - beam[0], y - beam[1])
    m = (w * (r > 44) * (w > .25)).astype(np.float32); m[:3] = m[-3:] = 0; m[:, :3] = m[:, -3:] = 0
    return d.astype(np.float32), m, np.array(beam)


def strips(d, m, c, ang, rho=RHO, r0=14, r1=170, step=1.5):
    """Weighted sums along lines at angle ang (rad) and offset rho from c, the two halves apart -> brightness sums, weight sums (2, angles, offsets)."""
    r = np.r_[-np.arange(r0, r1, step)[::-1], np.arange(r0, r1, step)]; u = np.stack([np.cos(ang), np.sin(ang)], -1); n = np.stack([-np.sin(ang), np.cos(ang)], -1)
    X, Y = [(c[k] + rho[None, :, None] * n[:, k, None, None] + r[None, None] * u[:, k, None, None]).astype(np.float32) for k in (0, 1)]
    s = X.shape; f = lambda a: cv2.remap(a, X.reshape(s[0], -1), Y.reshape(s[0], -1), cv2.INTER_LINEAR, borderValue=0).reshape(s); M = f(m); D = f(d) * M; h = len(r) // 2
    return np.stack([D[..., :h].sum(2), D[..., h:].sum(2)]), np.stack([M[..., :h].sum(2), M[..., h:].sum(2)])


def strength(S, W, width, sd, step=1.5):
    """Significance of a strip of this width against its two margins. A half of the strip that can be seen but is not bright vetoes it."""
    k = np.abs(np.arange(-14, 15)); a = np.clip(width / 2 + .5 - k, 0, 1); b = np.clip(width / 2 + 5.5 - k, 0, 1) * np.clip(k - width / 2 - .5, 0, 1)
    g = lambda q, v: np.apply_along_axis(np.convolve, -1, q, v, "same")
    def z(S, W, least): wa, wb = g(W, a), g(W, b); n = wa * wb / (wa + wb + 1e-3); return np.where(n > least, (g(S, a) / (wa + 1e-3) - g(S, b) / (wb + 1e-3)) * np.sqrt(n * step / 4) / sd, np.nan)      # the noise is smooth over about 4 pixels
    half = z(S, W, 60 / step); both = z(S.sum(0), W.sum(0), 90 / step); return np.where(np.isnan(both) | (np.nan_to_num(half, nan=9.).min(0) < 2), -9., both)


def detect(d, m, c, sd):
    """Bands that pass near the point c: list of dict(angle, rho, width, z)."""
    ang = np.radians(np.arange(0, 180, 1.)); S, W = strips(d, m, c, ang); near = np.abs(RHO) <= NEAR
    best = np.max([strength(S, W, wd, sd)[:, near].max(1) for wd in WIDTHS], 0); out = []
    for i in np.argsort(-best):
        if best[i] < ZMIN or len(out) >= NMAX: break
        if any(abs((np.degrees(o["angle"]) - i + 90) % 180 - 90) < 6 for o in out): continue
        b = refine(d, m, c, np.radians(i), sd)
        if b and not any(abs((np.degrees(o["angle"] - b["angle"]) + 90) % 180 - 90) < 5 for o in out): out.append(b)
    return out


def refine(d, m, c, a0, sd):
    ang = a0 + np.radians(np.arange(-4, 4.1, .5)); S, W = strips(d, m, c, ang); top = None; e = np.nonzero(np.abs(RHO) <= NEAR)[0]
    for wd in WIDTHS:
        z = strength(S, W, wd, sd); q = z[:, e]; i, j = np.unravel_index(q.argmax(), q.shape); j = e[j]
        if top is None or z[i, j] > top[0]: top = (z[i, j], i, j, wd, z)
    zm, i, j, wd, z = top
    if i in (0, len(ang) - 1) or j in (e[0], e[-1]) or zm < ZMIN: return None                             # no maximum inside: not a band of this pole
    v = lambda l, o, r: np.clip((l - r) / 2 / min(l - 2 * o + r, -1e-6), -.5, .5)
    return dict(angle=ang[i] + v(z[i - 1, j], zm, z[i + 1, j]) * np.radians(.5), rho=RHO[j] + v(z[i, j - 1], zm, z[i, j + 1]), width=wd, z=float(zm))


def vote(d, m, c, sd, da, step, near):
    """Strength of the (at most 10) best bands that pass within `near` pixels of c."""
    rho = np.arange(-18, 19, 1.); S, W = strips(d, m, c, np.radians(np.arange(0, 180, da)), rho=rho, step=step); z = np.max([strength(S, W, wd, sd, step)[:, np.abs(rho) <= near].max(1) for wd in (10, 14)], 0)
    return np.sort(np.clip(np.where((z >= np.roll(z, 1)) & (z >= np.roll(z, -1)), z, 0), 0, 15))[-10:].sum()


def search(d, m, beam, sd, reach=126):
    """First poles: every place of the camera up to about 6 degrees is tried; the 12 strongest of a finer grid around the best are returned, and its lead."""
    disc = lambda R, s: np.array([(x, y) for x in range(-R, R + 1, s) for y in range(-R, R + 1, s) if np.hypot(x, y) <= R], float)
    g = disc(reach, 9); v = np.array([vote(d, m, beam + q, sd, 2., 4., 4) for q in g]); top = g[v.argmax()]; lead = v.max() / v[np.hypot(*(g - top).T) > 30].max()
    h = top + disc(24, 4); u = np.array([vote(d, m, beam + q, sd, 1., 3., 1) for q in h]); return beam + h[np.argsort(-u)[:12]], lead


def cross(B, c):
    """Point closest to all bands (weighted, outliers dropped) and its covariance from the scatter of the bands around it."""
    a = np.array([b["angle"] for b in B]); n = np.c_[-np.sin(a), np.cos(a)]; t = n @ c + np.array([b["rho"] for b in B]); w0 = np.minimum([b["z"] for b in B], 15.) ** 2; w0 = w0 / w0.max(); w = w0.copy()
    for _ in range(20):
        H = np.linalg.inv((n * w[:, None]).T @ n + 1e-6 * np.eye(2)); p = H @ (n * w[:, None]).T @ t; e = t - n @ p; s = max(1.48 * np.median(np.abs(e)), .7); w = w0 * np.clip(1 - (e / (4.7 * s)) ** 2, 0, None) ** 2
    k = w > 1e-3
    if k.sum() < 3: return p, np.eye(2) * 1e4, e, k
    return p, H @ ((n * (w * w)[:, None]).T @ n) @ H * (w * e * e).sum() / w.sum() * k.sum() / (k.sum() - 2), e, k


def fit(d, m, c, sd, rounds=8):
    """From a first pole to the pole: find the bands, cross them, repeat. Support = summed strength of the bands that pass within about 2 pixels."""
    for k in range(rounds):
        B = detect(d, m, c, sd)
        if len(B) < 4: return None
        p, C, e, use = cross(B, c); step = np.hypot(*(p - c)); c = p
        if step < .3: break
    return dict(pole=p, cov=C, bands=B, used=use, resid=e, support=sum(min(b["z"], 15) * np.exp(-(v / 2) ** 2) for b, v in zip(B, e)))


def solve(img, start=None):
    """-> dict: pole (x, y), beam, cov (pixels^2), bands, used, resid, support, lead (strength of the first pole over any other place)."""
    d, m, beam = prepare(img); y, x = np.indices(d.shape); r = np.hypot(x - beam[0], y - beam[1]); sd = np.sqrt((d * d * m)[r > 60].sum() / max(m[r > 60].sum(), 1))
    starts, lead = search(d, m, beam, sd) if start is None else ([np.array(start, float)], np.nan); R = [q for q in (fit(d, m, s, sd) for s in starts) if q]
    if not R: return dict(beam=beam, lead=lead, pole=starts[0], cov=np.eye(2) * 1e4, bands=[], used=np.zeros(0, bool), resid=np.zeros(0), support=0.)
    return dict(max(R, key=lambda q: q["support"]), beam=beam, lead=lead)


PLANES = dict([("004", 0.), ("2-20", 90.)] + [(n % s, (1 if s == "" else -1) * np.degrees(np.arctan2(h * 2 ** .5, l))) for n, h, l in (("%s(1-11)", 1, 1), ("%s(1-13)", 1, 3), ("%s(2-24)", 1, 2), ("%s(3-31)", 3, 1), ("%s(1-15)", 1, 5)) for s in ("", "~")])
# trace of each plane of the zone [110], as an angle from (004). "~" is its mirror image, for example (-111) for (1-11): the star is symmetric, so the two cannot be told apart.


def name(q):
    """Rotation of the calculated star that fits the band angles best, and the plane of each band ("?" if none within 2.5 degrees)."""
    a = np.array([np.degrees(b["angle"]) for b in q["bands"]]); z = np.array([min(b["z"], 15) for b in q["bands"]]); k = list(PLANES); v = np.array([PLANES[i] for i in k]); off = lambda r: (a[:, None] - v[None] - r + 90) % 180 - 90
    R = np.arange(0, 180, .25); c = [(z * np.minimum(np.abs(off(r)).min(1), 4) ** 2).sum() for r in R]; r = R[int(np.argmin(c))]; o = off(r); j = np.abs(o).argmin(1); e = np.abs(o).min(1)
    return dict(rotation=float(r), names=[k[i] if x < 2.5 else "?" for i, x in zip(j, e)], rms=float(np.sqrt((e[e < 2.5] ** 2).mean())) if (e < 2.5).any() else np.nan)


def total(q):
    """Uncertainty of the pole-to-beam distance, per axis, degrees: scatter of the bands, beam centre (1.5 pixels), scale (3 %)."""
    s = np.sqrt(np.trace(q["cov"]) / 2) / SCALE; return float(np.sqrt(s ** 2 + (1.5 / SCALE) ** 2 + (.03 * np.hypot(*(q["pole"] - q["beam"])) / SCALE) ** 2))


def accepted(q):
    """Answer only when at least 5 strong bands (support 50) cross within 0.035 degrees and their angles are those of the [110] star.
    The first two limits were set on the recorded frames, the third on the first set of simulated patterns; all are tested on the second set."""
    if q["used"].sum() < 5 or q["support"] < 50 or np.sqrt(np.trace(q["cov"]) / 2) / SCALE > .035: return False
    m = name(q); return bool(m["rms"] < 1.2 and m["names"].count("?") <= 1)


def rough(q):
    """Not accepted, but bands were found (fit needs at least 4): the DIRECTION of the tilt to make can be followed once, then look again. The distance is not reliable."""
    return bool(not accepted(q) and len(q["bands"]) >= 4)


if __name__ == "__main__":
    import sys
    from data import read
    q = solve(read(sys.argv[1]).astype(np.float32)); p = (q["pole"] - q["beam"]) / SCALE; print("pole %.2f deg right, %.2f deg down of the beam, +- %.2f per axis. %s" % (*p, total(q), "Accepted." if accepted(q) else "NOT ACCEPTED. Rough first move only: go that way, then look again." if rough(q) else "NOT ACCEPTED: no answer."))
    for b, n in zip(q["bands"], name(q)["names"] if q["bands"] else []): print("band %-8s at %5.1f deg, strength %.0f" % (n, np.degrees(b["angle"]) % 180, b["z"]))
