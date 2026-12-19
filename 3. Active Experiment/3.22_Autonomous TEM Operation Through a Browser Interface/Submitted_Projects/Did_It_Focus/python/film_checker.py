"""Film checker: reads focus and astigmatism from thin amorphous carbon film (Thon rings). Image only.

measure_pair  simulator tuning: two images a known focus nudge apart, faults up to about 120 nm.
survey        one real or simulated image, faults up to 800 nm. Finds the film by itself. It cannot tell over- from
              under-focus, because one image does not contain that information."""
import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation
LAM, CS = 2.5079e-3, 1.0e6      # nm: 200 kV wavelength, spherical aberration 1 mm
NQ, NT = 80, 24
def film_window(im):
    s = gaussian_filter(im, 8); lo, hi = np.percentile(s, [5, 95])
    gold = binary_dilation(s < (lo + hi) / 2, iterations=10) if hi - lo > .12 * abs(hi) else np.zeros(im.shape, bool)
    n = im.shape[0]; h = np.hanning(n + 2)[1:-1]; taper = np.minimum(1, 4 * h)
    return gaussian_filter((~gold).astype(float), 6) * np.outer(taper, taper)
def polar_power(im, dx, qlo=1.2, qhi=6.5):
    im = np.asarray(im, float); w = film_window(im); m = (im * w).sum() / w.sum()
    P = np.abs(np.fft.fft2((im / m - 1) * w)) ** 2 / (w ** 2).sum()
    fy, fx = np.meshgrid(np.fft.fftfreq(im.shape[0], dx), np.fft.fftfreq(im.shape[1], dx), indexing="ij")
    q, t = np.hypot(fx, fy), np.mod(np.arctan2(fy, fx), np.pi)
    ok = (q > qlo) & (q < qhi)
    i = ((q[ok] - qlo) / (qhi - qlo) * NQ).astype(int).clip(0, NQ - 1) * NT + (t[ok] / np.pi * NT).astype(int).clip(0, NT - 1)
    c = np.bincount(i, minlength=NQ * NT); p = np.bincount(i, P[ok], NQ * NT)
    Q = np.bincount(i, q[ok], NQ * NT); T = np.bincount(i, t[ok], NQ * NT); g = c > 0
    return p[g] / c[g], c[g].astype(float), Q[g] / c[g], T[g] / c[g]
def design(Q):
    u = (Q - Q.mean()) / np.ptp(Q) * 2
    return np.stack([np.ones_like(u), u, u**2, u**3]), np.stack([np.exp(-(Q / s) ** 2) for s in (1.5, 2.5, 4., 7.)])
def misfit(par, p, wt, Q, T, B, E):
    c1, ax, ay = par
    chi = np.pi * LAM * (c1 + ax * np.cos(2 * T) + ay * np.sin(2 * T)) * Q**2 + .5 * np.pi * CS * LAM**3 * Q**4
    X = np.concatenate([B, E * np.sin(chi) ** 2]); XW = X * wt
    k = np.linalg.solve(XW @ X.T + 1e-9 * np.eye(len(X)) * np.trace(XW @ X.T), XW @ p)
    r = p - k @ X; return float((wt * r * r).sum())
def measure(im, dx, c_range=(-220, 81), a_max=120):
    p, n, Q, T = polar_power(im, dx); B, E = design(Q)
    sm = np.array([np.average(p[abs(Q - q) < .25], weights=n[abs(Q - q) < .25]) for q in Q]); wt = n / sm**2
    base = misfit((0, 0, 0), p, wt, Q, T, B, E * 0 + 1e-12)
    A = np.arange(-a_max, a_max + 1, 20)
    res = sorted((misfit((c, x, y), p, wt, Q, T, B, E), c, x, y) for c in range(*c_range, 10) for x in A for y in A if x*x + y*y <= a_max**2)
    best = None
    for r in res[:6]:
        cur, v = np.array(r[1:], float), r[0]
        for step in (8, 4, 2, 1):
            moved = True
            while moved:
                moved = False
                for d in range(3):
                    for sg in (-step, step):
                        c = cur.copy(); c[d] += sg; f = misfit(c, p, wt, Q, T, B, E)
                        if f < v: v, cur, moved = f, c, True
        if best is None or v < best[0]: best = (v, cur)
    v, c = best
    return dict(defocus=c[0], a1x=c[1], a1y=c[2], astig=float(np.hypot(c[1], c[2])), evidence=float(1 - v / base))

def measure_pair(im1, im2, dx, nudge, c_range=(-220, 81), a_max=120):
    """Joint fit of two images taken before and after a known focus nudge (nm). Returns the state at image 1."""
    S = []
    for im, d in ((im1, 0.), (im2, nudge)):
        p, n, Q, T = polar_power(im, dx); B, E = design(Q)
        sm = np.array([np.average(p[abs(Q - q) < .25], weights=n[abs(Q - q) < .25]) for q in Q]); wt = n / sm**2
        S.append((d, p, wt, Q, T, B, E, misfit((0, 0, 0), p, wt, Q, T, B, E * 0 + 1e-12)))
    def f(c): return sum(misfit((c[0] + s[0], c[1], c[2]), *s[1:7]) / s[7] for s in S) / len(S)
    A = np.arange(-a_max, a_max + 1, 20)
    res = sorted((f((c, x, y)), c, x, y) for c in range(*c_range, 10) for x in A for y in A if x*x + y*y <= a_max**2)
    sol = []
    for r in res[:12]:
        cur, v = np.array(r[1:], float), r[0]
        for step in (8, 4, 2, 1):
            moved = True
            while moved:
                moved = False
                for d in range(3):
                    for sg in (-step, step):
                        c = cur.copy(); c[d] += sg; w = f(c)
                        if w < v: v, cur, moved = w, c, True
        sol.append((v, *cur))
    sol.sort(); v, c, x, y = sol[0]
    return dict(defocus=c, a1x=x, a1y=y, astig=float(np.hypot(x, y)), evidence=float(1 - v))


# ---------------------------------------------------------------- one image, wide range
N, HALF_PX = 1024, 70
def film_tiles(im, dx, size_nm=12.0, keep=8):
    """Pick film by rule: bright, even tiles with no crystal spots. Skips the caption and scale-bar corners."""
    M = int(min(N, size_nm / dx)); st = max(1, M // 3); H, W = im.shape; c = []
    yy, xx = np.mgrid[:M, :M] / M
    for y in range(0, H - M + 1, st):
        for x in range(0, W - M + 1, st):
            if y + M > .94 * H and (x < .12 * W or x + M > .86 * W): continue
            t = im[y:y + M, x:x + M]; s = t[::4, ::4]; low = gaussian_filter(s, .35 / dx / 4)
            P = np.abs(np.fft.fft2((t - t.mean()) * np.outer(np.hanning(M), np.hanning(M)))) ** 2
            f = np.fft.fftfreq(M, dx); q = np.hypot(*np.meshgrid(f, f, indexing="ij")); ring = (q > 1.7) & (q < 6); b = (q[ring] / .25).astype(int)
            med = np.array([np.median(P[ring][b == j]) if (b == j).any() else 1 for j in range(b.max() + 1)])
            c.append((y, x, t.mean(), low.std() / t.mean(), (P[ring] / med[b]).max()))
    a = np.array(c); rank = lambda v: np.argsort(np.argsort(v)) / len(v)
    score = rank(-a[:, 2]) + rank(a[:, 3]) + 2 * rank(a[:, 4]); best = np.argsort(score)[:keep]
    return [(int(a[i, 0]), int(a[i, 1])) for i in best], M
def tile_power(im, dx, spots, M):
    w = np.outer(np.hanning(M), np.hanning(M)); fr = 1 / (N * dx); out = []
    for y, x in spots:
        t = im[y:y + M, x:x + M]; t = (t - t.mean()) / t.mean(); p = np.abs(np.fft.fftshift(np.fft.fft2(t * w, (N, N)))) ** 2
        out.append(p[N // 2 - HALF_PX:N // 2 + HALF_PX + 1, N // 2 - HALF_PX:N // 2 + HALF_PX + 1])
    return np.mean(out, 0), fr
def survey(im, dx, cs=1.0e6, spots=None, M=None):
    im = np.asarray(im, np.float32)
    if spots is None: spots, M = film_tiles(im, dx)
    P, fr = tile_power(im, dx, spots, M); y0, x0 = np.mgrid[-HALF_PX:HALF_PX + 1, -HALF_PX:HALF_PX + 1]
    Q = np.hypot(x0, y0) * fr; T = np.arctan2(-y0, x0); sel = (Q > .45) & (Q < 3.6) & (y0 <= 0); q, th = Q[sel], T[sel]; c2, s2 = np.cos(2 * th), np.sin(2 * th)
    u = (q - q.mean()) / 1.6; pol = np.stack([u ** i for i in range(6)]); Qb, _ = np.linalg.qr(np.concatenate([pol, pol[:4] * c2, pol[:4] * s2]).T)
    env = np.stack([np.exp(-(q / s) ** 2) for s in (.9, 1.6, 2.6, 5)]); y = np.log(P[sel]); y = y - Qb @ (Qb.T @ y); yy = y @ y
    def score(c, ax, ay):
        f = c + ax * c2 + ay * s2; chi = np.pi * LAM * f * q * q + .5 * np.pi * cs * LAM ** 3 * q ** 4 + .07
        blur = np.exp(-.5 * (2 * np.pi * 2 * LAM * np.hypot(f + cs * LAM ** 2 * q * q, np.hypot(ax, ay)) * q * .55 / (M * dx)) ** 2)
        X = env * (np.cos(2 * chi) * blur); X = X - (X @ Qb) @ Qb.T; G = X @ X.T; b = X @ y
        return float(b @ np.linalg.solve(G + np.eye(4) * 1e-6 * np.trace(G), b) / yy)
    res = sorted(((score(c, A * np.cos(p), A * np.sin(p)), c, A * np.cos(p), A * np.sin(p)) for c in range(-800, 801, 25) for A in range(0, 801, 40)
                  for p in (np.arange(0, 180, 12) * np.pi / 90 if A else [0])), reverse=True)[:8]
    sol = []
    for r in res:
        cur, v = np.array(r[1:], float), r[0]
        for st in (16, 8, 4, 2, 1):
            moved = True
            while moved:
                moved = False
                for d in range(3):
                    for sg in (-st, st):
                        z = cur.copy(); z[d] += sg; w = score(*z)
                        if w > v: v, cur, moved = w, z, True
        sol.append((v, *cur))
    v, c, ax, ay = max(sol)
    if ay < 0 and abs(c) < 400: c, ax, ay = -c, -ax, -ay                    # show the two equivalent answers one way round
    return dict(defocus_size=abs(c), astig=float(np.hypot(ax, ay)), axis=float(np.degrees(np.arctan2(ay, ax)) / 2), evidence=v, spots=spots, tile=M)
