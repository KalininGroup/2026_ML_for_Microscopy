"""Alignment of the electron column from the read-outs and from image sharpness.

1. Source, aperture and stigmator centre: the panel shows three meters (transmitted current, image swing when the
   focus wobbles, image shift when the stigmator is modulated). Each depends on its own pair of knobs, so the three
   are solved together from four known steps.
2. Focus and stigmator: sharpness of real images, see focus_stig().
"""
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.special import j1

POOL = ThreadPoolExecutor(2)
K_TILT, K_SHIFT = 16.67, 10.0     # ln(transmission) = -K * offset^2, measured once in the sandbox


def meters(m):
    m.wait(0.12)                      # the panel texts refresh about every 0.1 s
    p = m.ro["panel"]

    def num(t):
        g = re.search(r"≈\s*([\d.]+)", t)
        return float(g.group(1)) if g else np.nan
    return np.log(max(m.ro["gunTransmission"], 1e-12)), num(p["apMeta"]), num(p["scMeta"])


def trilaterate(pts, dist):
    """Centre (x, y) and scale k such that k * |p - centre| = reading."""
    pts, dist = np.array(pts), np.array(dist)
    best = None
    for x0 in ((0.2, 0.2), (-0.2, 0.2), (0.2, -0.2), (-0.2, -0.2), (0, 0)):
        r = least_squares(lambda q: q[2] * np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]) - dist,
                          [*x0, max(dist.max(), .1) / .4], bounds=([-1, -1, 0], [1, 1, np.inf]))
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def align(m, check=True, again=False):
    """Centre source tilt, source shift, aperture and stigmator. About 6 actions, under 1 simulated second."""
    mag = m.c["mag"]
    ka, kb = ("gtX", "gtY"), ("gsX", "gsY")
    P0 = {k: m.c[k] for k in ka + kb}
    steps = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]
    d, da = 0.12, 0.35
    rows = []
    for i, (ux, uy) in enumerate(steps):
        # tilt and shift must not move together: tilt moves in steps 1-2, shift in steps 3-4
        t = (ux, uy) if i < 3 else (0, 0)
        s = (-ux, -uy) if i >= 3 else (0, 0)
        v = {"gtX": P0["gtX"] + d * t[0], "gtY": P0["gtY"] + d * t[1],
             "gsX": P0["gsX"] + d * s[0], "gsY": P0["gsY"] + d * s[1],
             "apX": da * ux, "apY": da * uy, "scX": da * ux, "scY": da * uy}
        m.set(**v)
        rows.append((*meters(m), da * ux, da * uy))
    R = np.array(rows)
    L = R[:, 0]
    off = [((L[1] - L[0]) / K_TILT + d * d) / (2 * d), ((L[2] - L[0]) / K_TILT + d * d) / (2 * d),
           ((L[3] - L[0]) / K_SHIFT + d * d) / (2 * d), ((L[4] - L[0]) / K_SHIFT + d * d) / (2 * d)]
    v = {k: float(P0[k] + o) for k, o in zip(ka + kb, off)}
    pa, ra, ps, rs = R[:, 3:5], R[:, 1], R[:, 3:5], R[:, 2]
    for k in range(3):
        ax, ay, _ = trilaterate(pa, ra)
        sx, sy, _ = trilaterate(ps, rs)
        m.set(**v, apX=float(ax), apY=float(ay), scX=float(sx), scY=float(sy))
        if not check:
            break
        L, a, s = meters(m)
        if (a < 1.5 and s < 3) or k == 2:
            break
        m.say(f"column not centred yet (swing {a:.1f}, shift {s:.1f} px): read again")
        if k == 0:                                      # a panel text was late: read the five places again
            R = []
            for ux, uy in steps:
                m.set(apX=da * ux, apY=da * uy, scX=da * ux, scY=da * uy)
                R.append((*meters(m), da * ux, da * uy))
            R = np.array(R)
            pa, ra, ps, rs = R[:, 3:5], R[:, 1], R[:, 3:5], R[:, 2]
    if check and np.exp(L) < .95 and not again:          # a reading was late: start from the present place
        m.say(f"beam not found ({np.exp(L):.2f}): aligned again")
        return align(m, check, True)
    if check:
        m.say(f"column: transmission {np.exp(L):.3f}, wobble swing {a:.1f} px, stigmator shift {s:.1f} px at mag {mag:g}")
    return v


def clean(img):
    """Remove the one-line bright or dark dashes (detector flashes): pixels far from both neighbour lines."""
    up, dn = np.roll(img, 1, 0), np.roll(img, -1, 0)
    up[0], dn[-1] = dn[0], up[-1]
    d1, d2 = img - up, img - dn
    s = 1.4826 * np.median(np.abs(d1)) + 1e-6
    bad = ((d1 > 4 * s) & (d2 > 4 * s)) | ((d1 < -4 * s) & (d2 < -4 * s))
    bad = ndi.uniform_filter1d(bad.astype(np.float32), 9, axis=1) > 0.4
    return np.where(bad, (up + dn) / 2, img)


def corner_field(img, size):
    """Centre (u, v) [pixel] of the window of `size` pixels with the most edges in both directions."""
    if min(img.shape) > 600:                             # half the pixels are enough to choose a place
        z = clean(img)
        h, w = z.shape[0] // 2 * 2, z.shape[1] // 2 * 2
        u, v = corner_field(z[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3)), max(int(size) // 2, 5))
        return 2 * u + 1, 2 * v + 1
    a = ndi.gaussian_filter(clean(img), 1.5)
    gx, gy = ndi.sobel(a, 1), ndi.sobel(a, 0)
    n = np.median(gx ** 2 + gy ** 2)
    gx, gy = np.where(gx ** 2 + gy ** 2 > 6 * n, gx, 0), np.where(gx ** 2 + gy ** 2 > 6 * n, gy, 0)
    b = [ndi.uniform_filter(q, size, mode="constant") for q in (gx * gx, gy * gy, gx * gy)]
    lam = (b[0] + b[1]) / 2 - np.sqrt(((b[0] - b[1]) / 2) ** 2 + b[2] ** 2)
    # prefer windows with the structure near the centre
    lam = ndi.gaussian_filter(lam, size / 6)
    h, w = lam.shape
    k = min(size // 2, h // 2 - 2, w // 2 - 2)
    sub = lam[k:h - k, k:w - k]
    v, u = np.unravel_index(np.argmax(sub), sub.shape)
    return u + k, v + k


RHO = 155e-6         # defocus [m] equivalent to one unit of the stigmator (measured in the sandbox)
BANDS = ((.03, .07), (.07, .13), (.13, .22), (.22, .33))
N_DIR = 8


def spectrum(img):
    """Image power in 4 rings x 8 directions, shot noise removed. Nearly independent of specimen drift."""
    img = clean(img)
    a = img - ndi.uniform_filter(img, 65, mode="reflect")
    h, w = a.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None]
    P = np.abs(np.fft.fft2(a * win)) ** 2 / (win ** 2).sum()
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]
    f, th = np.hypot(fx, fy), np.arctan2(fy, fx) % np.pi
    ok = np.abs(fx) > 2.5 / w                      # scan-line streaks (charging) live on this axis
    noise = np.mean(P[(f > .42) & (f < .5) & ok])
    out = np.zeros((len(BANDS), N_DIR))
    k = np.floor(th / np.pi * N_DIR + .5).astype(int) % N_DIR
    for i, (lo, hi) in enumerate(BANDS):
        r = (f > lo) & (f < hi) & ok
        for j in range(N_DIR):
            out[i, j] = P[r & (k == j)].mean() - noise
    return out, noise


def fit_lens(F, X, Y, S, noise, f0, rho=RHO, span=80e-6, prior=None):
    """Focus and stigmator values that make every image's blur consistent.

    A defocused, astigmatic probe is the aperture disc deformed by the matrix M = d*I + rho*[[u, v], [v, -u]]
    (d: focus error, u, v: stigmator errors). Along direction n the blur is |M n|, and the power at spatial
    frequency k drops as exp(-b k^2 |M n|^2). The unknown specimen enters only as one constant per ring/direction.
    """
    F, X, Y = map(np.asarray, (F, X, Y))
    S = np.array(S)                                # image, ring, direction
    S = S / 1.0
    top = S.max(0)
    use = top > 6 * np.median(noise) * .15
    if use.sum() < 3:
        use = top >= np.sort(top.ravel())[-6]
    kc = np.array([(a + b) / 2 for a, b in BANDS])[:, None]
    th = np.pi * np.arange(N_DIR) / N_DIR
    c2, s2 = np.cos(2 * th), np.sin(2 * th)
    floor = np.median(noise) * .05
    obs = np.log(np.maximum(S, floor)[:, use])
    wt = np.sqrt(np.clip(S, 0, None)[:, use] / (np.clip(S, 0, None)[:, use] + .3 * np.median(noise)) + .02)
    kk = np.broadcast_to(kc, S.shape[1:])[use]

    def model(q):
        d = (F - q[0] * 1e-6 - f0)[:, None] * 1e6
        u, v = rho * 1e6 * (X - q[1])[:, None], rho * 1e6 * (Y - q[2])[:, None]
        a = d + u * c2 + v * s2
        b = v * c2 - u * s2
        B = np.broadcast_to((a * a + b * b)[:, None, :], S.shape)[:, use]
        e = -np.exp(q[3]) * kk ** 2 * B
        return e
    def res(q):
        e = model(q)
        c = (wt ** 2 * (obs - e)).sum(0) / (wt ** 2).sum(0)      # best constant per ring/direction
        r = (wt * np.clip(obs - e - c, -3, 3)).ravel()
        if prior is not None:
            r = np.append(r, (np.array(q[:3]) - prior[0]) / prior[1])
        return r
    best = None
    i0 = int(np.argmax(S[:, use].sum(1) if S.ndim == 3 else 0))
    for df in (0, -25, 25):
        for xy in ((X[i0], Y[i0]), (np.mean(X), np.mean(Y)), (X[i0] + .15, Y[i0]), (X[i0] - .15, Y[i0]),
                   (X[i0], Y[i0] + .15), (X[i0], Y[i0] - .15)):
            x0 = [np.clip((F[i0] - f0) * 1e6 + df, -span * 1e6, span * 1e6), *np.clip(xy, -.95, .95), 0.]
            r = least_squares(res, x0, loss="soft_l1", f_scale=.5,
                              bounds=([-span * 1e6 - 1, -1, -1, -12], [span * 1e6 + 1, 1, 1, 8]), x_scale=[10, .1, .1, 1])
            if best is None or r.cost < best.cost:
                best = r
    J = best.jac
    cov = np.linalg.pinv(J.T @ J) * max(2 * best.cost / max(len(best.fun) - 4, 1), 1e-4)
    return f0 + best.x[0] * 1e-6, best.x[1], best.x[2], np.sqrt(np.diag(cov)), best


def focus_stig_old(m, mag, df, ds, name="fs", res="512x384", sigma=(10.0, 0.2, 0.2), around_zero=False, crop=None, fit=True, **kw):
    """Seven images around the current setting (focus +-df, each stigmator +-ds), then go to the fitted optimum."""
    m.set(mag=mag, res=res, **kw)
    f, x, y = m.c["focus"], m.c["stigX"], m.c["stigY"]
    F, X, Y, S, N = [], [], [], [], []
    for a, b, c in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        im = m.frame(name=name, focus=f + a * df, stigX=x + b * ds, stigY=y + c * ds)
        if crop:
            im = im[crop]
        s, n = spectrum(im)
        F.append(m.c["focus"]), X.append(m.c["stigX"]), Y.append(m.c["stigY"]), S.append(s), N.append(n)
    if not fit:
        return None, (F, X, Y, S, N)
    f1, x1, y1, e, r = fit_lens(F, X, Y, S, N, f, prior=((0, 0, 0) if around_zero else (0, x, y), sigma))
    m.set(focus=f1, stigX=float(x1), stigY=float(y1))
    m.say(f"lens at mag {mag:g}: focus {1e6 * (f1 - f):+.1f} um (+-{e[0]:.1f}) -> wd{1e6 * (f1 - m.c['wd']):+.1f} um, "
          f"stig {x1:+.3f} {y1:+.3f} (+-{e[1]:.3f} {e[2]:.3f})")
    return e, (F, X, Y, S, N)


LOG_BLUR = -9.1      # blur per um of defocus at 1.5 kV and spot 5: ln(b), power = exp(-b k^2 d^2), k in 1/um, d in um
                     # (from well converged runs, spread 0.2)


def fit_rounds(rounds, f0, sigma=(6., .6, .6), log_blur=LOG_BLUR):
    """Focus and stigmators from all the images taken so far, at all magnifications together.

    rounds: list of (pixel [um], F, X, Y, S, N). One round alone cannot tell a large error from a weakly textured
    specimen, and moves too little; the known blur per um of defocus and the earlier rounds settle it.
    Returns focus, stigX, stigY and their standard errors (um, 1, 1)."""
    kc = np.array([(a + b) / 2 for a, b in BANDS])[:, None]
    th = np.pi * np.arange(N_DIR) / N_DIR
    c2, s2 = np.cos(2 * th), np.sin(2 * th)
    data = []
    for px, F, X, Y, S, N in rounds:
        F, X, Y, S = (np.asarray(F) - f0) * 1e6, np.asarray(X), np.asarray(Y), np.asarray(S)
        noise, top = np.median(N), S.max(0)
        use = top > .9 * noise
        if use.sum() < 3:
            use = top >= np.sort(top.ravel())[-6]
        s = np.clip(S, 0, None)[:, use]
        data.append((F, X, Y, use, np.log(np.maximum(S, .05 * noise)[:, use]), np.sqrt(s / (s + .3 * noise) + .02),
                     np.broadcast_to(kc, S.shape[1:])[use] / px))

    def res(q):
        out = [np.array(q[:3]) / sigma, [(q[3] - log_blur) / .2]]
        for F, X, Y, use, obs, wt, kk in data:
            d, u, v = (F - q[0])[:, None], RHO * 1e6 * (X - q[1])[:, None], RHO * 1e6 * (Y - q[2])[:, None]
            B = np.broadcast_to(((d + u * c2 + v * s2) ** 2 + (v * c2 - u * s2) ** 2)[:, None, :],
                                (len(F), *use.shape))[:, use]
            e = -np.exp(q[3]) * kk ** 2 * B
            c = (wt ** 2 * (obs - e)).sum(0) / (wt ** 2).sum(0)
            out.append((wt * np.clip(obs - e - c, -3, 3)).ravel())
        return np.concatenate(out)
    last = data[-1]
    starts = [(last[0][0], last[1][0], last[2][0])] + [(0, a, b) for a in (-.35, 0, .35) for b in (-.35, 0, .35) if a or b]
    best = None
    for x0 in starts:
        r = least_squares(res, [*x0, log_blur], loss="soft_l1", f_scale=.5, x_scale=[10, .1, .1, 1], max_nfev=40,
                          bounds=([-80, -1, -1, -12], [80, 1, 1, -6]))
        if best is None or r.cost < best.cost:
            best = r
    J = best.jac
    cov = np.linalg.pinv(J.T @ J) * max(2 * best.cost / max(len(best.fun) - 4, 1), 1e-4)
    k = min(1., .7 / max(np.hypot(best.x[1], best.x[2]), 1e-6))        # a first guess can overshoot: never beyond 0.7
    return f0 + best.x[0] * 1e-6, float(k * best.x[1]), float(k * best.x[2]), np.sqrt(np.diag(cov))


CONTRAST = 40
HV = 1500           # at 1-2 kV insulators emit about as many electrons as they receive: no charging (measured: drift
                    # 4 nm after 8 frames at 1.5 kV, 270 nm at 5 kV on the photonic chip)
SURFACE = 90e-6      # every specimen's top surface is about this far above the stage plane (focus = wd - SURFACE)


def prepare(m, **kw):
    """Undo the random start: flat, unrotated, column aligned, known beam; focus near the surface. No image needed."""
    v = dict(mag=20000, tilt=0.0, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0, stageX=0.0, stageY=0.0, res="1024x768",
             detector="etd", spot=5, hv=HV, dwell=2e-6, contrast=CONTRAST, brightness=0, stigX=0.0, stigY=0.0,
             focus=m.c["wd"] - SURFACE)
    v.update(kw)
    m.set(**v)
    align(m)


def tune_old(m, img, region=None, mags=(2500, 7000), extra=None):
    """Focus and stigmator on the part of the overview image with the most corners.

    region: (u0, v0, u1, v1), the part of the overview to use: a flat, textured place at the height of the target.
    extra: magnification of an optional third, finer round, repeated (twice at most) while the stigmators are uncertain
    or still moving. About 9 actions and 4 s for each round.
    """
    k = max(9, int(.6 * img.shape[1] * m.c["mag"] / mags[0]))
    u0, v0 = region[:2] if region else (0, 0)
    sub = img[region[1]:region[3], region[0]:region[2]] if region else img
    u, v = corner_field(sub, k)
    m.set(**m.centre_on(u + u0, v + v0, img.shape))
    plan = [(mags[0], 40e-6, .25), (mags[1], 15e-6, .12)]
    if extra:
        plan += [(extra, 15e-6 * mags[1] / extra, .13 * mags[1] / extra)] * 3
    f0, rounds, e = m.c["wd"] - SURFACE, [], None
    for i, (g, df, ds) in enumerate(plan):
        if i > 2 and max(e[1:3]) < .012 and move < .6 * ds:
            break
        if i in (1, 2):
            im = m.frame()
            u, v = corner_field(im, int(.6 * im.shape[1] * m.c["mag"] / g))
            m.set(**m.centre_on(u, v, im.shape))
        old = m.c["stigX"], m.c["stigY"]
        F, X, Y, S, N = focus_stig(m, g, df, ds, fit=False)[1]
        rounds.append((m.px * 1e6, F, X, Y, S, N))
        f, x, y, e = fit_rounds(rounds, f0)
        move = np.hypot(x - old[0], y - old[1])
        m.set(focus=f, stigX=x, stigY=y)
        m.say(f"all rounds to mag {g:g}: focus wd{1e6 * (f - m.c['wd']):+.1f} um (+-{e[0]:.1f}), stig {x:+.3f} {y:+.3f} "
              f"(+-{e[1]:.3f} {e[2]:.3f}), moved {move:.3f}")
    return e


# ---------------------------------------------------------------- focus from pairs of images
def pair_fit(px, d, Sp, Sm, N, sigma=(6., .7, .7), log_blur=LOG_BLUR):
    """Focus and stigmator errors from two images taken d [um] above and below the present focus.

    Blur along direction t: |D + rho (-u cos 2t + v sin 2t)| for focus error D and stigmator errors u, v (plus the crossed
    part, which is equal in both images). The log ratio of the two spectra is then linear in (D, u, v); the texture
    of the specimen cancels. px: pixel [um]. Returns errors (um, 1, 1) and their standard errors."""
    k = np.array([(a + b) / 2 for a, b in BANDS])[:, None] / px
    th = np.pi * np.arange(N_DIR) / N_DIR
    Sp, Sm = np.maximum(Sp, .05 * N), np.maximum(Sm, .05 * N)
    y, w = np.log(Sp / Sm), 1 / ((.35 * N / Sp) ** 2 + (.35 * N / Sm) ** 2 + .03)
    g = 4 * np.exp(log_blur) * k ** 2 * d * np.ones_like(y)
    A = np.stack([g, -g * RHO * 1e6 * np.cos(2 * th), g * RHO * 1e6 * np.sin(2 * th)], -1).reshape(-1, 3)
    r = np.sqrt(w).ravel()
    A = np.vstack([A * r[:, None], np.diag(1 / np.array(sigma))])
    b = np.append(y.ravel() * r, np.zeros(3))
    q = np.linalg.lstsq(A, b, rcond=None)[0]
    cov = np.linalg.inv(A.T @ A) * max(1., ((A @ q - b) ** 2).sum() / (len(b) - 3))
    return q, np.sqrt(np.diag(cov))


ANGLE = .0048         # half angle of the beam at 1.5 kV and spot 5: radius of the blur disc for each metre of defocus (= exp(LOG_BLUR / 2) / pi)


def fit_pairs(rounds, q0, sigma=(6., .6, .6), log_angle=np.log(ANGLE), s_angle=.07, wide=False):
    """Focus and stigmators from all pairs together, with the exact blur of a round aperture (a tilted, squeezed disc).

    rounds: list of (pixel [um], focus values [um], stigX, stigY, spectra, noise) of the two images of a pair.
    q0: (focus [um], stigX, stigY), the centre of the prior with the widths sigma. Returns the optimum and its standard errors."""
    th = np.pi * np.arange(N_DIR) / N_DIR
    c, s = np.cos(th), np.sin(th)
    data = []
    for px, F, X, Y, S, N in rounds:
        k = np.array([(a + b) / 2 for a, b in BANDS])[:, None] / px
        n = np.mean(N)
        a, b = np.maximum(S[0], .05 * n), np.maximum(S[1], .05 * n)
        data.append((k, F, X, Y, np.log(a / b), np.sqrt(1 / ((.35 * n / a) ** 2 + (.35 * n / b) ** 2 + .03)), n / np.maximum(a, b)))

    def power(q, k, f, x, y, floor):
        d, u, v = f - q[0], RHO * 1e6 * (x - q[1]), RHO * 1e6 * (y - q[2])
        r = np.hypot((d - u) * c + v * s, v * c + (d + u) * s)
        z = 2 * np.pi * k * r * np.exp(q[3]) + 1e-6
        return (2 * j1(z) / z) ** 2 + 2e-3

    def res(q):
        out = [(np.array(q[:3]) - q0) / sigma, [(q[3] - log_angle) / s_angle]]
        for k, F, X, Y, y, w, fl in data:
            e = np.log(power(q, k, F[0], X[0], Y[0], fl) / power(q, k, F[1], X[1], Y[1], fl))
            z = (w * np.clip(y - e, -4, 4)).ravel()
            out.append(z * np.sqrt(2 * (np.sqrt(1 + z * z) - 1)) / np.maximum(np.abs(z), 1e-9))       # robust; the priors stay quadratic
        return np.concatenate(out)
    starts = [(*rounds[-1][6], log_angle)] if len(rounds[-1]) > 6 else []
    x0 = np.mean(rounds[-1][1]), np.mean(rounds[-1][2]), np.mean(rounds[-1][3])
    starts += [(*x0, log_angle)]
    if len(rounds) == 1 or wide:
        starts += [(q0[0], .5 * np.cos(a), .5 * np.sin(a), log_angle) for a in np.arange(8) * np.pi / 4]
    best = None
    for p in starts:
        r = least_squares(res, p, x_scale=[10, .1, .1, .1], max_nfev=30)
        if best is None or r.cost < best.cost:
            best = r
    J = best.jac
    cov = np.linalg.pinv(J.T @ J) * max(1., 2 * best.cost / max(len(best.fun) - 4, 1))
    return best.x, np.sqrt(np.diag(cov))


PAIRS = ((1500, 60., "1024x768"), (4000, 30., "1024x768"), (10000, 12., "1024x768"), (25000, 5., "1024x768"))


def tune_pairs(m, img=None, region=None, plan=PAIRS, sigma=(6., .6, .6), dwell=2e-6, recentre=True, crop=None, log_angle=np.log(ANGLE), places=None, rescue=True):
    """Focus and both stigmators with two images for each magnification. img, region: overview and the part of it to use."""
    if img is not None:
        k = max(9, int(.6 * img.shape[1] * m.c["mag"] / plan[0][0]))
        u0, v0 = region[:2] if region else (0, 0)
        sub = img[region[1]:region[3], region[0]:region[2]] if region else img
        u, v = corner_field(sub, k)
        m.set(**m.centre_on(u + u0, v + v0, img.shape))
    q0, rounds = (m.c["focus"] * 1e6, m.c["stigX"], m.c["stigY"]), []
    first = dict(stageX=m.c["stageX"], stageY=m.c["stageY"], focus=m.c["focus"])
    plan, more = list(plan), 2
    for i in range(len(plan) + more):
        if i >= len(plan):
            if max(abs(q[0]) / 3, abs(q[1]) / .02, abs(q[2]) / .02) < 1 or len(plan) == 1:       # still moving: once more
                break
            plan.append(plan[-1])
        g, d, res = plan[i]
        f, x, y = m.c["focus"], m.c["stigX"], m.c["stigY"]
        if places:
            m.set(stageX=places[min(i, len(places) - 1)][0], stageY=places[min(i, len(places) - 1)][1])
        a = m.frame("fp", mag=g, res=res, dwell=dwell, focus=f + d * 1e-6)
        early = POOL.submit(spectrum, a[crop] if crop else a)      # while the second image is being scanned
        b = m.frame("fm", focus=f - d * 1e-6)
        if crop:
            a, b = a[crop], b[crop]
        (Sa, Na), (Sb, Nb) = early.result(), spectrum(b)
        rounds.append((m.px * 1e6, (f * 1e6 + d, f * 1e6 - d), (x, x), (y, y), (Sa, Sb), (Na, Nb)))
        q, e = fit_pairs(rounds, q0, sigma, log_angle)
        m.set(focus=float(q[0] * 1e-6), stigX=float(np.clip(q[1], -.95, .95)), stigY=float(np.clip(q[2], -.95, .95)))
        q = (q[0] - f * 1e6, q[1] - x, q[2] - y, q[3])
        m.say(f"pair at {g}x: focus {q[0]:+.2f} (+-{e[0]:.2f}) um, stig {q[1]:+.4f} {q[2]:+.4f} (+-{e[1]:.4f} {e[2]:.4f}) -> "
              f"wd{1e6 * (m.c['focus'] - m.c['wd']):+.2f}, {m.c['stigX']:+.4f} {m.c['stigY']:+.4f}, angle {1e3 * np.exp(q[3]):.2f} mrad")
        if rescue and sigma[1] > .1 and g >= 10000 and max(e[1:3]) > .006 * (10000 / g) ** .5:
            # no detail in these images: the first steps went wrong. Four pairs far apart leave no doubt on the direction
            m.say("focus lost: search again with four stigmator settings")
            rounds = []
            for sx, sy in ((.35, .35), (-.35, .35), (-.35, -.35), (.35, -.35)):
                m.set(**first, stigX=sx, stigY=sy)
                f = m.c["focus"]
                S = [spectrum(m.frame("r", mag=1500, res="1024x768", focus=f + z * 60e-6)) for z in (1, -1)]
                rounds.append((m.px * 1e6, (f * 1e6 + 60, f * 1e6 - 60), (sx, sx), (sy, sy), (S[0][0], S[1][0]), (S[0][1], S[1][1])))
            q, e = fit_pairs(rounds, (first["focus"] * 1e6, 0., 0.), (6., .6, .6), log_angle, wide=True)
            m.set(**{**first, "focus": float(q[0] * 1e-6)}, stigX=float(np.clip(q[1], -.95, .95)), stigY=float(np.clip(q[2], -.95, .95)))
            m.say(f"new start: stig {q[1]:+.3f} {q[2]:+.3f} (+-{e[1]:.3f} {e[2]:.3f})")
            return tune_pairs(m, plan=((1500, 60., "1024x768"), *plan[1:]), sigma=(6., .3, .3), dwell=dwell, recentre=recentre, log_angle=log_angle, rescue=False)
        if recentre and i + 1 < len(plan):
            u, v = corner_field((a + b) / 2, max(9, int(.6 * a.shape[1] * g / plan[i + 1][0])))
            m.set(**m.centre_on(u, v, a.shape))
    return e


def tune(m, img, region=None, mags=None, extra=None):
    """Focus and stigmators on the part of the overview with the most corners (region: the part to use)."""
    return tune_pairs(m, img, region, PAIRS if extra else PAIRS[:3])


def focus_stig(m, mag, df, ds, name="fs", res="512x384", sigma=(10.0, 0.2, 0.2), around_zero=False, crop=None, **kw):
    """One pair of images at the present place and magnification; sigma: how much focus and stigmators may still move."""
    m.set(mag=mag, **kw)
    return tune_pairs(m, plan=((mag, df * 1e6, res),), sigma=sigma, recentre=False, crop=crop, dwell=m.c["dwell"]), None


def tune_cross(m, im, other=None, plan=PAIRS):
    """Focus and stigmators on the gold alignment cross that every specimen carries: edges in both directions, fine grain, no
    lattice. im: overview at 100x. other: region to use if no cross is found."""
    from .measure import cross
    u, v, s = cross(im)
    m.say(f"alignment cross at {u} {v}, strength {s:.0f}")
    return tune_pairs(m, im, (max(u - 20, 0), max(v - 20, 0), u + 20, v + 20) if s > 15 else other, plan)
