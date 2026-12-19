"""Second track, real column: what the input image tells about the second image - where it was taken and how it is lit.

illumination : smooth ratio between the image and its simulation (polynomial in the specimen coordinates)
locate       : position of the field from the image: the amorphous texture is a fingerprint (its tile repeats every 256 nm at
               this field), the mass-thickness map of the specimen picks the period, cross-correlation gives the sub-pixel rest"""
import math
import numpy as np
import scipy.fft as sf
from scipy import ndimage as ndi
import hkgen as G
import hkphys as P
import hkframe as H
from mlm3 import hrtem_desc as hd


def basis(x, y, order):
    return np.stack([x ** i * y ** j for i in range(order + 1) for j in range(order + 1 - i)], -1)


def coords(n, px, scale):
    c = (np.arange(n) - (n - 1) / 2) * px / scale
    return np.meshgrid(c, -c)


def illumination(image, sim, px, order=6, block=16):
    """Function (n, px) -> smooth illumination on a grid of the same centre, from image = sim * illumination + noise."""
    n = image.shape[0] // block * block
    b = lambda a: a[:n, :n].reshape(n // block, block, n // block, block).mean((1, 3))
    scale = image.shape[0] * px / 2
    X, Y = coords(image.shape[0], px, scale)
    B = basis(b(X).ravel(), b(Y).ravel(), order)
    s, i = b(sim).ravel(), b(image).ravel()
    c = np.linalg.lstsq(B * s[:, None], i, rcond=None)[0]

    def at(m, pm):
        c1 = (np.arange(m) - (m - 1) / 2) * pm / scale
        U = np.stack([c1 ** k for k in range(order + 1)], 0)
        V = np.stack([(-c1) ** k for k in range(order + 1)], 0)
        out, q = np.zeros((m, m)), 0
        for a in range(order + 1):
            for d in range(order + 1 - a):
                out += c[q] * V[d][:, None] * U[a][None, :]
                q += 1
        return out
    return at


def shift_between(a, b, max_px=None, whiten=0.0):
    """(rows, columns, peak height) by which image a is displaced against b, sub-pixel, from their cross-correlation."""
    n = a.shape[0]
    w = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    A, B = sf.fft2((a - a.mean()) * w), sf.fft2((b - b.mean()) * w)
    X = A * np.conj(B)
    if whiten:
        X = X / (np.abs(X) + whiten * np.median(np.abs(X)))
    c = sf.ifft2(X).real
    if max_px is not None:
        f = np.abs(np.fft.fftfreq(n, 1 / n))
        c = np.where((f[:, None] <= max_px) & (f[None, :] <= max_px), c, -np.inf)
    i, j = np.unravel_index(np.argmax(c), c.shape)
    h = c[i, j]
    # the peak on a 20 times finer grid, from the Fourier series around it
    k = np.fft.fftfreq(n)
    f = np.linspace(-1, 1, 41)
    R = np.exp(2j * np.pi * np.outer(i + f, k))
    C = np.exp(2j * np.pi * np.outer(k, j + f))
    z = (R @ X @ C).real
    u, v = np.unravel_index(np.argmax(z), z.shape)
    si, sj = i + f[u], j + f[v]
    s = np.std(c[np.isfinite(c)])
    return (si - n if si > n / 2 else si), (sj - n if sj > n / 2 else sj), float(h / s)


# ------------------------------------------------------------------------------------------------ where was it taken?
def resample(a, px, n, pn):
    """Image a (pixel px) on an n x n grid of pixel pn with the same centre (cubic)."""
    c = ((np.arange(n) - (n - 1) / 2) * pn) / px + (a.shape[0] - 1) / 2
    return ndi.map_coordinates(a, np.meshgrid(c, c, indexing="ij"), order=3, mode="nearest")


def specimen(desc):
    from tem_twin3.multiscale import components as C
    tem = hd._tem_for(desc)
    kind = {type(c): c for c in tem.specimen.components}
    return tem, [kind.get(q) for q in (C.Particles, C.CrystalDomains, C.Polycrystal, C.AmorphousLayer)]


def texture_position(image, px, film, lens, kv, sigma, t):
    """Centre of the field modulo the texture's period (256 nm), and the height of the correlation peak."""
    L, pn = 256.0, 0.1
    G.TILE = L
    T = G.texture_tile(film.mat, film.t0, film.seed, film.cryst)
    G.TILE = 64.0
    psi = np.exp(1j * sigma * math.sqrt(t / film.t0) * T).astype(np.complex64)
    n = T.shape[0]
    I = lens.image(psi, G.D)                                                # rows towards +y, point (0, 0) of the tile first
    m = int(round(L / pn))
    k = np.abs(np.fft.fftfreq(n, 1 / n)) < m / 2 - 1
    F = sf.fft2(I)[np.ix_(k, k)]
    f = np.fft.fftfreq(n, 1 / n)[k].astype(int)
    Z = np.zeros((m, m), np.complex64)
    Z[np.ix_(f, f)] = F
    s = int(image.shape[0] * px / pn) - 2
    a = resample(image, px, s, pn)[::-1]                                    # rows towards +y
    a = (a - ndi.uniform_filter(a, 31)) * np.hanning(s)[:, None] * np.hanning(s)[None, :]
    b = np.zeros((m, m), np.float32)
    b[:s, :s] = a
    A = sf.fft2(b)
    q = np.hypot(*np.meshgrid(np.fft.fftfreq(m, pn), np.fft.fftfreq(m, pn)))
    X = Z * np.conj(A) * ((q > 0.3) & (q < 4.0))
    c = sf.ifft2(X).real
    i, j = np.unravel_index(np.argmax(c), c.shape)
    h = (s - 1) / 2 * pn
    return (j * pn + h) % L, (i * pn + h) % L, float(c[i, j] / c.std())


def ncc(coarse, patch):
    """Normalised cross-correlation of a small patch with a large map; value at every position of the patch's centre."""
    from scipy.signal import fftconvolve
    p = patch - patch.mean()
    n = p.size
    one = np.ones_like(p)
    m = fftconvolve(coarse, one, mode="same") / n
    v = fftconvolve(coarse ** 2, one, mode="same") / n - m * m
    c = fftconvolve(coarse, p[::-1, ::-1], mode="same") / n
    return c / np.sqrt(np.maximum(v, 1e-12) * p.var() + 1e-20), m, np.sqrt(np.maximum(v, 0))


def coarse_map(parts, cry, film, centre, half, step, lens, kv, sigma):
    """-log of the local mean intensity of the specimen on a grid of `step` nm, rows towards +y."""
    n = 2 * int(half / step) + 1
    x = centre[0] + (np.arange(n) - n // 2) * step
    y = centre[1] + (np.arange(n) - n // 2) * step
    X, Y = np.meshgrid(x, y)
    M = np.zeros((n, n))
    mu = lambda m: m.mu_per_nm(kv, lens.lam * 0.5 / G.D * 1e3)
    if film is not None and cry is None:
        M += mu(film.mat) * film.thickness_fn(X, Y, step)
    if parts is not None:
        pw = G.ParticleWaves(parts, kv, lens.lam, sigma)
        for p in parts.in_rect(x[0], y[0], x[-1], y[-1]):
            r = 0.5 * p.extent + step
            j = slice(*np.searchsorted(x, [p.x - r, p.x + r]))
            i = slice(*np.searchsorted(y, [p.y - r, p.y + r]))
            if i.stop <= i.start or j.stop <= j.start:
                continue
            sx, sy = np.meshgrid(x[j] - p.x, y[i] - p.y)
            for _, mat, _, b, minus in pw.bodies(p):
                t = b.thickness(sx, sy) - (0 if minus is None else minus.thickness(sx, sy))
                M[i, j] += mu(mat) * np.clip(t, 0, None)
    if cry is not None:                                                     # bend contours and thickness fringes of the mean intensity
        t = np.asarray(cry.thickness.thickness(X, Y, step), float)
        tx, ty = cry.bending.tilt(X, Y) if cry.bending is not None else (0 * X, 0 * X)
        I = np.ones((n, n))
        for dom in cry.domains:
            m = t > 0.05
            if dom.region is not None:
                m &= np.asarray(dom.region(X, Y)) > 0
            if not m.any():
                continue
            tmax = float(min(t[m].max(), 450.0))
            za = G.ZoneAmplitudes(dom, kv, sigma, tmax + 2)
            B = np.stack([G.TAU[0] - tx[m], G.TAU[1] - ty[m], np.ones(m.sum())], -1) @ dom.R_c
            B /= np.linalg.norm(B, axis=-1, keepdims=True)
            W, tot, kb = za.amplitudes(np.minimum(t[m], tmax), B @ za.E[0] * 1e3, B @ za.E[1] * 1e3)
            g = (za.gz[kb] @ za.E @ dom.R_c.T)[:, :2]
            q = np.hypot(g[:, 0], g[:, 1]) < 4.62
            A = np.abs(W[:, q]) ** 2
            I[m] = A @ (np.abs(lens.at(g[q, 0], g[q, 1])) ** 2) + np.clip(tot - A.sum(1), 0, None) + G.BG * np.clip(1 - tot, 0, 1)
        M = -np.log(np.clip(I, 0.02, None))
    return x, y, M


def fringe_candidates(image, px, cry, lens, kv, sigma, c0, reach, count=5):
    """Crystals: the amplitudes of the image's lattice fringes in blocks of 6 nm depend on thickness and bending; their
    pattern over the field is looked up in the amplitudes predicted for the specimen around the nominal position."""
    from scipy.signal import fftconvolve
    nb, w = 18, 55
    step = w * px
    n = 2 * int((reach + 60) / step) + 1
    x, y = (c + (np.arange(n) - n // 2) * step for c in c0)
    X, Y = np.meshgrid(x, y)
    t = np.asarray(cry.thickness.thickness(X, Y, step), float)
    tx, ty = cry.bending.tilt(X, Y) if cry.bending is not None else (0 * X, 0 * X)
    o = (image.shape[0] - nb * w) // 2
    im = (image / image.mean())[o:o + nb * w, o:o + nb * w]
    u = (np.arange(nb * w) - (nb * w - 1) / 2) * px
    cost, energy = np.zeros((n, n)), 0.0
    for dom in cry.domains:
        m = t > 0.05
        if dom.region is not None:
            m &= np.asarray(dom.region(X, Y)) > 0
        if not m.any():
            continue
        tmax = float(min(t[m].max(), 450.0))
        za = G.ZoneAmplitudes(dom, kv, sigma, tmax + 2)
        R = dom.R_c
        B = np.stack([G.TAU[0] - tx[m], G.TAU[1] - ty[m], np.ones(m.sum())], -1) @ R
        B /= np.linalg.norm(B, axis=-1, keepdims=True)
        W, tot, kb = za.amplitudes(np.minimum(t[m], tmax), B @ za.E[0] * 1e3, B @ za.E[1] * 1e3)
        g = (za.gz[kb] @ za.E @ R.T)[:, :2]
        kp = np.hypot(g[:, 0], g[:, 1])
        q = kp < 0.5 / px
        W, g, kp = W[:, q], g[q], kp[q]
        res = np.sum(np.abs(W) ** 2, 1)
        inc = np.clip(tot - res, 0, None) + G.BG * np.clip(1 - tot, 0, 1)
        W = W * lens.at(g[:, 0], g[:, 1])[None, :]
        mean = np.sum(np.abs(W) ** 2, 1) + inc
        key = {tuple(np.rint(v * 1e3).astype(int)): i for i, v in enumerate(g)}
        done = []
        for a in range(1, len(g)):
            if kp[a] > 4.4 or any(np.hypot(*(g[a] + v)) < 1e-3 for v in done):
                continue
            done.append(g[a])
            S = np.zeros(len(W), np.complex64)
            for i, v in enumerate(g):
                j = next((key[k] for k in ((r[0] + dx, r[1] + dy) for r in [np.rint((v + g[a]) * 1e3).astype(int)] for dx in (-1, 0, 1) for dy in (-1, 0, 1)) if k in key), None)
                if j is not None:
                    S += W[:, j] * np.conj(W[:, i])
            Pm = np.zeros((n, n))
            Pm[m] = np.abs(S) / mean
            e = (im * np.exp(-2j * np.pi * g[a, 0] * u)[None, :] * np.exp(2j * np.pi * g[a, 1] * u)[:, None]).reshape(nb, w, nb, w).mean((1, 3))[::-1]
            F = np.abs(e)
            one = np.ones((nb, nb))
            # even block count: the field's centre lies half a step from the map's nodes
            cost += fftconvolve(Pm ** 2, one, mode="same") - 2 * fftconvolve(Pm, F[::-1, ::-1], mode="same") + np.sum(F ** 2)
            energy += np.sum(F ** 2)
    cost /= energy + 1e-12
    # fftconvolve(mode="same") with an even kernel: output [i, j] belongs to the centre at index i - 1/2 ... i + 1/2
    xc, yc = x - step / 2, y - step / 2
    bad = (np.abs(xc - c0[0]) > reach)[None, :] | (np.abs(yc - c0[1]) > reach)[:, None]
    c = np.where(bad, np.inf, cost)
    out = []
    for _ in range(count):
        i, j = np.unravel_index(np.argmin(c), c.shape)
        out.append((1 - float(c[i, j]), xc[j], yc[i], 1 - float(c[i, j])))
        c[max(0, i - 2):i + 3, max(0, j - 2):j + 3] = np.inf
    return out


def grain_candidates(image, px, poly, lens, kv, sigma, c0, reach, count=4):
    """Polycrystals whose fringes the field's pixels do not resolve: what remains are the grain boundaries and thickness."""
    d, nb = 0.4, 400
    k = int(math.ceil(2 * (reach + 70) / (d * nb)))
    n = k * nb
    from tem_twin3.multiscale.context import RenderContext
    from tem_twin3.multiscale.wave import Window
    psi, inc = np.ones((n, n), np.complex64), np.zeros((n, n), np.float32)
    keep = G.D
    try:
        G.D = d
        for i in range(k):
            for j in range(k):
                c = (c0[0] + (j - (k - 1) / 2) * nb * d, c0[1] + (i - (k - 1) / 2) * nb * d)
                ctx = RenderContext(lens.optics, c, Window(0.0, 0.0, nb, d), px, "meso", (0.0, 0.0), seed=0)
                sl = (slice(i * nb, (i + 1) * nb), slice(j * nb, (j + 1) * nb))
                psi[sl], inc[sl] = G.grain_wave(poly, ctx, c, nb, kv, lens.lam, sigma, px)[:2]
    finally:
        G.D = keep
    I = lens.image(psi, d, inc)
    s = int(image.shape[0] * px / d) // 2 * 2
    a = resample(ndi.gaussian_filter(image, 0.4 * d / px), px, s, d)[::-1]
    f = lambda v: ndi.gaussian_filter(v, 0.5) - ndi.gaussian_filter(v, 12.0)
    w = np.hanning(s)[:, None] * np.hanning(s)[None, :]
    I, a = f(I), f(a) * w
    b, e = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    b[:s, :s], e[:s, :s] = a - a.mean(), w
    corr = lambda u, v: sf.ifft2(sf.fft2(u) * np.conj(sf.fft2(v))).real
    E = np.maximum(corr(I * I, e), 0)                                       # energy of the map under the field: normalise by it
    c = corr(I, b) / np.sqrt(E + 0.2 * np.median(E))
    z = (np.arange(n) - (n - 1) / 2) * d + (s - 1) / 2 * d                  # offset of the field's centre from c0
    ok = np.abs(z) <= reach
    c = np.where(ok[:, None] & ok[None, :], c, -np.inf)
    sd = c[np.isfinite(c)].std()
    out = []
    for _ in range(count):
        i, j = np.unravel_index(np.argmax(c), c.shape)
        out.append((float(c[i, j] / sd), c0[0] + z[j], c0[1] + z[i], float(c[i, j] / sd)))
        c[max(0, i - 10):i + 11, max(0, j - 10):j + 11] = -np.inf
    return out


def locate(image, px, desc, column, reach=900.0, log=None):
    """True centre (nm) of an image taken near desc's nominal centre; image: specimen orientation (rows towards -y).
    Returns (x, y, info) or None for an empty field."""
    say = log or (lambda *a: None)
    kv = float(desc["optics"]["kv"])
    from tem_twin3.crystal import sigma_per_VA
    sigma = sigma_per_VA(kv) * 10
    tem, (parts, cry, poly, film) = specimen(desc)
    lens = P.Lens(dict(tem.optics(), **column))
    G.TAU = tuple(1e-3 * v for v in column.get("tau_mrad", (0.0, 0.0)))
    n, c0 = image.shape[0], (desc["frame"]["x_nm"], desc["frame"]["y_nm"])
    z = image - image.mean()
    rho = [abs(float((z[:, :-k] * z[:, k:]).mean() / z.var())) for k in (1, 2, 3, 5)] + [abs(float((z[:-k] * z[k:]).mean() / z.var())) for k in (1, 2, 3, 5)]
    say("autocorrelation", np.round(rho, 3), "std %.4f" % image.std())
    if max(rho[2:4] + rho[6:]) < 0.0055 and abs(image.std() - 0.0775) < 0.0007:   # (the camera correlates near neighbours)
        return None                                                         # white noise: nothing in the field
    noise = 0.0773 ** 2 * image.mean()                                      # shot noise of the 0.5 s exposure
    best_r = math.sqrt(max(1 - noise / image.var(), 0.0))                   # correlation with a perfect noise-free image
    cands = []
    if cry is not None and film is None:
        cands = fringe_candidates(image, px, cry, lens, kv, sigma, c0, reach, 2)
    elif poly is not None:
        cands = grain_candidates(image, px, poly, lens, kv, sigma, c0, reach)
    else:
        step = 2.0
        s = int(n * px / step) // 2 * 2 - 1                                 # odd number of coarse pixels
        patch = -np.log(np.clip(resample(ndi.gaussian_filter(image, 0.45 * step / px), px, s, step)[::-1], 0.02, None))
        x, y, M = coarse_map(parts, cry, film, c0, reach + 60, step, lens, kv, sigma)
        C = ncc(ndi.gaussian_filter(M, 0.45), patch)[0]
        inside = (np.abs(x - c0[0]) <= reach)[None, :] & (np.abs(y - c0[1]) <= reach)[:, None]
        mx, my, h = texture_position(image, px, film, lens, kv, sigma, film.t0) if cry is None else (0, 0, 0)
        say("texture peak %.1f sigma" % h)
        if h > 9:
            for i in range(-5, 6):
                for j in range(-5, 6):
                    cx = mx + 256 * (math.floor((c0[0] - mx) / 256) + j)
                    cy = my + 256 * (math.floor((c0[1] - my) / 256) + i)
                    if max(abs(cx - c0[0]), abs(cy - c0[1])) <= reach:
                        a, b = int(round((cy - y[0]) / step)), int(round((cx - x[0]) / step))
                        cands.append((float(C[a, b]) - (math.hypot(cx - c0[0], cy - c0[1]) / 2500.0) ** 2, cx, cy, float(C[a, b])))
        if not cands:
            c = np.where(inside, C, -1)
            for _ in range(6):
                i, j = np.unravel_index(np.argmax(c), c.shape)
                cands.append((float(c[i, j]), x[j], y[i], float(c[i, j])))
                c[max(0, i - 12):i + 13, max(0, j - 12):j + 13] = -1
    cands.sort(reverse=True)
    say("candidates", [(round(a, 3), round(b - c0[0], 1), round(c - c0[1], 1)) for a, b, c, _ in cands[:5]])
    best = None
    plain = film is not None and parts is None and cry is None             # a bare film: any period will do
    for _, cx, cy, v in cands[:1 if plain else 5]:
        for it in range(3 if cry is not None and film is not None else 2):
            d = H.description(desc["spec"], cx, cy, desc["optics"]["defocus_nm"], n, px, kv, desc["optics"]["cs_mm"])
            sim = H.generate_frame(d, column)
            if cry is not None and film is not None and it < 2:             # lattice fringes repeat: let the surface layer's texture decide
                si, sj, h = shift_between(image, sim, max_px=(300, 30)[it], whiten=1.0)
            else:
                si, sj, h = shift_between(image, sim, max_px=(40 if cry is None else 6) if it == 0 else 4)
            cx, cy = cx - sj * px, cy + si * px
            r = float(np.corrcoef(image.ravel(), sim.ravel())[0, 1])
            say("  at (%.2f, %.2f): correlation %.3f, shift (%.2f, %.2f) px, peak %.1f" % (cx - c0[0], cy - c0[1], r, si, sj, h))
            if max(abs(si), abs(sj)) < 0.3:
                break
        if best is None or r > best[2]["corr"]:
            best = (cx, cy, dict(corr=r, peak=h, coarse=v, possible=best_r))
        if r > best_r - 0.006:
            break
    return best
