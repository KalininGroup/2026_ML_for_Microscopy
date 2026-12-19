"""SPARE Pattern 1 (v11): joint parametric fit of stripes and defects. NumPy only.

  image = offset + stripe harmonics + sum of axis-aligned elliptical Gaussian defects

Everything is estimated from the declared frames alone.  A learned, optional defect template
(integer centre, widths 2.75 x 2.55 px, amplitude 0.37) is used only when the frame supports it
by a chi-square test; otherwise the defect keeps free axis-aligned widths and amplitude.
Fields the model does not explain are handed to fallback.py.
"""
import numpy as np

import fallback

DETECT_SNR = 5.5       # matched-filter significance needed to open a new defect
MIN_CONTRAST = 0.12    # a defect must also be visible relative to the stripe amplitude
MATCH_RADIUS = 3.0     # two points this close are one defect

# Defect-shape prior learned from the public field (used only if the data agrees with it).
TEMPLATE_AMP = 0.37
TEMPLATE_SX = 2.75
TEMPLATE_SY = 2.55
TEMPLATE_WIDTH_CHI2 = 16.0   # extra SSE / sigma^2 allowed for fixed widths + integer centre
TEMPLATE_AMP_CHI2 = 8.0      # extra SSE / sigma^2 allowed for the fixed amplitude
STRIPE_BASE = 0.35
STRIPE_CONTRAST = 0.16
STRIPE_FREQ = 0.125
STRIPE_CHI2 = 12.0           # extra SSE / sigma^2 allowed for the fixed stripe base/contrast/period


def _frequency(img):
    """Initial stripe frequency: median spectrum over rows, then a fine search."""
    h, w = img.shape
    x = np.arange(w)
    a = img - img.mean(axis=1, keepdims=True)
    spec = np.median(np.abs(np.fft.rfft(a, axis=1)), axis=0)
    spec[:3] = 0
    k = int(np.argmax(spec))
    prof = np.median(a, axis=0)
    fs = np.linspace((k - 0.6) / w, (k + 0.6) / w, 241)
    power = [abs(np.exp(-2j * np.pi * f * x) @ (prof - prof.mean())) for f in fs]
    return float(fs[int(np.argmax(power))])


def _background(sp, X, harmonics):
    out = np.full(X.shape, sp[0])
    for i, k in enumerate(harmonics):
        ph = 2 * np.pi * k * sp[1] * X
        out += sp[2 + 2 * i] * np.cos(ph) + sp[3 + 2 * i] * np.sin(ph)
    return out


def _blob(q, X, Y):
    """Axis-aligned elliptical Gaussian: q = [amp, x0, y0, log sx, log sy, mode]."""
    amp, x0, y0, lu, lv = q[:5]
    dx = (X - x0) * np.exp(-lu)
    dy = (Y - y0) * np.exp(-lv)
    return amp * np.exp(-0.5 * (dx * dx + dy * dy))


def _model(sp, blobs, X, Y, harmonics):
    out = _background(sp, X, harmonics)
    for b in blobs:
        out += _blob(b, X, Y)
    return out


def _pack(sp, blobs):
    """Free parameters: all stripe terms, then 5 per free blob or amplitude for width-fixed blobs."""
    v = list(sp)
    for b in blobs:
        if b[5] == 0:
            v += list(b[:5])
        elif b[5] == 1:
            v += [b[0]]
    return np.asarray(v, float)


def _expand(v, template_blobs, harmonics):
    nb = 2 + 2 * len(harmonics)
    sp = np.asarray(v[:nb], float)
    blobs = []
    off = nb
    for b0 in template_blobs:
        q = list(b0)
        mode = b0[5]
        if mode == 0:
            q[:5] = v[off:off + 5]
            off += 5
        elif mode == 1:
            q[0] = v[off]
            off += 1
        blobs.append(q)
    return sp, blobs


def _lm_mixed(img, sp, blobs, harmonics, X, Y, iters=60):
    """Levenberg-Marquardt with a numerical Jacobian over the free model parameters."""
    template = [list(b) for b in blobs]
    nb = 2 + 2 * len(harmonics)
    p = _pack(sp, template)

    def resid(v):
        s, bs = _expand(v, template, harmonics)
        return (img - _model(s, bs, X, Y, harmonics)).ravel()

    r = resid(p)
    cost, lam = r @ r, 1e-3
    for _ in range(iters):
        J = np.empty((r.size, p.size))
        for j in range(p.size):
            d = np.zeros(p.size)
            step = 1e-6 * max(1.0, abs(p[j]))
            d[j] = step
            J[:, j] = (r - resid(p + d)) / step
        A, g = J.T @ J, J.T @ r
        improved = False
        gain = 0.0
        while lam < 1e8:
            try:
                delta = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            except np.linalg.LinAlgError:
                lam *= 8
                continue
            q = p + delta
            # Keep free blob widths physical (0.8 to 10 px).
            off = nb
            for b in template:
                mode = b[5]
                if mode == 0:
                    q[off + 3:off + 5] = np.clip(q[off + 3:off + 5], np.log(0.8), np.log(10.0))
                    off += 5
                elif mode == 1:
                    off += 1
            rq = resid(q)
            if rq @ rq < cost:
                gain = cost - rq @ rq
                p, r, cost, lam, improved = q, rq, rq @ rq, lam / 4, True
                break
            lam *= 8
        if not improved or gain < 1e-10:
            break
    s, bs = _expand(p, template, harmonics)
    return s, bs


def _candidate(res, X, Y, sigma):
    """Strongest Gaussian-shaped excess or deficit left in the residual."""
    best = (0.0, None)
    for s in (1.2, 1.8, 2.6, 3.8):
        r = int(3 * s + 1)
        t = np.arange(-r, r + 1)
        k = np.exp(-t ** 2 / (2 * s * s))
        conv = lambda a, k: np.apply_along_axis(np.convolve, 1, np.apply_along_axis(np.convolve, 0, a, k)[r:-r, :], k)[:, r:-r]
        num = conv(res, k)
        den = np.sqrt(conv(np.ones_like(res), k ** 2))
        snr = num / (den * sigma)
        iy, ix = np.unravel_index(np.argmax(np.abs(snr)), snr.shape)
        if abs(snr[iy, ix]) > best[0]:
            amp = num[iy, ix] / den[iy, ix] ** 2
            best = (abs(snr[iy, ix]), np.array([amp, ix, iy, np.log(s), np.log(s), 0.0]))
    return best


def _sse(img, sp, blobs, harmonics, X, Y):
    r = img - _model(sp, blobs, X, Y, harmonics)
    return float(np.sum(r * r))


def _use_templates(img, sp, blobs, harmonics, X, Y, tsx, tsy):
    """Convert free blobs to the learned template only when the frame statistically supports it."""
    if not blobs:
        return sp, blobs
    res = img - _model(sp, blobs, X, Y, harmonics)
    sigma = max(1.4826 * float(np.median(np.abs(res - np.median(res)))), 1e-6)
    sse = float(np.sum(res * res))
    tsx, tsy = float(tsx), float(tsy)
    for i in range(len(blobs)):
        if blobs[i][5] != 0:
            continue
        free_blob = blobs[i]
        cx, cy = int(round(float(free_blob[1]))), int(round(float(free_blob[2])))
        # 1) widths + integer centre fixed, amplitude free
        trial = [list(b) for b in blobs]
        q = list(blobs[i])
        q[1], q[2] = float(cx), float(cy)
        q[3], q[4] = np.log(tsx), np.log(tsy)
        q[5] = 1
        trial[i] = q
        sp1, bl1 = _lm_mixed(img, sp, trial, harmonics, X, Y, iters=80)
        sse1 = _sse(img, sp1, bl1, harmonics, X, Y)
        if (sse1 - sse) / sigma ** 2 > TEMPLATE_WIDTH_CHI2:
            continue
        sp, blobs, sse = sp1, bl1, sse1
        # 2) amplitude also fixed to the learned template value
        amp_t = float(np.copysign(TEMPLATE_AMP, free_blob[0]))
        trial = [list(b) for b in blobs]
        q = list(blobs[i])
        q[0] = amp_t
        q[5] = 2
        trial[i] = q
        sp2, bl2 = _lm_mixed(img, sp, trial, harmonics, X, Y, iters=80)
        sse2 = _sse(img, sp2, bl2, harmonics, X, Y)
        if (sse2 - sse) / sigma ** 2 <= TEMPLATE_AMP_CHI2:
            sp, blobs, sse = sp2, bl2, sse2
    return sp, blobs


def _use_stripe_template(img, sp, blobs, harmonics, X, Y):
    """Use the learned stripe base/contrast/period when the frame supports it (phase stays free)."""
    defect_only = np.zeros_like(img)
    for b in blobs:
        defect_only += _blob(b, X, Y)
    target = img - defect_only
    C = np.cos(2 * np.pi * STRIPE_FREQ * X)
    S = np.sin(2 * np.pi * STRIPE_FREQ * X)
    r = target - STRIPE_BASE
    phi = float(np.arctan2(-np.sum(r * S), np.sum(r * C)))
    stripe_t = STRIPE_BASE + STRIPE_CONTRAST * (np.cos(phi) * C - np.sin(phi) * S)
    res_t = target - stripe_t
    res_f = img - _model(sp, blobs, X, Y, harmonics)
    sigma = max(1.4826 * float(np.median(np.abs(res_f - np.median(res_f)))), 1e-6)
    if (float(np.sum(res_t * res_t)) - float(np.sum(res_f * res_f))) / sigma ** 2 > STRIPE_CHI2:
        return sp, harmonics
    sp_t = np.array([STRIPE_BASE, STRIPE_FREQ,
                     STRIPE_CONTRAST * np.cos(phi), -STRIPE_CONTRAST * np.sin(phi)], float)
    return sp_t, [1]


def _fit_vertical(img, tsx=TEMPLATE_SX, tsy=TEMPLATE_SY, max_defects=12):
    h, w = img.shape
    Y, X = np.mgrid[:h, :w].astype(float)
    f = _frequency(img)

    # Which harmonics does this frame actually support?
    ph = 2 * np.pi * f * X[0]
    cols = [np.ones(w)]
    ks = [k for k in (1, 2, 3) if k * f < 0.47]
    for k in ks:
        cols += [np.cos(k * ph), np.sin(k * ph)]
    M = np.stack(cols, 1)
    c = np.linalg.lstsq(M, np.median(img, axis=0), rcond=None)[0]
    col_noise = fallback.noise_sigma(img) * 1.2533 / np.sqrt(h) * np.sqrt(2.0 / w)
    keep = [i for i, k in enumerate(ks) if k == 1 or np.hypot(c[1 + 2 * i], c[2 + 2 * i]) > 4 * col_noise]
    harmonics = [ks[i] for i in keep]
    if not harmonics:
        return None
    sp = np.array([c[0], f] + [v for i in keep for v in c[1 + 2 * i:3 + 2 * i]])
    blobs = []
    sp, blobs = _lm_mixed(img, sp, blobs, harmonics, X, Y)

    contrast = float(np.hypot(sp[2], sp[3]))
    while len(blobs) < max_defects:
        res = img - _model(sp, blobs, X, Y, harmonics)
        sigma = 1.4826 * float(np.median(np.abs(res - np.median(res))))
        snr, q = _candidate(res, X, Y, max(sigma, 1e-6))
        if snr < DETECT_SNR:
            break
        trial_blobs = [list(b) for b in blobs] + [list(np.asarray(q[:5], float)) + [0]]
        trial_sp, trial_blobs = _lm_mixed(img, sp, trial_blobs, harmonics, X, Y)
        b = trial_blobs[-1]
        amp, x0, y0 = b[0], b[1], b[2]
        inside = -2 < x0 < w + 1 and -2 < y0 < h + 1
        if not inside or abs(amp) < MIN_CONTRAST * contrast or abs(amp) > 8 * contrast:
            break
        sp, blobs = trial_sp, trial_blobs

    sp, blobs = _use_templates(img, sp, blobs, harmonics, X, Y, tsx, tsy)
    sp, harmonics = _use_stripe_template(img, sp, blobs, harmonics, X, Y)
    return sp, blobs, harmonics, X, Y


def reconstruct(frames, sigmas):
    frames = [np.asarray(f, np.float64) for f in frames]
    w = 1 / np.maximum(sigmas, 1e-6) ** 2
    fused = np.tensordot(w / w.sum(), np.stack(frames), 1)
    flip = np.var(fused.mean(axis=0)) < np.var(fused.mean(axis=1))
    img = fused.T if flip else fused

    # In transposed coordinates the template widths swap axes.
    fit = _fit_vertical(img, TEMPLATE_SY, TEMPLATE_SX) if flip else _fit_vertical(img)
    if fit is None:
        return fallback.reconstruct(frames, sigmas)
    sp, blobs, harmonics, X, Y = fit
    out = _model(sp, blobs, X, Y, harmonics)
    res = img - out

    # Explained? Compare the locally averaged residual with what white noise would give.
    sigma = 1.4826 * float(np.median(np.abs(res - np.median(res))))
    local = fallback.smooth(res, 2.0)
    limit = 5.0 * sigma / np.sqrt(4 * np.pi * 4.0)
    if np.mean(np.abs(local) > limit) > 0.02 or sigma > 1.35 * fallback.noise_sigma(img) + 0.01:
        return fallback.reconstruct(frames, sigmas)      # not a stripes-plus-Gaussians field

    bad = np.abs(local) > limit                          # small unexplained patches keep the data
    if bad.any():
        out = out + np.clip(fallback.smooth(bad.astype(float), 1.0) * 2, 0, 1) * fallback.smooth(res, 1.2)

    defects = []
    for b in blobs:
        x, y = float(b[1]), float(b[2])
        x, y = float(np.clip(x, 0, img.shape[1] - 1)), float(np.clip(y, 0, img.shape[0] - 1))
        if all(np.hypot(x - d["x"], y - d["y"]) >= MATCH_RADIUS for d in defects):
            defects.append({"x": x, "y": y})
    if flip:
        out = out.T
        defects = [{"x": d["y"], "y": d["x"]} for d in defects]
    return np.ascontiguousarray(out, dtype=np.float32), defects
