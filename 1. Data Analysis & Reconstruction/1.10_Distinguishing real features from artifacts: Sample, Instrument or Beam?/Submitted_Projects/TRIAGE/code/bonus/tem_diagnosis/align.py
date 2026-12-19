"""Module 2: frame alignment.

[cisTEM: Unblur] each frame is aligned against the sum of all *other* frames; the sum is rebuilt and the alignment
repeated until the shifts stop changing.
[adapted: FrealignX Eq. 10] the stage log is a measurement of the shift, so it enters as a Gaussian prior
(sigma = the 0.02 nm readout error). Alignment maximizes  log L(shift) + log prior(shift).
[adapted: cisTEM matched filter, Eqs. 4, 7] the full-range search uses cross-correlation weighted by the spectral
SNR (noise-whitened, signal-weighted), so noise-dominated frequencies don't decide the peak.
[new] the drift test compares the image-only optimum with the stage log in units of their combined uncertainty
(readout error and the alignment precision from the curvature of log L), and as a likelihood ratio.

Shift convention: s_k is the (dx, dy) in px that, applied with fshift, brings frame k onto frame 0's specimen
coordinates (content moves by +s). Case.stage_px gives the stage-log value of s.
"""
import itertools

import numpy as np

from .noise import cosine_mask, freq_radius

EDGE = 6  # px of cosine fall-off on alignment masks (wider than the local search range)


def fshift(a, dx, dy):
    """Sub-pixel shift by Fourier phase ramp (content moves by +dx, +dy). Unitary: white noise keeps its variance."""
    ky = np.fft.fftfreq(a.shape[0])[:, None]
    kx = np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def margin(shifts, extra=2, cap=40):
    return int(min(np.ceil(np.abs(shifts).max()) + extra, cap))


def aligned_crops(A, s):
    """Frames shifted onto frame 0 and cropped to the region every frame covers."""
    t = margin(s)
    return np.stack([fshift(a, *sk)[t:-t, t:-t] for a, sk in zip(A, s)]), t


def cc_grid(b, g, dxs, dys):
    """CC(dx, dy) = sum_x g(x) * b(x - d) for every (dx, dy) on a grid, by matrix DFT (exact sub-pixel, no
    interpolation). Returns array [len(dys), len(dxs)]."""
    m0, m1 = b.shape
    M = np.conj(np.fft.fft2(g)) * np.fft.fft2(b) / b.size
    ey = np.exp(-2j * np.pi * np.outer(dys, np.fft.fftfreq(m0)))
    ex = np.exp(-2j * np.pi * np.outer(np.fft.fftfreq(m1), dxs))
    return (ey @ M @ ex).real


def _quad_peak(z, xs, ys):
    """Sub-grid peak and curvature of z around its maximum (2D quadratic fit on the 3x3 neighbourhood)."""
    iy, ix = np.unravel_index(np.argmax(z), z.shape)
    iy = min(max(iy, 1), z.shape[0] - 2)
    ix = min(max(ix, 1), z.shape[1] - 2)
    hx, hy = xs[1] - xs[0], ys[1] - ys[0]
    w = z[iy - 1:iy + 2, ix - 1:ix + 2]
    gx = (w[1, 2] - w[1, 0]) / (2 * hx)
    gy = (w[2, 1] - w[0, 1]) / (2 * hy)
    hxx = (w[1, 2] - 2 * w[1, 1] + w[1, 0]) / hx ** 2
    hyy = (w[2, 1] - 2 * w[1, 1] + w[0, 1]) / hy ** 2
    hxy = (w[2, 2] - w[2, 0] - w[0, 2] + w[0, 0]) / (4 * hx * hy)
    H = np.array([[hxx, hxy], [hxy, hyy]])
    try:
        d = -np.linalg.solve(H, [gx, gy])
        if np.abs(d).max() > max(hx, hy):
            d = np.zeros(2)
    except np.linalg.LinAlgError:
        d = np.zeros(2)
    return np.array([xs[ix] + d[0], ys[iy] + d[1]]), H, float(w[1, 1])


def local_search(b, g, center, prior=None, search=3.0):
    """Maximize log L(d) + log prior(d) around `center` (a shift relative to b's current position).
    log L is CC / noise variance; `prior` = (mu, sigma) in the same coordinates, or None.
    Returns best d, Hessian of log posterior at the peak, log posterior value, and the log L function."""
    def score(xs, ys):
        z = cc_grid(b, g, xs, ys)
        if prior is not None:
            mu, sig = prior
            z = z - ((xs[None, :] - mu[0]) ** 2 + (ys[:, None] - mu[1]) ** 2) / (2 * sig ** 2)
        return z
    xs = np.arange(-search, search + 1e-9, 0.25) + center[0]
    ys = np.arange(-search, search + 1e-9, 0.25) + center[1]
    d, _, _ = _quad_peak(score(xs, ys), xs, ys)
    xs = np.arange(-0.3, 0.3 + 1e-9, 0.03) + d[0]
    ys = np.arange(-0.3, 0.3 + 1e-9, 0.03) + d[1]
    d, H, val = _quad_peak(score(xs, ys), xs, ys)
    return d, H, val


def _snr_weighted_xcorr(a, b, w, noise):
    """Full-range cross-correlation map of a against b, whitened by the radial power and weighted by the spectral
    SNR S/(S+N) (a Wiener-type matched filter, after cisTEM Eqs. 4 and 7)."""
    fa = np.fft.fft2((a - a.mean()) * w)
    fb = np.fft.fft2((b - b.mean()) * w)
    r = np.rint(freq_radius(a.shape) * a.shape[0]).astype(int)
    nw = noise * (w ** 2).sum()
    pa = np.bincount(r.ravel(), (np.abs(fa) ** 2).ravel()) / np.bincount(r.ravel())
    pb = np.bincount(r.ravel(), (np.abs(fb) ** 2).ravel()) / np.bincount(r.ravel())
    p = np.sqrt(pa * pb)[r]
    snr = np.clip((p - nw) / np.maximum(p, 1e-12), 0, 1)
    return np.fft.ifft2(fa * np.conj(fb) / np.maximum(p, 1e-12) * snr).real


def pairwise_shifts(A, noise):
    """[new] Full-range image-only shifts for every frame pair, solved jointly by weighted least squares (every frame
    is effectively aligned against all others, as in Unblur, but over the whole field so large drift is found).
    Also reports, per pair, the ratio of the second-highest to the highest correlation peak: close to 1 means a
    periodic lattice makes the shift ambiguous."""
    n, m = A.shape[0], A.shape[1]
    w = cosine_mask(A.shape[1:], 16)
    rows, rhs, wts, amb = [], [], [], {}
    for i, j in itertools.combinations(range(n), 2):
        c = _snr_weighted_xcorr(A[i], A[j], w, noise)  # peak at d: fshift(A[j], d) ~ A[i]
        iy, ix = np.unravel_index(np.argmax(c), c.shape)
        d = np.array([(ix + m / 2) % m - m / 2, (iy + m / 2) % m - m / 2], dtype=float)
        yy, xx = np.indices(c.shape)
        far = np.hypot((xx - ix + m / 2) % m - m / 2, (yy - iy + m / 2) % m - m / 2) > 2.5
        amb[(i, j)] = float(c[far].max() / c[iy, ix])
        row = np.zeros(n)
        row[j], row[i] = 1, -1  # s_j - s_i = d
        rows.append(row)
        rhs.append(d)
        wts.append(max(c[iy, ix], 1e-9))
    X = np.array(rows)[:, 1:]  # gauge: s_0 = 0
    W = np.sqrt(np.array(wts))[:, None]
    sol, *_ = np.linalg.lstsq(X * W, np.array(rhs) * W, rcond=None)
    s = np.vstack([[0.0, 0.0], sol])
    resid = np.array(rhs) - np.array(rows) @ s
    return s, amb, float(np.abs(resid).max())


def unblur(A, s_init, noise, prior_mu=None, prior_sigma=None, n_iter=8, search=3.0, tol=0.01):
    """[cisTEM: Unblur, adapted] leave-one-out alignment by maximum (posterior) likelihood.
    A: Anscombe frames (camera coordinates). noise: per-pixel noise variance of A.
    prior_mu / prior_sigma: stage-log shifts and their error (px; scalar or one value per frame), or None for
    image-only. Measured on these data: the log error accumulates step by step (a random walk), so use
    stage_prior_sigma(case).
    Returns shifts (n, 2), per-frame precision (n, 2) from the curvature of log L, and iterations used."""
    n = A.shape[0]
    s = np.array(s_init, dtype=float)
    var_eff = noise * (1 + 1 / (n - 1))
    prec = np.full((n, 2), np.nan)
    for it in range(n_iter):
        B, t = aligned_crops(A, s)
        W2 = cosine_mask(B.shape[1:], EDGE) ** 2
        new = s.copy()
        for k in range(n):
            R = (B.sum(0) - B[k]) / (n - 1)
            g = W2 * (R - R.mean()) / var_eff
            b = B[k] - B[k].mean()
            pr = None
            if prior_mu is not None:
                if k == 0:  # frame 0 defines the coordinates: the stage log is 0 there by construction
                    new[0] = 0.0
                    continue
                pr = (prior_mu[k] - s[k], float(np.broadcast_to(prior_sigma, (n,))[k]))
            d, H, _ = local_search(b, g, (0.0, 0.0), prior=pr, search=search)
            new[k] = s[k] + d
            if prior_mu is None:
                try:
                    prec[k] = np.sqrt(np.clip(np.diag(np.linalg.inv(-H)), 0, None))
                except np.linalg.LinAlgError:
                    pass
        if prior_mu is None:
            new -= new[0]
        change = np.abs(new - s).max()
        s = new
        if change < tol:
            break
    return s, prec, it + 1


def stage_prior_sigma(readout_px, n):
    """Per-frame error of the stage log relative to frame 0. Step 1 found (real data, label-free) that the
    image-minus-log offset grows with frame index while the step-to-step difference stays ~0.02 nm and consecutive
    offsets are strongly correlated (0.6-0.95): a random walk with the README's 0.02 nm per step."""
    return readout_px * np.sqrt(np.maximum(np.arange(n), 1))


def pair_drift_scan(A, s_log, noise, k, ref=None):
    """[new] Does frame k follow the stage log relative to frame `ref` (default k-1)? Both frames are shifted by
    the log, then a full-field masked normalized cross-correlation (Padfield 2012, skimage) looks for any extra
    shift, refined sub-pixel by likelihood. Returns the extra shift d (px), the pair correlation over the noise
    ceiling at the log position (q0) and at log + d (q1), on the same crop. A real drift gives gain = q1 - q0 > 0;
    a repeating lattice gives near-equal peaks and gain ~ 0 (undetectable, reported as such).
    Pairwise rather than leave-one-out: once drift starts, most frames are displaced and a leave-one-out reference
    built from them is itself misaligned."""
    from skimage.registration import phase_cross_correlation
    ref = k - 1 if ref is None else ref
    m = A.shape[1]
    a0 = fshift(A[ref], *s_log[ref])
    a1 = fshift(A[k], *s_log[k])
    def valid(sh):
        b = np.ceil(np.abs(sh)).astype(int) + 1
        v = np.zeros((m, m), bool)
        v[b[1]:m - b[1], b[0]:m - b[0]] = True
        return v
    shift = phase_cross_correlation(a0, a1, reference_mask=valid(s_log[ref]), moving_mask=valid(s_log[k]),
                                    overlap_ratio=0.5)
    shift = shift[0] if isinstance(shift, tuple) else shift
    d = np.array([shift[1], shift[0]], dtype=float)
    tt = margin(np.vstack([s_log[ref], s_log[k], s_log[k] + d]))
    c0 = a0[tt:-tt, tt:-tt]
    g = cosine_mask(c0.shape, EDGE) ** 2 * (c0 - c0.mean()) / (2 * noise)
    b = fshift(A[k], *(s_log[k] + d))[tt:-tt, tt:-tt]
    dd, _, _ = local_search(b - b.mean(), g, (0.0, 0.0), search=1.0)
    d = d + dd
    # refine the no-drift position too, within the log's own error, so q0 is not penalized by readout error
    b0 = fshift(A[k], *s_log[k])[tt:-tt, tt:-tt]
    d0, _, _ = local_search(b0 - b0.mean(), g, (0.0, 0.0), search=0.5)
    def q(sh):
        bb = fshift(A[k], *sh)[tt:-tt, tt:-tt]
        sa, sb = max(c0.var() - noise, 1e-9), max(bb.var() - noise, 1e-9)
        ceil = np.sqrt(sa / (sa + noise) * sb / (sb + noise))
        return float(np.corrcoef(bb.ravel(), c0.ravel())[0, 1] / ceil)
    return d, q(s_log[k] + d0), q(s_log[k] + d)


def loo_quality(A, s, noise):
    """Correlation of each aligned frame with the mean of the others, divided by the highest value Poisson noise
    allows (the noise ceiling sqrt(SNR_k/(1+SNR_k) * SNR_R/(1+SNR_R))). 1 = identical specimen up to noise."""
    n = A.shape[0]
    B, t = aligned_crops(A, s)
    q = np.zeros(n)
    for k in range(n):
        R = (B.sum(0) - B[k]) / (n - 1)
        b = B[k]
        sb = max(b.var() - noise, 1e-9)
        sr = max(R.var() - noise / (n - 1), 1e-9)
        ceil = np.sqrt(sb / (sb + noise) * sr / (sr + noise / (n - 1)))
        q[k] = np.corrcoef(b.ravel(), R.ravel())[0, 1] / ceil
    return q


def drift_evidence(A, s_log, s_post, s_img, noise, readout_px, prec):
    """[new] For each frame k: the image-only shift minus the stage log (px), that offset in units of the readout
    error combined with the alignment precision (z), and how much the image-only alignment improves the
    leave-one-out correlation over the stage-prior alignment (gain, in noise-ceiling units). A repeating lattice
    gives near-equal optima, so the gain stays near 0: drift by a whole lattice period is honestly undetectable."""
    q_img, q_post = loo_quality(A, s_img, noise), loo_quality(A, s_post, noise)
    out = []
    for k in range(1, A.shape[0]):
        sig = np.sqrt(readout_px ** 2 + np.nan_to_num(prec[k], nan=0.0) ** 2)
        resid = s_img[k] - s_log[k]
        out.append(dict(frame=k, resid_x=resid[0], resid_y=resid[1], resid_px=float(np.hypot(*resid)),
                        z=float(np.hypot(*(resid / sig))), gain=float(q_img[k] - q_post[k]),
                        q_img=float(q_img[k]), q_post=float(q_post[k])))
    return out
