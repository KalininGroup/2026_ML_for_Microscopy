"""Image-only estimation of the difference of two Gaussian blurs (no hidden state)."""
import numpy as np

try:                                                   # multi-threaded FFT (the twin's clock counts computing time)
    import scipy.fft as _sfft

    def _fft2(x):
        return _sfft.fft2(x, workers=-1)

    def _ifft2(x):
        return _sfft.ifft2(x, workers=-1)
except ImportError:                                    # numpy only
    _fft2, _ifft2 = np.fft.fft2, np.fft.ifft2

_WIN = {}
_LP = {}


def _spec(im, blk=4):
    im = np.asarray(im, float)
    h, w = im.shape
    key = (h, w)
    if key not in _WIN:
        _WIN[key] = np.outer(np.hanning(h), np.hanning(w))
    x = (im - im.mean()) * _WIN[key]
    P = np.abs(_fft2(x)) ** 2
    P = np.fft.fftshift(P)
    hb, wb = h // blk, w // blk
    P = P[:hb * blk, :wb * blk].reshape(hb, blk, wb, blk).mean(axis=(1, 3))
    ky = (np.arange(h) - h // 2) / h
    kx = (np.arange(w) - w // 2) / w
    ky = ky[:hb * blk].reshape(hb, blk).mean(1)
    kx = kx[:wb * blk].reshape(wb, blk).mean(1)
    KX, KY = np.meshgrid(kx, ky)
    return P, KX, KY


def blur_difference(im_a, im_b, kmin=0.008, kmax=0.42, snr_min=3.0):
    """Fit log(P_a / P_b) = c0 - 4 pi^2 k^T (S_a - S_b) k with S_a - S_b = [[D + p, q], [q, D - p]] (pixel^2).
    Returns dict(D, p, q, n) or None if too few usable frequencies."""
    Pa, KX, KY = _spec(im_a)
    Pb, _, _ = _spec(im_b)
    K = np.hypot(KX, KY)
    hi = K > 0.44
    Na, Nb = np.median(Pa[hi]), np.median(Pb[hi])
    Sa, Sb = Pa - Na, Pb - Nb
    sel = (K > kmin) & (K < kmax) & (Sa > snr_min * Na) & (Sb > snr_min * Nb) & (KY >= 0)
    n = int(sel.sum())
    if n < 12:
        return None
    y = np.log(Sa[sel] / Sb[sel])
    kx, ky = KX[sel], KY[sel]
    c = -4 * np.pi ** 2
    X = np.column_stack([np.ones(n), c * (kx ** 2 + ky ** 2), c * (kx ** 2 - ky ** 2), c * 2 * kx * ky])
    # weights: variance of log of a noisy power ~ (N/S)^2 + 1/blk^2 terms
    var = ((Pa[sel] / Sa[sel]) ** 2 + (Pb[sel] / Sb[sel]) ** 2) / 8.0
    wgt = 1.0 / var
    W = np.sqrt(wgt)
    beta, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    chi2 = float(np.sum(((X @ beta - y) * W) ** 2) / max(n - 4, 1))     # ~1 if the Gaussian-blur model fits
    XW = X * W[:, None]
    try:                                                                 # standard error of D (fit residual scaled)
        sD = float(np.sqrt(np.linalg.inv(XW.T @ XW)[1, 1] * max(chi2, 1e-12)))
    except np.linalg.LinAlgError:
        sD = float("inf")
    return dict(c0=beta[0], D=beta[1], p=beta[2], q=beta[3], n=n, kmax_used=float(K[sel].max()), chi2=chi2, sD=sD)


def _smooth(x, s):
    """Separable Gaussian smoothing (sigma s pixels, reflected edges)."""
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(np.asarray(x, float), s, mode="reflect", truncate=3.0)
    except ImportError:
        pass
    r = int(np.ceil(3 * s))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    y = np.pad(x, ((r, r), (0, 0)), mode="reflect")
    y = sum(k[i] * y[i:i + x.shape[0]] for i in range(2 * r + 1))
    y = np.pad(y, ((0, 0), (r, r)), mode="reflect")
    return sum(k[i] * y[:, i:i + x.shape[1]] for i in range(2 * r + 1))


_HP_S = 2.0
_HP_VAR = None


def _hp_var():
    """Variance of white noise of unit variance after the high-pass x - smooth(x, _HP_S)."""
    global _HP_VAR
    if _HP_VAR is None:
        d = np.zeros((41, 41)); d[20, 20] = 1.0
        _HP_VAR = float(np.sum((d - _smooth(d, _HP_S)) ** 2))
    return _HP_VAR


def _otsu(v, nb=128):
    h, e = np.histogram(v, nb)
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def contrast_to_noise(im_a, im_b, sat=255):
    """Bright-phase / dark-phase contrast-to-noise per pixel of one frame, from two frames of the same field with the
    same (symmetric) blur, e.g. a focus pair taken at focus. Contrast: mean of the bright class minus mean of the
    dark class (Otsu split of the smoothed mean frame); noise: shot noise of the dark class from the high-pass of the
    difference of the two frames (white noise; the specimen cancels). Saturated pixels read low (conservative).
    Returns dict(cnr, contrast, sigma, frac_bright, frac_sat) or None."""
    a = np.asarray(im_a, float); b = np.asarray(im_b, float)
    m = 0.5 * (a + b)
    s = _smooth(m, 1.5)
    thr = _otsu(s)
    hi = s > thr
    if hi.mean() < 0.01 or hi.mean() > 0.99:
        return None
    contrast = float(m[hi].mean() - m[~hi].mean())
    d = a - b
    hp = d - _smooth(d, _HP_S)
    lo = _smooth((~hi).astype(float), 2.0) > 0.999                     # dark class, away from its edges
    if lo.sum() < 1000:
        return None
    sigma = float(np.sqrt(np.mean(hp[lo] ** 2) / (2 * _hp_var())))
    return dict(cnr=contrast / max(sigma, 1e-9), contrast=contrast, sigma=sigma, frac_bright=float(hi.mean()),
                frac_sat=float(np.mean(np.maximum(a, b) >= sat)))


def image_shift(im_a, im_b):
    """Shift (dx, dy) in pixels of im_a relative to im_b (phase correlation, sub-pixel parabola)."""
    a = np.asarray(im_a, float); b = np.asarray(im_b, float)
    h, w = a.shape
    win = _WIN.get((h, w))
    if win is None:
        win = _WIN[(h, w)] = np.outer(np.hanning(h), np.hanning(w))
    Fa = _fft2((a - a.mean()) * win)
    Fb = _fft2((b - b.mean()) * win)
    R = Fa * np.conj(Fb)
    lp = _LP.get((h, w))
    if lp is None:
        ky = np.fft.fftfreq(h)[:, None]; kx = np.fft.fftfreq(w)[None, :]
        lp = _LP[(h, w)] = np.exp(-(kx ** 2 + ky ** 2) / (2 * 0.08 ** 2))
    R = R / (np.abs(R) + 1e-9) * lp                                              # whitened, low-pass
    c = np.real(_ifft2(R))
    iy, ix = np.unravel_index(np.argmax(c), c.shape)

    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp
        return 0.0 if den >= 0 else 0.5 * (cm - cp) / den
    dy = sub(c[(iy - 1) % h, ix], c[iy, ix], c[(iy + 1) % h, ix])
    dx = sub(c[iy, (ix - 1) % w], c[iy, ix], c[iy, (ix + 1) % w])
    sy = iy + dy; sx = ix + dx
    if sy > h / 2: sy -= h
    if sx > w / 2: sx -= w
    return float(sx), float(sy)
