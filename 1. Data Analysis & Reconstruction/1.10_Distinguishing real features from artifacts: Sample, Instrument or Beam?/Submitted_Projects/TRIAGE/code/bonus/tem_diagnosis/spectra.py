"""Module 3 (Fourier family): power spectra, spectral SNR, Thon-ring fit, Fourier ring correlation, Bragg spots.

All spectra are of Anscombe frames normalized so that Poisson noise has power `noise` (≈1) at every frequency;
SSNR(k) = P(k)/noise - 1 is then the spectral signal-to-noise ratio, the quantity cisTEM's matched filter and
reconstruction weighting are built on (Eqs. 6-8).
"""
import numpy as np

from .noise import cosine_mask, power2d


def wavelength_A(kV):
    V = kV * 1e3
    return 12.2643 / np.sqrt(V * (1 + 0.97845e-6 * V))


def ring_index(shape):
    ky = np.fft.fftfreq(shape[0])[:, None] * shape[0]
    kx = np.fft.fftfreq(shape[1])[None, :] * shape[1]
    return np.rint(np.hypot(kx, ky)).astype(int)


def radial(p2d):
    """Ring mean and number of Fourier pixels per integer ring, rings 0..m/2."""
    r = ring_index(p2d.shape)
    nmax = p2d.shape[0] // 2
    n = np.bincount(r.ravel(), minlength=nmax + 1)[:nmax + 1]
    s = np.bincount(r.ravel(), p2d.ravel(), minlength=nmax + 1)[:nmax + 1]
    return s / np.maximum(n, 1), n


def ssnr_profile(A, noise=1.0, edge=12):
    """[adapted: cisTEM rotational power spectrum] mean over frames of the ring-averaged SSNR, with its standard
    error from the exponential statistics of |F|² (std = mean / sqrt(independent pixels))."""
    w = cosine_mask(A.shape[1:], edge)
    prof = np.mean([radial(power2d(a, w))[0] for a in A], axis=0)
    _, n = radial(np.zeros(A.shape[1:]))
    se = prof / np.sqrt(np.maximum(n / 2, 1) * len(A))
    return prof / noise - 1, se / noise, n


# ---------------------------------------------------------------- Thon rings (CTFFIND4-style 1D search)

def ctf2(k, df_A, cs_A, lam, amp=0.07):
    """Squared CTF on a radial frequency grid k (1/Å). df > 0 = underfocus."""
    chi = np.pi * lam * df_A * k ** 2 - 0.5 * np.pi * cs_A * lam ** 3 * k ** 4
    return (np.sqrt(1 - amp ** 2) * np.sin(chi) + amp * np.cos(chi)) ** 2


DF_GRID_NM = np.arange(-4000, 4001, 2.0)
CS_MM = (1.2,)  # fixed: freeing Cs (0, 1.2, 2.7 mm) biased defocus by ~20 nm on the twin, whose Cs is 1.2 mm;
#                 for detecting a *change* of defocus the exact Cs matters little


def ring_fit(y, se, k, lam, r_lo=4):
    """[cisTEM: CTFFIND4, 1D search on the radial average, adapted] Does an oscillating CTF² term explain the radial
    SSNR better than a smooth background of the same flexibility?
      null: y = poly4(k)              alt: y = poly2(k) + (a0 + a1 k) * CTF²(k; df, Cs)
    Both have 5 parameters. Weighted least squares with the noise standard error; returns the best
    delta-chi² = chi²_null - chi²_alt over the defocus grid (at fixed Cs), with its df and Cs.
    The search over ~12 000 models inflates delta-chi² even on pure noise, so the result is only meaningful
    against the noise null computed with `ring_null`."""
    sl = slice(r_lo, len(y))
    y, se, k = y[sl], np.maximum(se[sl], 1e-12), k[sl]
    u = k / k.max()
    wts = 1 / se
    P0 = np.stack([u ** i for i in range(5)], 1)
    c0, *_ = np.linalg.lstsq(P0 * wts[:, None], y * wts, rcond=None)
    chi0 = (((P0 @ c0) - y) * wts) ** 2
    chi0 = chi0.sum()
    best = (-np.inf, np.nan, np.nan)
    base = np.stack([u ** 0, u, u ** 2], 1)
    for cs in CS_MM:
        C = ctf2(k[None, :], DF_GRID_NM[:, None] * 10, cs * 1e7, lam)  # (ndf, nk)
        X = np.concatenate([np.broadcast_to(base, (len(C),) + base.shape), (C * 1)[..., None],
                            (C * u)[..., None]], axis=2) * wts[None, :, None]
        yw = y * wts
        XtX = np.einsum("dki,dkj->dij", X, X) + 1e-9 * np.eye(5)
        Xty = np.einsum("dki,k->di", X, yw)
        coef = np.linalg.solve(XtX, Xty[..., None])[..., 0]
        res = np.einsum("dki,di->dk", X, coef) - yw
        chi = (res ** 2).sum(1)
        # require a positive CTF amplitude: rings must add signal, not subtract it
        amp_ok = (coef[:, 3] + coef[:, 4] * 0.5) > 0
        chi = np.where(amp_ok, chi, np.inf)
        i = int(np.argmin(chi))
        if chi0 - chi[i] > best[0]:
            best = (float(chi0 - chi[i]), float(DF_GRID_NM[i]), cs)
    return dict(dchi2=best[0], df_nm=best[1], cs_mm=best[2])


def ring_null(shape, n_frames, pixel_A, kV, n_sim=100, counts=2000.0, seed=0):
    """Distribution of the best delta-chi² on pure Poisson noise (no specimen) with the same geometry: the
    look-elsewhere-corrected threshold for 'rings are detected'."""
    from .noise import anscombe
    rng = np.random.default_rng(seed)
    lam = wavelength_A(kV)
    out = []
    for _ in range(n_sim):
        A = anscombe(rng.poisson(counts, (n_frames,) + shape).astype(float))
        y, se, _ = ssnr_profile(A)
        k = np.arange(len(y)) / (shape[0] * pixel_A)
        out.append(ring_fit(y, se, k, lam)["dchi2"])
    return np.array(out)


# ---------------------------------------------------------------- Fourier ring correlation

def frc(b1, b2, noise=1.0, edge=6):
    """[adapted: cisTEM FSC] ring correlation of two aligned crops, the value expected if the specimen did not
    change (from each frame's own SSNR: sqrt(S1 S2 / P1 P2)), and the ring sizes. A focus change can make rings
    negative (contrast reversal); damage only pulls them toward 0; misregistration lowers high rings smoothly."""
    w = cosine_mask(b1.shape, edge)
    f1 = np.fft.fft2((b1 - b1.mean()) * w)
    f2 = np.fft.fft2((b2 - b2.mean()) * w)
    r = ring_index(b1.shape)
    nmax = b1.shape[0] // 2
    num = np.bincount(r.ravel(), (f1 * np.conj(f2)).real.ravel(), nmax + 1)[:nmax + 1]
    p1 = np.bincount(r.ravel(), (np.abs(f1) ** 2).ravel(), nmax + 1)[:nmax + 1]
    p2 = np.bincount(r.ravel(), (np.abs(f2) ** 2).ravel(), nmax + 1)[:nmax + 1]
    n = np.bincount(r.ravel(), minlength=nmax + 1)[:nmax + 1]
    N = noise * (w ** 2).sum() * n
    obs = num / np.sqrt(np.maximum(p1 * p2, 1e-12))
    exp = np.sqrt(np.clip(p1 - N, 0, None) * np.clip(p2 - N, 0, None)) / np.sqrt(np.maximum(p1 * p2, 1e-12))
    return obs, exp, n


# ---------------------------------------------------------------- Bragg spots (crystals)

def bragg_spots(A, noise=1.0, min_ssnr=20.0, edge=12, max_spots=12):
    """Strongest isolated Fourier peaks of the frame-averaged spectrum (shift-invariant, so stage moves don't
    affect them), and their SSNR in each frame. Returns (positions, ssnr[frames, spots])."""
    from scipy.ndimage import maximum_filter
    w = cosine_mask(A.shape[1:], edge)
    P = np.stack([power2d(a, w) for a in A]) / noise
    Pm = P.mean(0)
    r = ring_index(Pm.shape)
    cand = (Pm == maximum_filter(Pm, 5, mode="wrap")) & (Pm - 1 > min_ssnr) & (r >= 3)
    iy, ix = np.nonzero(cand)
    keep = ix <= Pm.shape[1] // 2  # Friedel pairs: keep one half
    iy, ix = iy[keep], ix[keep]
    order = np.argsort(-Pm[iy, ix])[:max_spots]
    iy, ix = iy[order], ix[order]
    s = np.stack([P[:, max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].sum((1, 2)) for y, x in zip(iy, ix)], 1) \
        if len(iy) else np.zeros((len(A), 0))
    return np.stack([iy, ix], 1), s
