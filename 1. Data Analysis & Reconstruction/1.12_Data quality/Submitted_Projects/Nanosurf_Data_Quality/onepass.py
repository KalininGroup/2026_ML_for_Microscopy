"""Image quality from ONE AFM scan direction. No backward pass, no reference, no training. Needs afmq.py on the path.

  fidelity   0-1. Predicted 1 - error/variance, mean over four octaves of feature size, times clean and guard
  blur_nm    feedback blur length along the scan line
  frc_nm     resolution from splitting the pixels in two (checkerboard), a model-free cross-check

Model of the power spectrum: P(kx, ky) = S(|k|) H(kx) + N(kx)
  S  surface, the same in every direction (amplitude, correlation length, slope)     H  first-order feedback, acts along the line only
  N  noise, any shape along kx, but flat along ky, because one line knows nothing about the next
A blunt tip looks like a smooth surface, and noise that repeats on every line looks like surface. One image cannot tell these apart."""
import numpy as np
from scipy.optimize import minimize
import afmq


def _power(z): return np.abs(np.fft.fft2(z * np.outer(np.hanning(z.shape[0]), np.hanning(z.shape[1])))) ** 2


def spectral_model(z, px):
    """Whittle maximum-likelihood fit of the model above to the binned spectrum of z (flattened, fast axis = columns)."""
    ny, nx = z.shape; P = _power(z)[:, :nx // 2 + 1]; P = P / P.mean(); tp = (2 * np.pi) ** 2; nk = 10
    fy, fx = np.abs(np.fft.fftfreq(ny, px)), np.arange(nx // 2 + 1) / (nx * px); FY, FX = np.meshgrid(fy, fx, indexing="ij")
    edge = lambda lo, mid, n, k: np.unique(np.r_[np.arange(lo, mid), np.geomspace(mid, n // 2 + 1, k).round()].astype(int))
    ex, ey = edge(3, 12, nx, 26), edge(1, 10, ny, 24); sh = (len(ey) - 1, len(ex) - 1)
    Y, X = np.meshgrid(np.digitize(np.round(fy * ny * px).astype(int), ey) - 1, np.digitize(np.arange(nx // 2 + 1), ex) - 1, indexing="ij")
    ok = (Y >= 0) & (Y < sh[0]) & (X >= 0) & (X < sh[1]); q = (Y * sh[1] + X)[ok]; cnt = np.bincount(q, minlength=sh[0] * sh[1])
    binned = lambda t: (np.bincount(q, t[ok], len(cnt)) / np.maximum(cnt, 1)).reshape(sh)
    D, K2, f, f2 = binned(P), binned(FX ** 2 + FY ** 2), binned(FX)[0], binned(FX ** 2)[0]; W = np.minimum(cnt, 60).reshape(sh)      # cap: no size range dominates
    knots = np.linspace(np.log(f[0]), np.log(f[-1]), nk); B = np.array([np.interp(np.log(f), knots, e) for e in np.eye(nk)])
    parts = lambda p, k2, fx2: (np.exp(p[0]) * (1 + tp * k2 * np.exp(2 * p[1])) ** (-1 - p[2]), 1 / (1 + fx2 * np.exp(2 * p[3])))

    def cost(p):
        S, H = parts(p, K2, f2[None]); N = np.exp(p[4:] @ B); M = S * H + N; u = tp * K2 * np.exp(2 * p[1]); R = W * (1 / M - D / M ** 2); SH = R * S * H; d = np.diff(p[4:], 2)
        g = np.r_[SH.sum(), (SH * -2 * (1 + p[2]) * u / (1 + u)).sum(), (SH * -np.log1p(u)).sum() + 4 * (p[2] - .8), (SH * -2 * f2 * np.exp(2 * p[3]) * H).sum(), B @ (R.sum(0) * N)]
        g[4:-2] += 4 * d; g[5:-1] -= 8 * d; g[6:] += 4 * d
        return (W * (np.log(M) + D / M)).sum() + 2 * (d ** 2).sum() + 2 * (p[2] - .8) ** 2, g      # weak priors: smooth noise spectrum, ordinary slope

    n0 = np.interp(knots, np.log(f), np.log(np.median(D[-3:], 0) + 1e-9)); lim = [(-12, 14), np.log([.3, 60]), (.05, 8), np.log([.5, 150])] + [(-25, 12)] * nk
    fits = [minimize(cost, np.r_[np.log(D[:6, :6].mean()), np.log(7), .6, np.log(L0), n0], jac=True, method="L-BFGS-B", bounds=lim, options=dict(maxiter=400)) for L0 in (4., 25.)]
    p = min(fits, key=lambda r: r.fun).x; FX, FY = FX[:, 1:], FY[:, 1:]; S, H = parts(p, FX ** 2 + FY ** 2, FX ** 2); L = float(np.exp(p[3]))
    N = np.exp(np.interp(np.log(np.maximum(fx[1:], f[0])), np.log(f), p[4:] @ B))[None]; r2 = (FX ** 2 + FY ** 2) * px * px; h = H * (1 - 1j * FX * L); fid = []
    for s in (.6, 1.2, 2.4, 4.8):                                  # pixels; error = blurred-away detail + noise, after the best whole-pixel shift
        G = (np.exp(-tp / 2 * s * s * r2) - np.exp(-tp * 2 * s * s * r2)) ** 2
        fid.append(max(0., max(1 - (G * (S * np.abs(1 - h * np.exp(2j * np.pi * FX * px * l)) ** 2 + N)).sum() / (G * S).sum() for l in range(-3, 13))))
    return dict(model=float(np.mean(fid)), blur_nm=L, slope=float(p[2]))


def checker_frc(z, px):
    """Ring correlation of the two diagonal halves of each 2 x 2 block, offset corrected. Returns resolution (nm, 50% level). Trust it only for raw data."""
    z = z[:z.shape[0] // 2 * 2, :z.shape[1] // 2 * 2]; n, m = z.shape[0] // 2, z.shape[1] // 2; w = np.outer(np.hanning(n), np.hanning(m)); fy, fx = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(m)[None]
    q = np.round(np.hypot(fy, fx * 1.0) * n).astype(int).ravel(); ring = lambda t: np.bincount(q, t.ravel()); c = 0
    for u, v, dx in ((z[::2, ::2], z[1::2, 1::2], .5), (z[::2, 1::2], z[1::2, ::2], -.5)):
        F, G = np.fft.fft2(u * w), np.fft.fft2(v * w) * np.exp(-2j * np.pi * (fy * .5 + fx * dx)); c = c + ring((F * G.conj()).real) / np.sqrt(ring(np.abs(F) ** 2) * ring(np.abs(G) ** 2) + 1e-30) / 2
    k = np.arange(len(c)) / (n * 2 * px); c, k = c[k <= .25 / px], k[k <= .25 / px]; bad = np.where((np.convolve(c, np.ones(7) / 7, "same") < .5) & (k > .01))[0]; return float(1 / (k[bad[0]] if len(bad) else k[-1]))


def score(scan, size_nm):
    z = afmq.flatten(scan); px = size_nm / z.shape[1]; r = spectral_model(z, px); A = np.fft.rfft(z * np.hanning(z.shape[1]), axis=1); f = np.arange(A.shape[1]) / size_nm
    art = afmq.artifacts(z, z, dict(f=f, S=(A[1:] * A[:-1].conj()).real.mean(0))); clean = float(np.prod([1 - v for v in art.values()]))      # neighbouring lines stand in for the backward pass
    P = _power(z); gy, gx = (2 * np.abs(np.fft.fftfreq(n)) for n in z.shape); box = lambda a, b, c, d: P[np.ix_((gy >= a) & (gy <= b), (gx >= c) & (gx <= d))].mean() + 1e-30
    across, along = 10 * np.log10(box(.9, 1, .8, 1) / box(.1, .3, .8, 1)), 10 * np.log10(box(.8, 1, .9, 1) / box(.8, 1, .1, .2))      # pixel noise missing: the data were smoothed
    guard = float(1 / (1 + np.exp(-(across + 10))) / (1 + np.exp(-(along + 32)))); return dict(fidelity=r["model"] * clean * guard, frc_nm=checker_frc(z, px), clean=clean, guard=guard, **r)
