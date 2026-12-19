"""Standard image-quality metrics from computer vision, adapted to AFM scans, for comparison with Q.
Each is signed so that higher is meant to be better. Families:
  two passes   the backward pass plays the part of the reference image: PSNR, SSIM, correlation, Fourier ring correlation
  one image    blind noise estimates, sharpness, spectrum shape, height statistics, NIQE-style naturalness"""
import numpy as np
from scipy.ndimage import convolve, gaussian_filter, laplace, sobel
from scipy.special import gamma
from scipy.stats import kurtosis, skew
import afmq

FAMILY = {"PSNR": "two passes", "SSIM": "two passes", "Correlation": "two passes", "Ring correlation (FRC)": "two passes", "FRC resolution": "two passes",
          "SNR, Immerkaer": "noise", "SNR, wavelet": "noise", "Laplacian variance": "sharpness", "Gradient energy": "sharpness", "Low-frequency share": "spectrum", "Spectrum slope": "spectrum",
          "Entropy": "distribution", "Skewness": "distribution", "Kurtosis": "distribution", "Local contrast shape": "distribution", "NIQE-style": "distribution"}


def spread(z): return float(np.subtract(*np.percentile(z, [99.9, .1])))        # AFM heights have no fixed maximum, so this stands in for "peak"
def psnr(x, ref): return float(10 * np.log10(spread(ref) ** 2 / (((x - ref) ** 2).mean() + 1e-30)))

def ssim(x, ref, s=1.5):
    """Structural similarity (Wang et al. 2004), Gaussian window of 1.5 pixels."""
    g = lambda u: gaussian_filter(u, s, truncate=3.5); L = spread(ref); c1, c2 = (.01 * L) ** 2, (.03 * L) ** 2; mx, my = g(x), g(ref); vx, vy, cv = g(x * x) - mx ** 2, g(ref * ref) - my ** 2, g(x * ref) - mx * my
    return float(((2 * mx * my + c1) * (2 * cv + c2) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2)))[6:-6, 6:-6].mean())

def align(a, b):
    """Backward pass moved by the lag that fits best, to 0.05 pixel; edges cut. Whole-pixel steps would make SSIM and PSNR look worse than they are."""
    n = a.shape[1]; k = np.arange(n // 2 + 1); B = np.fft.rfft(b, axis=1); L = np.arange(-10, 10.01, .05); l = L[np.argmax((np.exp(2j * np.pi * np.outer(L, k) / n) @ (np.fft.rfft(a, axis=1) * B.conj()).mean(0)).real)]
    return a[:, 12:-12], np.fft.irfft(B * np.exp(-2j * np.pi * k * l / n), n, axis=1)[:, 12:-12]

def frc(a, b, px):
    """Fourier ring correlation: agreement of two images by feature size, all directions together. Returns octave mean (5-100 nm) and resolution (nm)."""
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])); A, B = np.fft.fft2(a * w), np.fft.fft2(b * w); f = np.hypot(np.fft.fftfreq(a.shape[0], px)[:, None], np.fft.fftfreq(a.shape[1], px)); df = 1 / (a.shape[0] * px)
    q = (f / df).round().astype(int).ravel(); s = lambda u: np.bincount(q, u.ravel()); c = s((A * B.conj()).real) / np.sqrt(s(np.abs(A) ** 2) * s(np.abs(B) ** 2) + 1e-30); k = np.arange(len(c)) * df
    below = np.where((np.convolve(c, np.ones(7) / 7, "same") < .5) & (k > .01))[0]; return float(np.nanmean(afmq._band_mean(k, c, afmq.BAND))), float(1 / k[below[0]]) if len(below) else 2 * px

def mscn(z, s=7 / 6):
    """Locally normalised heights, the basis of BRISQUE and NIQE."""
    m = gaussian_filter(z, s); v = np.sqrt(np.maximum(gaussian_filter(z * z, s) - m * m, 0)); return (z - m) / (v + .01 * z.std())

_g = np.arange(.2, 10, .01); _r = gamma(2 / _g) ** 2 / (gamma(1 / _g) * gamma(3 / _g))
def ggd(x): return float(_g[np.argmin((_r - np.abs(x).mean() ** 2 / (x ** 2).mean()) ** 2)]), float(x.std())      # shape (2 = bell curve) and width

def nss(z):
    """18 'natural scene statistics' per patch: shape and width of normalised heights and of neighbour products, at two scales."""
    out = []
    for lev in (0, 1):
        n = mscn(z); P = 96 // (1 + lev); F = []
        for i in range(0, n.shape[0] - P + 1, P):
            for j in range(0, n.shape[1] - P + 1, P):
                u = n[i:i + P, j:j + P]; v = list(ggd(u))
                for q in (u[:, 1:] * u[:, :-1], u[1:] * u[:-1], u[1:, 1:] * u[:-1, :-1], u[1:, :-1] * u[:-1, 1:]): v += [q.mean(), q.std()][:2] if len(v) < 8 else [q.mean()]
                F.append(v[:9])
        out.append(np.array(F)); z = gaussian_filter(z, 1)[::2, ::2]
    k = min(map(len, out)); return np.c_[out[0][:k], out[1][:k]]

def niqe(z, model):
    """Distance of these statistics from those of good scans (Mittal et al. 2013). The model must be fitted to good AFM scans, not to photographs."""
    F = nss(z); m, C = model; d = F.mean(0) - m; return float(np.sqrt(d @ np.linalg.pinv((C + np.cov(F.T)) / 2) @ d))

def single(z, px, model=None):
    """Metrics that see one image only."""
    v = z.var(); im = np.abs(convolve(z, [[1., -2, 1], [-2, 4, -2], [1, -2, 1]]))[1:-1, 1:-1].mean() * np.sqrt(np.pi / 2) / 6
    hh = (z[::2, ::2][:z.shape[0] // 2, :z.shape[1] // 2] - z[1::2, ::2][:, :z.shape[1] // 2] - z[::2, 1::2][:z.shape[0] // 2] + z[1::2, 1::2]) / 2; wv = np.median(np.abs(hh)) / .6745
    P = np.abs(np.fft.fft2(z * np.outer(np.hanning(z.shape[0]), np.hanning(z.shape[1])))) ** 2; f = np.hypot(np.fft.fftfreq(z.shape[0], px)[:, None], np.fft.fftfreq(z.shape[1], px))
    e = np.geomspace(1 / 50, 1 / 5, 13); y = [np.log(P[(f >= l) & (f < h)].mean()) for l, h in zip(e[:-1], e[1:])]; h = np.histogram(z, 64)[0] / z.size; h = h[h > 0]; u = (z - z.mean()) / z.std()
    out = {"SNR, Immerkaer": 10 * np.log10(v / im ** 2), "SNR, wavelet": 10 * np.log10(v / (wv ** 2 + 1e-30)), "Laplacian variance": laplace(z).var() / v, "Gradient energy": (sobel(z, 0) ** 2 + sobel(z, 1) ** 2).mean() / v,
           "Low-frequency share": P[(f > 0) & (f < 1 / 10)].sum() / P[f > 0].sum(), "Spectrum slope": -np.polyfit(np.log(np.sqrt(e[:-1] * e[1:])), y, 1)[0], "Entropy": -(h * np.log2(h)).sum(), "Skewness": -abs(skew(u.ravel())), "Kurtosis": -abs(kurtosis(u.ravel())),
           "Local contrast shape": -ggd(mscn(z))[0]}                                # white noise gives about 3, real surface detail less
    if model is not None: out["NIQE-style"] = -niqe(z, model)
    return {k: float(x) for k, x in out.items()}

def panel(fwd, bwd, size_nm, model=None):
    """All metrics for one scan pair, after the same line levelling as Q."""
    a, b = afmq.flatten(fwd), afmq.flatten(bwd); px = size_nm / a.shape[1]; x, y = align(a, b); m, r = frc(x, y, px)
    return {"PSNR": psnr(x, y), "SSIM": ssim(x, y), "Correlation": float(np.corrcoef(x.ravel(), y.ravel())[0, 1]), "Ring correlation (FRC)": m, "FRC resolution": -r, **single(a, px, model)}
