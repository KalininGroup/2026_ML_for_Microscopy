"""Shared pieces for task 1.25, copied unchanged from recon-a/scripts/defect125.py (the baseline):
same random pixel mask per image (rng seed = image id), same detector, same Hungarian 4 px matching,
same split (dev 1-10 for the threshold k, eval 11-50 reported). Learned models train on 51-107 only."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, minimum_filter
from scipy.optimize import linear_sum_assignment
from pathlib import Path

D = str(Path(__file__).resolve().parents[1] / 'data125' / 'atomic_defects' / 'WSe2')
TOL = 4.0; N = 1024
DEV = list(range(1, 11)); EVAL = list(range(11, 51)); TRAIN = list(range(51, 108))
KS = np.arange(2.0, 6.01, 0.25)


def load(i):
    a = np.asarray(Image.open(f'{D}/image/{i}.png')).astype(np.float64)
    if a.ndim == 3:
        a = a[..., 0]
    bb = np.loadtxt(f'{D}/bbox/{i}.txt').reshape(-1, 5)
    return a, np.c_[bb[:, 1] * N - 0.5, bb[:, 2] * N - 0.5]


def mask(a, frac, seed):
    """Identical to the baseline: rng(seed=image id).random(shape) < frac."""
    rng = np.random.default_rng(seed)
    return rng.random(a.shape) < frac


def zmap_from_residual(r):
    med = np.median(r)
    return (r - med) / (1.4826 * np.median(np.abs(r - med)) + 1e-9)


def zmap(a):
    F = np.fft.fft2(a - a.mean()); A = np.abs(F)
    lat = np.real(np.fft.ifft2(F * (A > np.percentile(A, 99.9))))
    return zmap_from_residual(gaussian_filter(a - a.mean() - lat, 2.5))


def detect(z, k):
    pk = (z == minimum_filter(z, size=9)) & (z < -k)
    ys, xs = np.nonzero(pk)
    return np.c_[xs, ys].astype(float)


def score(P, G):
    if len(P) == 0 or len(G) == 0:
        return 0, len(P), len(G), []
    Dm = np.hypot(P[:, None, 0] - G[None, :, 0], P[:, None, 1] - G[None, :, 1])
    r, c = linear_sum_assignment(np.where(Dm <= TOL, Dm, 1e6))
    d = [Dm[i, j] for i, j in zip(r, c) if Dm[i, j] <= TOL]
    return len(d), len(P) - len(d), len(G) - len(d), d


def aggregate(res, ids, k):
    """res: {(i): {k: (tp, fp, fn, dists)}}"""
    tp = fp = fn = 0; d = []
    for i in ids:
        a, b, c, dd = res[i][k]; tp += a; fp += b; fn += c; d += dd
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return dict(precision=pr, recall=rc, F1=2 * pr * rc / max(pr + rc, 1e-9), TP=tp, FP=fp, FN=fn,
                loc_err=float(np.mean(d)) if d else float('nan'))


def pick_and_report(res, ks):
    best = max(ks, key=lambda k: aggregate(res, DEV, k)['F1'])
    return best, aggregate(res, DEV, best)['F1'], aggregate(res, EVAL, best)


def nconv(a, m, sigma):
    """Normalised convolution: Gaussian-weighted mean of the observed pixels only."""
    num = gaussian_filter(np.where(m, a, 0.0), sigma)
    den = gaussian_filter(m.astype(np.float64), sigma)
    return num / np.maximum(den, 1e-6), den
