"""Two compact pipelines. Each finds the materials, counts them and maps the fibres in one call.

    r = quick(maps, dx, dy)      # fast: for every few scan lines while the microscope is running
    r = joint(maps, dx, dy)      # slower: one optimisation over matrix, domains and fibres together

r["labels"]     0 = matrix, 1, 2, ... = other materials, FIBRE (9) = fibre, EDGE (8) = too close to a domain to look for fibres
r["materials"]  how many materials, from 1 upwards
r["certainty"]  0 to 1 per pixel

Both work on an unfinished scan. Nothing has to be set for a new sample except, for fibres, the hand-label calibration.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.fft as sfft
from scipy import ndimage as ndi
from skimage.filters import sato
from skimage.morphology import remove_small_objects
from sklearn.cluster import KMeans

from methods import NEAR8, inpaint, level_rows, quadratic, small_particles, tidy

PROPERTIES = ["adhesion", "snap_time", "release_time", "load_slope", "load_slope_early", "unload_slope", "dissipation", "ringing"]
FIBRE, EDGE = 9, 8
THREADS = ThreadPoolExecutor(8)
VALLEY = .45           # two groups are two materials only if the histogram between them dips below this share of the lower peak
SMALLEST = .01         # a material must cover at least this share of the image
LIKELY = .4            # fibre confidence needed to call a pixel fibre (best match to the hand labels)
NETWORK = .07          # report a fibre network only if it covers this share of the searched matrix (below: specks)
CALIBRATION = json.loads(Path(__file__).with_name("fibre_calibration.json").read_text())["settings"]


# ---- Materials -------------------------------------------------------------------------------------------
def stack(maps):
    """One image per property: line offsets removed, 3 x 3 median, outliers clipped, scaled to spread 1."""
    def one(q):
        v = maps[q]
        v = ndi.median_filter(level_rows(np.where(np.isfinite(v), v, np.nanmedian(v))), 3)
        v = np.clip(v, *np.percentile(v[::2, ::3], [.5, 99.5]))
        return (v - v.mean()) / max(v.std(), 1e-9)
    return np.stack(list(THREADS.map(one, PROPERTIES)), -1).astype(np.float32)

def background(X, where, P):
    """Slow quadratic background over the image, fitted on some of the pixels."""
    use = where[::3, ::3]
    if use.sum() < 200:
        return np.zeros_like(X)
    A = np.c_[np.ones(use.sum()), P[::3, ::3][use]]
    return (P @ np.linalg.lstsq(A, X[::3, ::3][use], rcond=None)[0][1:]).astype(np.float32)


def line_offsets(X, matrix):
    """Offset of every scan line, measured on matrix pixels only."""
    enough = np.flatnonzero(matrix.sum(1) > .1 * X.shape[1])
    if len(enough) < 3:
        return np.zeros((len(X), 1, 1), np.float32)
    row = np.stack([np.median(X[i][matrix[i]], 0) for i in enough])
    row = np.stack([np.interp(np.arange(len(X)), enough, r) for r in row.T], 1)
    return (row - np.median(row, 0))[:, None].astype(np.float32)


def two_groups(X, energy):
    """k-means with k = 2. True = matrix, the group that dissipates more energy."""
    F = X.reshape(-1, X.shape[-1])
    lab = KMeans(2, n_init=3, random_state=0).fit(F[::max(1, len(F) // 10000)]).predict(F).reshape(X.shape[:2])
    return lab == int(np.median(energy[lab == 1]) > np.median(energy[lab == 0]))


def dip(a, b):
    """Histogram of two groups along the direction that separates them best (Fisher): lowest point between the
    group centres / lower of the two peaks. 1 = no gap at all, 0 = completely apart."""
    S = np.cov(a.T) + np.cov(b.T)
    w = np.linalg.solve(S + .02 * np.trace(S) / len(S) * np.eye(len(S)), b.mean(0) - a.mean(0))
    a, b = a @ w, b @ w
    ca, cb = np.median(a), np.median(b)
    if cb <= ca:
        return 1.
    h, e = np.histogram((np.r_[a, b] - ca) / (cb - ca), 70, (-1., 2.5))
    h, at = ndi.gaussian_filter1d(h.astype(float), 1.2), (e[1:] + e[:-1]) / 2
    left, right, low = h[np.abs(at) < .3].max(), h[np.abs(at - 1) < .3].max(), h[(at > .1) & (at < .9)].min()
    return float(min(1, low / max(min(left, right), 1e-9)))


def count_materials(X, most=4):
    """Largest k for which every pair of k-means groups has a real gap between them. The answer can be 1."""
    s = X.reshape(-1, X.shape[-1])
    s, gaps = s[::max(1, len(s) // 10000)], {}
    for k in range(most, 1, -1):
        km = KMeans(k, n_init=4, random_state=0).fit(s)
        g = [s[km.labels_ == i] for i in range(k)]
        gaps[k] = 1. if min(map(len, g)) < SMALLEST * len(s) else round(max(dip(a, b) for i, a in enumerate(g) for b in g[i + 1:]), 2)
        if gaps[k] < VALLEY:
            return km.cluster_centers_, gaps
    return s.mean(0, keepdims=True), gaps


def distances(F, centres, inverse):
    """Squared Mahalanobis distance of every pixel to every class centre."""
    root = np.linalg.cholesky(inverse).astype(np.float32)
    Y = F @ root
    return np.stack([((Y - (c @ root).astype(np.float32)) ** 2).sum(1) for c in centres], 1)

def materials(maps, k=None):
    """Remove drift with the help of a first split, count the materials, then give every pixel to the nearest one."""
    X, energy = stack(maps), np.nan_to_num(maps["dissipation"])
    shape, n, P = X.shape[:2], X.shape[2], quadratic(X.shape[:2]).reshape(*X.shape[:2], -1)
    X = X - background(X, np.ones(shape, bool), P)
    for _ in range(2):
        matrix = two_groups(X, energy)
        X = X - line_offsets(X, matrix)
        X = X - background(X, matrix, P)
    matrix = two_groups(X, energy)
    X = X - np.where(matrix[..., None], background(X, matrix, P), background(X, ~matrix, P))        # drift inside the domains too
    F = X.reshape(-1, n)
    if k is None:
        centres, gaps = count_materials(X)
    else:
        centres, gaps = KMeans(k, n_init=4, random_state=0).fit(F[::max(1, len(F) // 10000)]).cluster_centers_, {}
    inverse = np.eye(n)
    for _ in range(3):                                                               # class centres and one shared spread
        lab = distances(F, centres, inverse).argmin(1)
        centres = np.stack([np.median(F[lab == i], 0) if (lab == i).sum() > 20 else c for i, c in enumerate(centres)])
        inverse = np.linalg.inv(np.cov((F - centres[lab])[::5].T) + .05 * np.eye(n))
    centres = centres[np.argsort([-np.median(energy.ravel()[lab == i]) if (lab == i).any() else 0 for i in range(len(centres))])]
    d2 = distances(F, centres, inverse)                                              # 0 = dissipates most = matrix
    return dict(materials=len(centres), labels=d2.argmin(1).reshape(shape), cost=d2.T.reshape(-1, *shape) / 2, gaps=gaps)

# ---- Fibres ----------------------------------------------------------------------------------------------
def oriented_fft(v, dx, dy, wavelength, angles=12, pad=48):
    """Keep one line spacing and one direction at a time, then the strongest direction at every pixel."""
    v = np.pad(v, pad, mode="symmetric").astype(np.float32)
    shape = [sfft.next_fast_len(n, real=True) for n in v.shape]
    fx, fy = np.meshgrid(np.fft.rfftfreq(shape[1], dx), np.fft.fftfreq(shape[0], dy))
    fr, a = np.hypot(fx, fy), np.arctan2(fy, fx)
    fr[0, 0] = 1e-9
    F = sfft.rfft2(v - v.mean(), shape, workers=-1) * np.exp(-np.log(fr * wavelength) ** 2 / (2 * .55 ** 2)).astype(np.float32)
    best = np.full(v.shape, -np.inf, np.float32)
    for t in np.arange(angles) * np.pi / angles:
        d = np.angle(np.exp(2j * (a - t))) / 2
        g = np.exp(-d ** 2 / (2 * np.deg2rad(12) ** 2)).astype(np.float32)
        np.maximum(best, sfft.irfft2(F * g, shape, workers=-1)[:v.shape[0], :v.shape[1]], out=best)
    return best[pad:-pad, pad:-pad]


def slope_map(maps, matrix):
    """Unloading slope with the line drift removed, measured on matrix pixels only."""
    v = maps["unload_slope"]
    u = ndi.gaussian_filter(np.where(np.isfinite(v), v, np.nanmedian(v)), .7)
    ok = matrix.sum(1) > 40
    if ok.sum() < 3:
        return u
    row = np.array([np.median(a[b]) if g else np.nan for a, b, g in zip(u, matrix, ok)])
    return u - np.interp(np.arange(len(u)), np.flatnonzero(ok), row[ok])[:, None] + np.nanmedian(row)


def fibre_chance(maps, lab, dx, dy, ridge=False):
    """Calibrated chance that a pixel is fibre, and where it was possible to look."""
    pixel = np.sqrt(dx * dy)
    domains = remove_small_objects(lab > 0, max_size=12)
    u = slope_map(maps, ~domains)
    hidden = ndi.binary_dilation(domains | small_particles(u, pixel), iterations=max(3, round(.07 / pixel)))
    s = min(CALIBRATION, key=lambda s: abs(np.log(s["pixel_um"] / pixel)))
    v = inpaint(u, hidden)
    f = np.log(np.maximum(oriented_fft(v, dx, dy, s["fft_wavelength_um"]), 5e-4))
    if ridge:
        r = np.log(np.maximum(sato(v, sigmas=[s["sato_sigma_um"] / pixel], black_ridges=False), 5e-4))
        z = s["weights"][0] * f + s["weights"][1] * r + s["offset"]
    else:
        z = s["fft_only"]["weight"] * f + s["fft_only"]["offset"]
    return np.where(hidden, 0, 1 / (1 + np.exp(-z))), hidden, pixel


# ---- The two pipelines -----------------------------------------------------------------------------------
def finish(r, lab, hidden, fibre, certainty):
    out = lab.astype(np.uint8)
    out[hidden & (lab == 0)] = EDGE
    out[fibre] = FIBRE
    r.update(labels=out, certainty=certainty.astype(np.float32), area=[float((lab == i).mean()) for i in range(r["materials"])],
             fibre_area=float(fibre.sum() / max((~hidden).sum(), 1)))
    return r


def quick(maps, dx, dy, k=None):
    """Nearest class centre for the materials, oriented FFT for the fibres."""
    r = materials(maps, k)
    lab = r["labels"]
    if r["materials"] > 1:                                                           # 3 x 3 majority removes single pixels
        lab = np.stack([ndi.uniform_filter((lab == i).astype(np.float32), 3) for i in range(r["materials"])]).argmax(0)
    chance, hidden, pixel = fibre_chance(maps, lab, dx, dy)
    fibre = tidy(chance >= LIKELY, pixel)
    cost = np.sort(r.pop("cost"), 0)
    sure = 1 / (1 + np.exp(-np.clip(cost[1] - cost[0], 0, 50))) if len(cost) > 1 else np.ones(lab.shape)
    return finish(r, lab, hidden, fibre, np.where(lab > 0, sure, sure * np.where(fibre, chance, 1 - chance)))


def joint(maps, dx, dy, k=None, smooth=.6, rounds=8):
    """Matrix, domains and fibres compete for every pixel in one Markov random field, solved by mean-field iteration."""
    r = materials(maps, k)
    n = r["materials"]
    first = np.stack([ndi.uniform_filter((r["labels"] == i).astype(np.float32), 3) for i in range(n)]).argmax(0)
    chance, hidden, pixel = fibre_chance(maps, first, dx, dy, ridge=True)
    odds = chance * (1 - LIKELY) / np.maximum(chance * (1 - LIKELY) + (1 - chance) * LIKELY, 1e-9)     # 50% now means LIKELY
    cost = r.pop("cost")
    cost = np.minimum(cost - cost.min(0), 7)                                         # at most 7, so that neighbours can overrule
    U = np.concatenate([cost, np.where(hidden, 20, -np.log(np.maximum(odds, 1e-6)) + cost[0])[None]])
    U[0] = U[0] - np.log(np.maximum(1 - odds, 1e-6))
    like = np.eye(n + 1) * smooth                                                    # reward for a neighbour with the same label
    like[0, n] = like[n, 0] = .8 * smooth                                            # fibres are thin: a matrix neighbour is no contradiction
    Q = softmin(U)
    for _ in range(rounds):
        near = np.stack([ndi.convolve(q, NEAR8, mode="nearest") for q in Q])
        Q = softmin(U - np.tensordot(like, near, 1))
    best = Q.argmax(0)
    fibre = tidy(best == n, pixel)
    lab = np.where(best == n, 0, best)
    return finish(r, lab, hidden, fibre, np.where(fibre, Q[n], np.take_along_axis(Q, lab[None], 0)[0]))


def softmin(U):
    p = np.exp(-(U - U.min(0))).astype(np.float32)
    return p / p.sum(0)


PIPELINES = {"Quick": quick, "Joint": joint}
