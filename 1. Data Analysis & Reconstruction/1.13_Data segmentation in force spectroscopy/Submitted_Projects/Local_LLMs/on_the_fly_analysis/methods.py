"""The 11 phase methods and 4 fibre methods of Segmentation_method_comparison.ipynb, rewritten so that they
run on any scan size and on an unfinished scan (the lines measured so far).

    c = Context(maps, dx, dy)                  # maps from wavemode.py, pixel size in µm
    labels = PHASE["5 GMM + mode filter"](c)   # 0 = matrix, 1, 2 ... = other materials
    fibres = FIBRE["B Segment GMM"](c)         # True where a fibre was found

Labels are ordered by energy loss: 0 is the material that dissipates most (the soft matrix in every scan so far).
Steps shared by several methods (cleaning, GMM fit) are computed once and kept in the context.
"""
import json
import warnings
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.filters import sato
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects, skeletonize
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
HERE = Path(__file__).parent
FEATURES = ["adhesion", "snap_time", "load_slope", "dissipation", "ringing"]                      # methods 1 to 8
PHYSICAL = ["adhesion", "load_slope_early", "dissipation", "release_time", "suddenness"]          # method 11
EIGHT = np.ones((3, 3))
NEAR8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
NEAR4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])


# ---- Cleaning (the notebook's "v2" artifact correction) ----------------------------------------------
def level_rows(v):
    """Line-to-line offsets from the mean of the middle half of all differences, so domains do not count."""
    d = np.diff(v.astype(np.float64), axis=0)
    lo, hi = np.percentile(d, [25, 75], axis=1, keepdims=True)
    w = (d >= lo) & (d <= hi)
    off = np.r_[0, np.cumsum((d * w).sum(1) / np.maximum(w.sum(1), 1))]
    return (v - (off - np.median(off))[:, None]).astype(np.float32)


def quadratic(shape):
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    x, y = x / max(shape[1] - 1, 1) - .5, y / max(shape[0] - 1, 1) - .5
    return np.stack([x, y, x * y, x ** 2, y ** 2], -1).reshape(-1, 5)


def detrend(v, lab, P):
    """Fit value = class mean + slow quadratic background, then subtract only the background."""
    D = np.stack([lab.ravel() == c for c in np.unique(lab)], 1).astype(float)
    A = np.hstack([D, P])
    coef = np.linalg.solve(A.T @ A + 1e-9 * np.eye(A.shape[1]), A.T @ v.ravel().astype(float))
    return (v.ravel() - P @ coef[D.shape[1]:]).reshape(v.shape).astype(np.float32)


def standardise(maps):
    X = np.stack([ndi.median_filter(v, 3).ravel() for v in maps], 1).astype(np.float64)
    X = np.clip(X, *np.percentile(X, [.5, 99.5], axis=0))
    return (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)


def mode_filter(lab, k, size=5):
    return np.stack([ndi.uniform_filter((lab == c).astype(np.float32), size) for c in range(k)]).argmax(0)


def potts(cost, beta, kernel, rounds=10):
    """Markov random field: each pixel takes the label with the lowest cost minus beta times the neighbours that agree."""
    lab = cost.argmin(0)
    for _ in range(rounds):
        same = np.stack([ndi.convolve((lab == c).astype(np.float32), kernel, mode="nearest") for c in range(len(cost))])
        new = (cost - beta * same).argmin(0)
        if (new == lab).all():
            break
        lab = new
    return lab


def gmm(X, k, seed=0, tries=2, **kw):
    return GaussianMixture(k, covariance_type="full", n_init=tries, random_state=seed, **kw).fit(X)


class Context:
    def __init__(self, maps, dx, dy):
        self.m = {q: np.where(np.isfinite(v), v, np.nanmedian(v)) if q != "curve" else v for q, v in maps.items()}
        self.dx, self.dy, self.pixel = dx, dy, np.sqrt(dx * dy)
        self.shape = self.m["adhesion"].shape
        self.rng = np.random.default_rng(0)

    def pick(self, n, of=None):
        of = of or self.shape[0] * self.shape[1]
        return self.rng.choice(of, min(n, of), replace=False)

    def order(self, lab):
        """Rename the labels so that 0 dissipates most."""
        found = np.unique(lab)
        med = [np.median(self.m["dissipation"][lab == c]) for c in found]
        new = np.zeros(found.max() + 1, int)
        new[found[np.argsort(med)[::-1]]] = np.arange(len(found))
        return new[lab]

    @cached_property
    def cleaned(self):
        """Cleaned maps, their standardised values and a first GMM + mode filter segmentation."""
        base = [level_rows(self.m[q]) for q in FEATURES]
        P, cur = quadratic(self.shape), base
        for i in range(3):
            X = standardise(cur)
            lab = mode_filter(gmm(X[self.pick(30000)], 2).predict(X).reshape(self.shape), 2)
            if i < 2:
                cur = [detrend(v, lab, P) for v in base]
        return dict(zip(FEATURES, cur)), X, self.order(lab)

    @cached_property
    def posterior(self):
        X = self.cleaned[1]
        return gmm(X[self.pick(30000)], 2).predict_proba(X)

    @cached_property
    def slope_kmeans(self):
        """My package: stiff domains from the unloading slope, then line drift measured on the matrix only."""
        v = self.m["unload_slope"]
        x = ndi.gaussian_filter(v, 1).ravel()
        x = ((x - x.mean()) / x.std())[:, None]
        km = KMeans(2, n_init=4, random_state=0).fit(x[self.pick(40000)])
        stiff = km.predict(x).reshape(self.shape) == km.cluster_centers_[:, 0].argmax()
        return stiff, flatten_lines(ndi.gaussian_filter(v, .7), ~stiff)

    @cached_property
    def physical(self):
        """phase_separation.ipynb: robust scaling, line and column offsets within each cluster, GMM."""
        def scale(V):
            med = np.median(V, 0)
            return (V - med) / np.maximum(1.4826 * np.median(np.abs(V - med), 0), 1e-12)
        V = scale(np.stack([self.m[q].ravel() for q in PHYSICAL], 1).astype(np.float64))
        for _ in range(3):
            lab = gmm(V[self.pick(40000)], 2, tries=3).predict(V).reshape(self.shape)
            for j in range(V.shape[1]):
                f = V[:, j].reshape(self.shape)
                r = f - np.array([np.median(f[lab == c]) if (lab == c).any() else 0 for c in range(2)])[lab]
                row = np.median(r, 1, keepdims=True)
                V[:, j] = (f - row - np.median(r - row, 0, keepdims=True)).ravel()
            V = scale(V)
        return gmm(V[self.pick(40000)], 2, tries=3).predict_proba(V)


def flatten_lines(u, matrix):
    row = np.array([np.median(a[b]) if b.sum() > 60 else np.nan for a, b in zip(u, matrix)])
    ok = np.isfinite(row)
    if not ok.any():
        return u
    return u - np.interp(np.arange(len(u)), np.flatnonzero(ok), row[ok])[:, None] + np.median(u[matrix])


# ---- 11 phase methods ----------------------------------------------------------------------------------
def otsu(v, bins=512):
    """Threshold that makes the variance between the two groups as large as possible."""
    h, e = np.histogram(v, bins)
    x, w, s = (e[1:] + e[:-1]) / 2, np.cumsum(h), np.cumsum(h * (e[1:] + e[:-1]) / 2)
    between = w * (w[-1] - w) * (s / np.maximum(w, 1) - (s[-1] - s) / np.maximum(w[-1] - w, 1)) ** 2
    return x[between.argmax()]


def otsu_on(q):
    def run(c):
        v = ndi.median_filter(c.cleaned[0][q], 3)
        return (v > otsu(v)).astype(int)
    return run


def kmeans(c):
    X = c.cleaned[1]
    return KMeans(2, n_init=5, random_state=0).fit(X[c.pick(30000)]).predict(X)


def ward(c):
    X = c.cleaned[1]
    s = X[c.pick(6000)]
    lab = AgglomerativeClustering(2, linkage="ward").fit_predict(s)
    centre = np.stack([s[lab == i].mean(0) for i in (0, 1)])
    return ((X[:, None] - centre[None]) ** 2).sum(-1).argmin(1)


def hdbscan(c):
    X = c.cleaned[1]
    Z = PCA(3, random_state=0).fit_transform(X)
    s = Z[c.pick(15000)]
    lab = HDBSCAN(min_cluster_size=300, min_samples=20).fit_predict(s)
    ok = lab >= 0
    return KNeighborsClassifier(15).fit(s[ok], lab[ok]).predict(Z) if ok.sum() > 50 else np.zeros(len(X), int)


def curve_pca(c):
    cu = c.m["curve"]
    h, w, b = cu.shape
    F = np.nan_to_num(cu.reshape(-1, b))
    Z = PCA(6, random_state=0).fit(F[c.pick(20000, len(F))]).transform(F)
    first, P = c.cleaned[2][::2, ::2], quadratic((h, w))
    Z = np.stack([detrend(level_rows(z.reshape(h, w)), first, P).ravel() for z in Z.T], 1)
    Z /= Z.std(0)
    lab = gmm(Z[c.pick(20000, len(Z))], 2, tries=1).predict(Z).reshape(h, w)
    return lab.repeat(2, 0).repeat(2, 1)[:c.shape[0], :c.shape[1]]


PHASE = {
    "1 Otsu, adhesion": otsu_on("adhesion"),
    "2 Otsu, snap time": otsu_on("snap_time"),
    "3 K-means": kmeans,
    "4 GMM": lambda c: c.posterior.argmax(1),
    "5 GMM + mode filter": lambda c: mode_filter(c.posterior.argmax(1).reshape(c.shape), 2),
    "6 GMM + MRF": lambda c: potts(-np.log(np.clip(c.posterior, 1e-3, 1)).T.reshape(2, *c.shape), 1, NEAR8),
    "7 Ward": ward,
    "8 HDBSCAN": hdbscan,
    "9 Curve-PCA + GMM": curve_pca,
    "10 Slope k-means": lambda c: c.slope_kmeans[0].astype(int),
    "11 Physical GMM + MRF": lambda c: potts(-np.log(np.maximum(c.physical, 1e-12)).T.reshape(2, *c.shape), 1, NEAR4),
}


def phases(c, name):
    return c.order(np.asarray(PHASE[name](c)).reshape(c.shape).astype(int))


# ---- 4 fibre methods -----------------------------------------------------------------------------------
def ridges(v, sigmas):
    """Strongest downward curvature across a bright line, in the unit of v. Also its direction."""
    best, angle = np.zeros(v.shape, np.float32), np.zeros(v.shape, np.float32)
    for s in sigmas:
        rr, rc, cc = (s ** 1.5 * ndi.gaussian_filter(v, s, order=o) for o in ((2, 0), (1, 1), (0, 2)))
        strength = np.sqrt(((rr - cc) / 2) ** 2 + rc ** 2) - (rr + cc) / 2
        along = .5 * np.arctan2(2 * rc, cc - rr)                                 # direction of the line, 0 = scan direction
        new = strength > best
        best[new], angle[new] = strength[new], along[new]
    return best, angle


def high_pass(topo, pixel, um=.2):
    t = topo - np.median(topo, 1, keepdims=True)
    return t - ndi.gaussian_filter(t, um / pixel)


def search_area(domains, rim, margin):
    """Matrix pixels away from domain edges."""
    d = remove_small_objects(domains, max_size=20)
    return ~ndi.binary_dilation(d, iterations=margin + rim)


def threshold_ridges(c):
    """A: ridge height above 2 nm, or above 1 nm when connected to such a pixel."""
    ok = search_area(c.cleaned[2] > 0, 4, 2)
    R, _ = ridges(high_pass(c.m["topo"], c.pixel), (1, 2, 3))
    R = R * ok
    seeds, n = ndi.label(R > 1, EIGHT)
    keep = np.unique(seeds[R > 2])
    mask = np.isin(seeds, keep[keep > 0])
    for p in regionprops(label(mask, connectivity=2)):
        along_scan = abs(p.orientation) > np.deg2rad(78) and p.eccentricity > .9
        if p.area < 15 or along_scan:                                            # specks, and streaks along a scan line
            mask[tuple(p.coords.T)] = False
    return mask, ok


def ridge_segments(c):
    """Every ridge in the matrix, thinned to its centre line and cut into pieces of at least 80 nm."""
    ok = search_area(c.cleaned[2] > 0, 4, 2)
    R, a = ridges(high_pass(c.m["topo"], c.pixel), [max(.7, s / c.pixel) for s in (.01, .015, .02, .03)])
    y, x = np.mgrid[0:c.shape[0], 0:c.shape[1]].astype(np.float32)
    ny, nx = np.cos(a), -np.sin(a)                                               # unit vector across the line
    side = [ndi.map_coordinates(R, [y + s * ny, x + s * nx], order=1, mode="nearest") for s in (1, -1)]
    line = (R > side[0]) & (R >= side[1]) & (R > 0) & ok
    line &= ndi.convolve(line.astype(int), EIGHT, mode="constant") <= 4          # cut at crossings
    seg, n = ndi.label(line, EIGHT)
    if n == 0:
        return dict(F=np.zeros((0, 3)), seg=seg, ids=np.zeros(0, int), R=R, ok=ok)
    size = np.bincount(seg.ravel())[1:]
    ids = np.flatnonzero(size * c.pixel >= .08) + 1
    height = ndi.median(R, seg, ids) if len(ids) else np.zeros(0)
    cs = [ndi.mean(f(2 * a), seg, ids) if len(ids) else np.zeros(0) for f in (np.cos, np.sin)]
    F = np.stack([np.log10(np.maximum(height, 1e-3)), np.log10(np.maximum(size[ids - 1], 1) * c.pixel * 1000), np.abs(np.sin(np.arctan2(cs[1], cs[0]) / 2))], 1)
    return dict(F=F, seg=seg, ids=ids, R=R, ok=ok)


def fit_segment_gmm(F):
    """Pool the ridge pieces of several scans. In each model the fibre clusters are those above the largest gap in mean height."""
    out, scale = [], F.std(0)
    for k in range(4, 11):
        g = gmm(F / scale, k, tries=3)
        h = np.sort(10 ** (g.means_[:, 0] * scale[0]))                           # mean ridge height per cluster, nm
        cut = np.log10(h[np.diff(h).argmax()])
        out.append(dict(weights=g.weights_.tolist(), means=g.means_.tolist(), precisions=g.precisions_cholesky_.tolist(), fibre=(g.means_[:, 0] * scale[0] > cut + 1e-9).tolist()))
    return dict(scale=scale.tolist(), models=out)


def segment_probability(F, model):
    p = np.zeros(len(F))
    for m in model["models"]:
        g = GaussianMixture(len(m["weights"]), covariance_type="full")
        g.weights_, g.means_, g.precisions_cholesky_ = (np.array(m[q]) for q in ("weights", "means", "precisions"))
        p += g.predict_proba(F / np.array(model["scale"]))[:, np.array(m["fibre"])].sum(1) / len(model["models"])
    return p


def segment_gmm(c, model=None):
    """B: a mixture model trained on ridge pieces of the PS-LDPE scans decides which pieces are fibres."""
    s = ridge_segments(c)
    model = model or json.loads((HERE / "fibre_segments.json").read_text())
    if len(s["F"]) == 0:
        return np.zeros(c.shape, bool), s["ok"]
    good = s["ids"][segment_probability(s["F"], model) > .5]
    centre = np.isin(s["seg"], good) & (s["seg"] > 0)
    if not centre.any():
        return centre, s["ok"]
    d, (i, j) = ndi.distance_transform_edt(~centre, return_indices=True)
    return (d <= 4) & (s["R"] >= .5 * s["R"][i, j]) & s["ok"], s["ok"]           # widen to half of the ridge height


def inpaint(v, mask):
    """Fill domains with their surroundings so that their edges do not ring in the FFT."""
    w = (~mask).astype(np.float32)
    near = ndi.gaussian_filter(v * w, 6) / np.maximum(ndi.gaussian_filter(w, 6), 1e-9)
    coarse = [ndi.gaussian_filter(ndi.uniform_filter(a, 4)[::4, ::4], 15).repeat(4, 0).repeat(4, 1)[:v.shape[0], :v.shape[1]] for a in (v * w, w)]
    far = coarse[0] / np.maximum(coarse[1], 1e-9)
    return np.where(mask, np.where(ndi.gaussian_filter(w, 6) > 1e-3, near, far), v)


def oriented_fft(v, dx, dy, wavelength, angles=16, pad=48):
    """Band-pass around one line spacing and one direction at a time; keep the strongest direction."""
    v = np.pad(v, pad, mode="reflect" if min(v.shape) > pad else "symmetric").astype(np.float32)
    fx, fy = np.meshgrid(np.fft.fftfreq(v.shape[1], dx), np.fft.fftfreq(v.shape[0], dy))
    fr, a = np.hypot(fx, fy), np.arctan2(fy, fx)
    fr[0, 0] = 1e-9
    F = np.fft.fft2(v - v.mean()) * np.exp(-np.log(fr * wavelength) ** 2 / (2 * .55 ** 2))
    F[0, 0] = 0
    best = np.full(v.shape, -np.inf)
    for t in np.arange(angles) * np.pi / angles:
        d = np.angle(np.exp(2j * (a - t))) / 2
        best = np.maximum(best, np.fft.ifft2(F * np.exp(-d ** 2 / (2 * np.deg2rad(12) ** 2))).real)
    return best[pad:-pad, pad:-pad]


def small_particles(u, pixel):
    """Round stiff particles: not a fibre, not counted as a material."""
    out, smallest = np.zeros(u.shape, bool), 12
    if pixel > .03:
        smallest = 5
        along, across = hessian_matrix_eigvals(hessian_matrix(u, sigma=1.2, order="rc", use_gaussian_derivatives=False))
        out = ndi.binary_dilation((along < -.006) & (along < .5 * across), iterations=2)
    local = ndi.gaussian_filter(u, 1) - ndi.gaussian_filter(u, 10)
    for t in (.08, .14, .22):
        for p in regionprops(label(local > t)):
            if smallest < p.area < 900 and p.eccentricity < .85 and p.solidity > .88:
                out[tuple(p.coords.T)] = True
    return out


def fibre_confidence(u, domains, dx, dy):
    """Chance that a pixel is fibre, from two line detectors on a slope map, calibrated on hand-labelled PS-LDPE patches."""
    pixel = np.sqrt(dx * dy)
    tiny = small_particles(u, pixel)
    mask = ndi.binary_dilation(domains | tiny, iterations=max(3, round(.07 / pixel)))
    s = min(json.loads((HERE / "fibre_calibration.json").read_text())["settings"], key=lambda s: abs(np.log(s["pixel_um"] / pixel)))
    v = inpaint(u, mask)
    r = np.stack([oriented_fft(v, dx, dy, s["fft_wavelength_um"]), sato(v, sigmas=[s["sato_sigma_um"] / pixel], black_ridges=False)], -1)
    p = 1 / (1 + np.exp(-(np.log(np.maximum(r, 5e-4)) @ np.array(s["weights"]) + s["offset"])))
    return np.where(mask, 0, p), ~mask


def tidy(found, pixel):
    for p in regionprops(label(found, connectivity=2)):
        r0, c0, r1, c1 = p.bbox
        if p.area < (20 if pixel < .015 else 9 if pixel < .03 else 4) or (r1 - r0 <= 3 and c1 - c0 >= 15):
            found[tuple(p.coords.T)] = False
    return found


def fft_sato(c):
    """C: oriented FFT + Sato on the unloading-slope map, kept where the confidence is at least 40%."""
    stiff, u = c.slope_kmeans
    p, ok = fibre_confidence(u, stiff, c.dx, c.dy)
    return tidy(p >= .4, c.pixel), ok


def sato_top15(c):
    """D: the strongest 15% of the Sato ridge response on topography, thinned to lines."""
    lab = phases(c, "11 Physical GMM + MRF")
    matrix = ndi.binary_erosion(lab == 0, iterations=4)
    t = c.m["topo"] - np.median(c.m["topo"], 1, keepdims=True)
    hp = t - ndi.gaussian_filter(t, .3 / c.pixel)
    R = sato(hp, sigmas=[max(.7, s / c.pixel) for s in (.04, .06, .08)], black_ridges=False)
    L, part = label(hp > 6 * np.median(np.abs(hp - np.median(hp))), connectivity=1), np.zeros(c.shape, bool)
    for p in regionprops(L):
        if p.area >= 12 and p.eccentricity < .85:
            part[tuple(p.coords.T)] = True
    ok = matrix & ~ndi.binary_dilation(part, iterations=4)
    if ok.sum() < 100:
        return np.zeros(c.shape, bool), ok
    sk = skeletonize(remove_small_objects((R > np.percentile(R[ok], 85)) & ok, max_size=9)) & ok
    sk = remove_small_objects(sk, max_size=5, connectivity=2)
    for p in regionprops(label(sk, connectivity=2)):
        if abs(p.orientation) > np.deg2rad(70):
            sk[tuple(p.coords.T)] = False
    return ndi.binary_dilation(sk), ok


FIBRE = {"A Threshold ridges": threshold_ridges, "B Segment GMM": segment_gmm, "C FFT + Sato confidence": fft_sato, "D Sato top 15%": sato_top15}
