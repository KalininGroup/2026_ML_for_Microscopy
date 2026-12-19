"""Tube lengths from the wide views the agent takes anyway: the centre line of every marked tube, from end to end.

read() gives one row per object of the mask. A tube cut by the edge of the view has no readable length (whole = 0); among the whole
ones the long are under-represented, because a long tube seldom fits: each counts 1 / (share of positions at which it would fit)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.filters import apply_hysteresis_threshold
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize
from scope_modes import N

PX, EDGE, MIN_AREA = 4.0, 8, 60      # nm per pixel of the wide view; border (px) where a tube counts as cut; smallest object (px), as in agent.py


def centre_line(mask):
    """The longest path along the skeleton (px, ordered): at a crossing it follows one tube and leaves the other."""
    s = np.pad(skeletonize(mask), 1); p = np.argwhere(s)
    if len(p) < 3: return p - 1.
    idx = np.full(s.shape, -1); idx[tuple(p.T)] = np.arange(len(p)); a, b, w = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        q = idx[p[:, 0] + di, p[:, 1] + dj]; k = np.flatnonzero(q >= 0); a.append(k); b.append(q[k]); w.append(np.full(len(k), np.hypot(di, dj)))
    g = coo_matrix((np.concatenate(w), (np.concatenate(a), np.concatenate(b))), (len(p),) * 2).tocsr()
    far = lambda i: dijkstra(g, False, i, return_predecessors=True)
    d, _ = far(0); i = int(np.where(np.isfinite(d), d, -1).argmax()); d, prev = far(i); j = int(np.where(np.isfinite(d), d, -1).argmax())
    path = [j]
    while path[-1] != i: path.append(prev[path[-1]])
    return p[path] - 1.


def path_length(p, step=8):
    """Length of the line in px, through every step-th point: pixel staircases would add 5 % or more."""
    if len(p) < 2: return float(len(p))
    k = np.unique(np.r_[np.arange(0, len(p) - 1, step), len(p) - 1])
    return float(np.hypot(*np.diff(p[k], axis=0).T).sum())


def read(maps, low=.5, lines=False):
    """maps: output of the survey network. Rows: length nm, diameter nm, tubes in the object, whole (1/0), height and width of the box (px), x, y (px)."""
    prob, lnd, _, lnn = maps
    lab, out, L = label(apply_hysteresis_threshold(prob, low, .5) if low < .5 else prob > .5, connectivity=2), [], []
    for r in regionprops(lab):
        if r.area < MIN_AREA: continue
        a, b, c, d = r.bbox; m = r.image; p = centre_line(m) + [a, b]; q = p[len(p) // 2]
        whole = a >= EDGE and b >= EDGE and c <= N - EDGE and d <= N - EDGE
        out.append((path_length(p) * PX, *(float(np.exp(np.median(v[a:c, b:d][m & (prob[a:c, b:d] > .5)]))) for v in (lnd, lnn)), whole, c - a, d - b, q[1], q[0])); L.append(p)
    R = np.array(out, float).reshape(-1, 8)
    return (R, L) if lines else R


def fits(h, w):
    """Share of positions at which a tube with this box lies whole in the view (Miles-Lantuejoul correction)."""
    F = N - 2 * EDGE
    return np.clip(F - h, 1, None) * np.clip(F - w, 1, None) / F ** 2


# ---- from the readings to the length distribution of the sample. Constants from the 33 samples of train/ only.
Q = (np.arange(200) + .5) / 200
THICK_ENOUGH = 2.0                       # nm, diameter read: thinner tubes are seen in pieces and their length is not used
MU, SIG = np.log(np.geomspace(150, 6000, 120)), np.linspace(.28, .62, 18)
LN_L = np.linspace(np.log(20), np.log(16000), 700)


def log_law(log):
    """Median length (nm) that the reactor log alone suggests: growth time and feed; 300 nm is the shortest in train/."""
    return max(300., np.exp(5.383) * log[3] ** .82 * log[2] ** .376)


def _fit_any_angle(L):
    a = (np.arange(45) + .5) * np.pi / 90; return fits(np.multiply.outer(L, np.cos(a)), np.multiply.outer(L, np.sin(a))).mean(-1) * (L < 1.2 * N)


def usable(R): return R[(R[:, 3] > 0) & (R[:, 1] > THICK_ENOUGH)]


def histogram(R, weights=True):
    """Quantiles (nm) of the whole tubes read, each weighted by how seldom its box fits in the view."""
    if not len(R): return None
    w = 1 / fits(R[:, 4], R[:, 5]) if weights else np.ones(len(R)); o = np.argsort(R[:, 0]); c = np.cumsum(w[o]); return R[o, 0][np.searchsorted(c / c[-1], Q)]


def estimate(R, log, wrong=.3, err=.06, sd=.2):
    """Quantiles (nm) of the length distribution: reactor log and whole tubes joined on a grid of lognormals (median, width).
    `wrong`: share of readings that are a piece of a tube or two tubes in one (about .13 on train/, but .3 gave the smallest error there); `err`: error (ln) of the good ones; `sd`: error (ln) of log_law, None = do not use the log."""
    from scipy.stats import norm
    z = (MU - np.log(log_law(log))) / (sd or 1); lp = np.zeros((len(MU), len(SIG))) if sd is None else np.log(.9 * np.exp(-z ** 2 / 2) / sd + .1 * np.exp(-(z * sd / .6) ** 2 / 2) / .6)[:, None] + np.zeros(len(SIG))
    if len(R):
        x, inc, dx = np.log(R[:, 0]), _fit_any_angle(np.exp(LN_L) / PX), LN_L[1] - LN_L[0]
        for j, s in enumerate(SIG):
            pdf = norm.pdf(LN_L[None], MU[:, None], s) * inc; pdf /= pdf.sum(1, keepdims=True) * dx
            good = pdf @ norm.pdf(x[None], LN_L[:, None], err) * dx
            lp[:, j] += np.log((1 - wrong) * good + wrong / (np.log(4000) - np.log(60))).sum(1)
    w = np.exp(lp - lp.max()).ravel(); M, S = (v.ravel() for v in np.meshgrid(MU, SIG, indexing="ij"))
    q = np.exp(np.minimum(M[:, None] + S[:, None] * norm.ppf(Q), M[:, None] + np.log(4))); out = []
    for k in range(len(Q)):
        o = np.argsort(q[:, k]); c = np.cumsum(w[o]); out.append(q[o[np.searchsorted(c, c[-1] / 2)], k])
    return np.array(out)
