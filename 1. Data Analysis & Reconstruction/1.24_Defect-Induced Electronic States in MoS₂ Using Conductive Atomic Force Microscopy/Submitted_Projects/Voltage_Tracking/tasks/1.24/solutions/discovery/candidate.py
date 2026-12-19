"""Automatic repeat-supported spot discovery in native array coordinates.

Input contains adjacent scan pairs at successive settings. A valid entry
means local geometric support, without a claim about physical identity.
Both members of a pair are withheld if one lacks support. No interpolation.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def _peaks(frame):
    """Signed, locally background-corrected maxima and robust strengths."""
    # Estimate additive scan-line offsets without fitting the sparse features.
    u = np.asarray(frame, dtype=np.float32)
    if not np.isfinite(u).all() or u.max() == u.min():
        return np.empty((0, 3))
    u = u - np.median(u, axis=0)
    u -= np.median(u, axis=1)[:, None]
    smooth = gaussian_filter(u, 2.7)
    fine = gaussian_filter(u, 1)
    z = smooth - gaussian_filter(u, 11)
    z -= np.median(z)
    a = abs(z)
    scale = max(1.4826 * np.median(a), .002 * a.max())
    if not scale:
        return np.empty((0, 3))
    peaks = np.argwhere((a == maximum_filter(a, 11)) & (a > 3.2 * scale))
    peaks = peaks[((peaks >= 12) & (peaks < 244)).all(axis=1)]
    grid = np.mgrid[-7:8, -7:8]
    disk = (grid**2).sum(axis=0) <= 49
    angles = np.arange(16) * np.pi / 8
    unit = np.array([np.sin(angles), np.cos(angles)])
    near, far = [np.rint(unit * r).astype(int) for r in (4, 12)]
    out = []
    for y, x in peaks:
        # A compact lobe has a broad core but falls away in most directions.
        # This screens hot pixels, long ridges and filter sidelobes.
        val = z[y, x]
        core = z[y+near[0], x+near[1]] / val
        rim = z[y+far[0], x+far[1]] / val
        background = np.median(smooth[y+far[0], x+far[1]])
        if (smooth[y, x] - background) / val < .60:
            continue
        if np.median(core) < .33 or (rim > .55).sum() > 4 or (core < .2).sum() > 3:
            continue
        if (fine[y, x]-background) / val > 3.6:
            continue
        patch = z[y-7:y+8, x-7:x+8] / val
        weights = np.maximum(patch - .45, 0) * disk
        dy, dx = (grid * weights).sum(axis=(1, 2)) / weights.sum()
        out.append((y + dy, x + dx, val / scale))
    return np.asarray(out, float).reshape(-1, 3)


def _mutual(a, b, limit):
    if not len(a) or not len(b):
        return np.empty(0, int), np.empty(0, int)
    d = cdist(a, b)
    j = d.argmin(axis=1)
    i = np.arange(len(a))
    keep = (d[i, j] <= limit) & (d.argmin(axis=0)[j] == i)
    return i[keep], j[keep]


def _pairs(trace):
    """Keep matching polarity and position, without fitting amplitude agreement."""
    out = []
    for t in range(len(trace)//2):
        a, b = map(_peaks, trace[2*t:2*t+2])
        i, j = _mutual(a[:, :2], b[:, :2], 6)
        for u, v in zip(a[i], b[j]):
            if u[2]*v[2] > 0:
                out.append([t, *u[:2], *v[:2], min(abs(u[2]), abs(v[2]))])
    return np.asarray(out, float).reshape(-1, 6)


def _drift(t, p, strength, n):
    # Solve a robust translation graph. Each edge compares pairs of repeats
    # at different settings. The origin is arbitrary, fixed by a ridge term.
    groups = [p[(t == i) & (strength >= 4)] for i in range(n)]
    edges = []
    for i, a in enumerate(groups):
        for j in range(i+1, min(i+9, n)):
            gap = j-i
            b = groups[j]
            u, v = _mutual(a, b, 24)
            delta = b[v] - a[u]
            near = np.linalg.norm(delta, axis=1) <= min(5+1.5*gap, 14)
            if len(delta) >= 2:
                # A large step requires corroboration from another site.
                near |= (cdist(delta, delta) <= 3).sum(1) >= 2
            edges.extend((i, j, diff) for diff in delta[near])
    if not edges:
        return np.zeros((n, 2))
    i, j, d = map(np.array, zip(*edges))
    eye = np.eye(n)
    smooth = np.diff(eye, axis=0)
    reg = .16 * smooth.T @ smooth + .001 * eye
    shift = np.zeros((n, 2))
    for _ in range(5):
        e = shift[j] - shift[i] - d
        w = 1 / ((j-i) * (1 + (e*e).sum(1)/12))
        mat, rhs = reg.copy(), np.zeros_like(shift)
        for u, v, s in ((i, j, -1), (j, i, 1)):
            np.add.at(mat, (u, u), w)
            np.add.at(mat, (u, v), -w)
            np.add.at(rhs, u, s*w[:, None]*d)
        shift = np.linalg.solve(mat, rhs)
    return shift


def discover(trace):
    """Return (yx, valid) indexed by scan and inferred site. Gaps are NaN."""
    trace = np.asarray(trace)
    if trace.ndim != 3 or trace.shape[1:] != (256, 256) or len(trace) % 2:
        raise ValueError('expected (2*B,256,256) with adjacent repeats')
    n = len(trace)//2
    pairs = _pairs(trace)
    t = pairs[:, 0].astype(int)
    coords = pairs[:, 1:5].reshape(-1, 2, 2)
    strength = pairs[:, 5]
    p = coords.mean(axis=1)
    drift = _drift(t, p, strength, n)
    aligned = p - drift[t]
    # Two abrupt, opposing moves can mean temporary replacement. With no
    # stable background landmark, withhold the intermediate observations.
    steps = np.diff(drift, axis=0)
    jumps = np.flatnonzero(np.linalg.norm(steps, axis=1) > 8)
    ambiguous = np.zeros(n, bool)
    for i, j in zip(jumps, jumps[1:]):
        if j-i <= n/2 and np.linalg.norm(steps[i]+steps[j]) < .6*np.linalg.norm(steps[i]):
            ambiguous[i+1:j+1] = True
    strength = np.where(ambiguous[t], 0, strength)
    strong = np.flatnonzero(strength >= 5)
    need = min(n, max(2, int(np.ceil(.18*n))))
    centers = []
    if len(strong):
        tree = cKDTree(aligned[strong])
        for group in tree.query_ball_tree(tree, 6):
            idx = strong[group]
            support = len(np.unique(t[idx]))
            if support >= need:
                center = np.median(aligned[idx], axis=0)
                spread = np.linalg.norm(aligned[idx]-center, axis=1).mean()
                centers.append((support, -spread, center, set(t[idx])))
    seeds = []
    for _, _, center, times in sorted(centers, key=lambda a:a[:2], reverse=True):
        # Nearby alternatives need comparable support to qualify separately.
        for c, prev in seeds:
            distance = np.linalg.norm(center-c)
            if distance < 14 or (distance < 28 and len(times & prev) < .6*len(prev)):
                break
        else:
            seeds.append((center, times))
    result = []
    for center, _ in seeds:
        r = np.linalg.norm(aligned - center, axis=1)
        col = np.full((2*n, 2), np.nan)
        for i in np.unique(t[r < 7]):
            hits = np.where((t == i) & (r < 7))[0]
            if ambiguous[i] or len(hits) != 1:
                continue
            j = hits[0]
            if strength[j] < 4 and r[j] > 4:
                continue
            col[2*i:2*i+2] = coords[j]
        if np.isfinite(col[:, 0]).sum() >= 2*need:
            result.append(col)
    yx = np.stack(result, axis=1) if result else np.empty((2*n, 0, 2))
    return yx, np.isfinite(yx).all(axis=2)


def predict(trace):
    """Return float (2*B,K,2) positions and bool (2*B,K) observations."""
    return discover(trace)
