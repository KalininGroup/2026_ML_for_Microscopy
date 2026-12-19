"""Image-only warning ranks. Coordinates use (x, y) in pixels."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from atoms_challenge.baseline import predict
from atoms_challenge.metrics import match_coordinates

FREEZE = Path(__file__).resolve().parents[1] / "freeze.json"

def pair_views(raw, gaussian):
    # Disconnected one-edge components have forced assignments. Solve the remaining
    # subproblem with the organizer's cardinality-first matcher and original order.
    edges = cKDTree(raw).query_ball_tree(cKDTree(gaussian), 2.)
    i, j = np.asarray([(i, j) for i, js in enumerate(edges) for j in js],
                      dtype=int).reshape(-1, 2).T
    isolated = (np.bincount(i)[i] == 1) & (np.bincount(j)[j] == 1)
    fixed = np.column_stack((i[isolated], j[isolated]))
    ri, gj = np.unique(i[~isolated]), np.unique(j[~isolated])
    pairs, _ = match_coordinates(raw[ri], gaussian[gj], 2.)
    joined = np.vstack((fixed, np.column_stack((ri[pairs[:, 0]], gj[pairs[:, 1]]))))
    return joined[np.argsort(joined[:, 0])]

def support(image, xy):
    """Core mean minus annulus median, in local robust noise units, clipped at image edges."""
    image = np.asarray(image, float)
    residual = image - gaussian_filter(image, 1)
    noise = np.median(np.abs(residual - np.median(residual))) / .67448975
    floor = max(.25 * noise, np.ptp(image) * 1e-8, np.finfo(float).tiny)
    offsets = np.arange(-5, 6)
    dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
    dx, dy = dx.ravel(), dy.ravel()
    chunks = []
    for points in np.array_split(xy, max(1, int(np.ceil(len(xy) / 512)))):
        x, y = points.T
        ix = np.rint(x).astype(int)[:, None] + dx
        iy = np.rint(y).astype(int)[:, None] + dy
        valid = (ix >= 0) & (ix < image.shape[1]) & (iy >= 0) & (iy < image.shape[0])
        radius2 = (ix - x[:, None])**2 + (iy - y[:, None])**2
        ring = valid & (radius2 >= 9) & (radius2 <= 25)
        iy = np.clip(iy, 0, image.shape[0]-1)
        ix = np.clip(ix, 0, image.shape[1]-1)
        core = valid & (radius2 <= 1.5**2)
        pixels = image[iy, ix]
        bg = np.nanmedian(np.where(ring, pixels, np.nan), axis=1)
        local = np.where(ring, residual[iy, ix], np.nan)
        scale = np.nanmedian(np.abs(local - np.nanmedian(local, axis=1)[:, None]), axis=1) / .67448975
        center = np.sum(pixels * core, axis=1) / np.maximum(core.sum(axis=1), 1)
        chunks.append((center - np.nan_to_num(bg, nan=np.median(image))) /
                      np.maximum(np.nan_to_num(scale, nan=noise), floor))
    return np.concatenate(chunks)

def candidates(image, raw, gaussian):
    pairs = pair_views(raw, gaussian)
    raw_for_g = np.full(len(gaussian), -1, int)
    raw_for_g[pairs[:, 1]] = pairs[:, 0]
    lost = np.setdiff1d(np.arange(len(raw)), pairs[:, 0])
    xy = np.vstack((gaussian, raw[lost]))
    ri = np.r_[raw_for_g, lost]
    gi = np.r_[np.arange(len(gaussian)), np.full(len(lost), -1, int)]
    kind = np.full(len(xy), "stable", dtype="U10")
    kind[ri < 0] = "gained"
    kind[gi < 0] = "raw_only"
    dist = np.linalg.norm(raw[pairs[:, 0]] - gaussian[pairs[:, 1]], axis=1)
    kind[pairs[dist >= 1., 1]] = "moved"
    legacy = kind != "stable"
    z = support(image, xy)
    pct = (rankdata(z, method="average") - .5) / max(1, len(z))
    risk = np.where(gi < 0, pct, 1 - pct)
    # A fixed spatial suppression pass, shared by every method and budget.
    # Prioritize the old warnings to preserve their locations when possible.
    order = np.lexsort((np.arange(len(xy)), xy[:, 0], xy[:, 1], ~legacy))
    blocked = np.zeros(len(xy), bool)
    eligible = np.zeros(len(xy), bool)
    near = cKDTree(xy).query_ball_tree(cKDTree(xy), 2.)
    for i in order:
        if not blocked[i]:
            eligible[i] = True
            blocked[near[i]] = True
    return dict(xy=xy, raw_id=ri, gaussian_id=gi, kind=kind, legacy=legacy,
                support=z, risk=risk, eligible=eligible,
                agreement=2 * len(pairs) / max(1, len(raw)+len(gaussian)))

def ranking(c, method, weight=0.):
    if method == "frozen":
        score = c["legacy"].astype(float)
    elif method == "support":
        score = c["risk"]
    elif method == "combined":
        score = c["risk"] + weight * c["legacy"]
    else:
        raise ValueError(method)
    xy = c["xy"]
    order = np.lexsort((np.arange(len(xy)), xy[:, 0], xy[:, 1], -score))
    return score, order[c["eligible"][order]]

def warn(image, weight=None):
    """Return all candidate features, scores, ranks and the matched-budget alert indices."""
    if weight is None:
        weight = json.loads(FREEZE.read_text())["weight"]
    raw = predict(image, 0, 4, .25)
    gaussian = predict(image, 1, 4, .25)
    c = candidates(image, raw["xy"], gaussian["xy"])
    budget = int((c["legacy"] & c["eligible"]).sum())
    for method in ("frozen", "support", "combined"):
        score, order = ranking(c, method, weight)
        c[method] = dict(score=score, order=order, alerts=order[:budget])
    return c
