"""Per-column and per-image trust features (label-free) for raw and enhanced detections.

For one raw image and one enhancer:

1. ``F*`` (fixed finder) runs on the raw image and on the enhanced image; a permissive
   variant of F* on the raw image provides extra low-evidence candidates (potential columns
   an enhancer may have erased, or weak true columns).
2. All candidates are merged (within ``merge_px``) into one candidate set. Each candidate
   remembers which detectors found it and the raw<->enhanced shift.
3. Raw-data evidence (``evidence.raw_evidence``) is computed jointly for all candidates:
   conditional GLRT z, CRLB, local chi-square, fitted amplitude.
4. Geometric context: nearest-neighbour distance / lattice spacing, number of neighbours,
   distance to the image border.

Labels are attached *outside* this module (only for validation/test scoring).
"""

import numpy as np
from scipy.spatial import cKDTree

from .evidence import raw_evidence, variance_map
from .finder import FinderParams, find_columns, sample

COLUMN_FEATURES = [
    "log_glrt_z", "log_finder_z_raw", "in_raw", "in_enh", "in_perm", "shift_raw_enh",
    "amp_rel", "crlb", "chi_local", "nn_rel", "n_neigh", "border", "height_raw",
    "noise_global", "width", "log_enh_z", "heat_at", "heat_std",
]


def merge_sets(sets, radius):
    """Greedy merge of several point sets. Returns merged xy, membership matrix, index map."""
    pts, src, idx = [], [], []
    for s, xy in enumerate(sets):
        for i, p in enumerate(xy):
            pts.append(p)
            src.append(s)
            idx.append(i)
    if not pts:
        return np.empty((0, 2)), np.zeros((0, len(sets)), bool), np.full((0, len(sets)), -1)
    pts = np.asarray(pts)
    src = np.asarray(src)
    idx = np.asarray(idx)
    tree = cKDTree(pts)
    used = np.zeros(len(pts), bool)
    merged, member, index = [], [], []
    # priority: earlier sets first (enhanced, then raw, then permissive), so the
    # representative position comes from the highest-priority detector
    for k in np.argsort(src, kind="stable"):
        if used[k]:
            continue
        group = [j for j in tree.query_ball_point(pts[k], radius) if not used[j]]
        # at most one point per source in a group: keep the closest per source
        chosen = {}
        for j in group:
            dj = np.hypot(*(pts[j] - pts[k]))
            if src[j] not in chosen or dj < chosen[src[j]][0]:
                chosen[src[j]] = (dj, j)
        m = np.zeros(len(sets), bool)
        ix = np.full(len(sets), -1)
        for s, (_, j) in chosen.items():
            used[j] = True
            m[s] = True
            ix[s] = idx[j]
        merged.append(pts[k])
        member.append(m)
        index.append(ix)
    return np.asarray(merged), np.asarray(member), np.asarray(index)


def heatmap_peaks(heat, thr=0.3, min_dist=2.5):
    """Peaks of a direct-atom-model heatmap with sub-pixel weighted-centroid refinement."""
    from scipy.ndimage import maximum_filter

    from .finder import _disk, refine_positions

    m = (heat == maximum_filter(heat, footprint=_disk(min_dist))) & (heat > thr)
    rc = np.argwhere(m)
    if len(rc) == 0:
        return np.empty((0, 2)), np.empty(0)
    pos = refine_positions(np.maximum(heat, 0), rc, 1.5, 2)
    return pos[:, ::-1].copy(), heat[rc[:, 0], rc[:, 1]]


def column_table(raw, enhanced, params, perm_params=None, merge_px=2.0, raw_out=None, perm_out=None,
                 enh_points=None, enh_scores=None, heat=None, heat_std=None):
    """Candidate columns with trust features for one (raw, enhanced) pair.

    Returns dict(xy, features (N x F), positions per source, finder outputs, evidence).
    The representative position is the enhanced-finder position when available, else raw.
    """
    perm_params = perm_params or FinderParams(**{**params.to_dict(), "z_min": 1.0, "rel_min": 0.02})
    raw_out = raw_out or find_columns(raw, params)
    perm_out = perm_out or find_columns(raw, perm_params, spacing=raw_out["spacing"])
    if enh_points is not None:  # external detector (e.g. heatmap peaks)
        enh_out = {"xy": np.asarray(enh_points, float).reshape(-1, 2), "z": 10 * np.asarray(enh_scores, float)}
    elif enhanced is not None:
        enh_out = find_columns(enhanced, params, spacing=raw_out["spacing"])
    else:
        enh_out = raw_out
    sets = [enh_out["xy"], raw_out["xy"], perm_out["xy"]]
    xy, member, index = merge_sets(sets, merge_px)
    n = len(xy)
    var = variance_map(raw)
    ev = raw_evidence(raw, xy, var=var)
    spacing = raw_out["spacing"]
    feats = np.zeros((n, len(COLUMN_FEATURES)))
    if n:
        tree = cKDTree(xy)
        k = min(7, n)
        d, _ = tree.query(xy, k)
        d = d.reshape(n, -1)
        nn = d[:, 1] if k > 1 else np.full(n, 2 * spacing)
        n_neigh = (d[:, 1:] < 1.3 * spacing).sum(1) if k > 1 else np.zeros(n)
        h, w = raw.shape
        border = np.minimum.reduce([xy[:, 0], xy[:, 1], w - 1 - xy[:, 0], h - 1 - xy[:, 1]])
        fz_raw = np.zeros(n)
        hr = np.zeros(n)
        ez = np.zeros(n)
        for i in range(n):
            if index[i, 1] >= 0:
                fz_raw[i] = raw_out["z"][index[i, 1]]
                hr[i] = raw_out["height"][index[i, 1]]
            elif index[i, 2] >= 0:
                fz_raw[i] = perm_out["z"][index[i, 2]]
                hr[i] = perm_out["height"][index[i, 2]]
            if index[i, 0] >= 0:
                ez[i] = enh_out["z"][index[i, 0]]
        shift = np.full(n, -1.0)
        both = (index[:, 0] >= 0) & (index[:, 1] >= 0)
        if both.any():
            shift[both] = np.hypot(*(enh_out["xy"][index[both, 0]] - raw_out["xy"][index[both, 1]]).T)
        amp = ev["amp"]
        med = np.median(amp[amp > 0]) if (amp > 0).any() else 1.0
        cr = np.nan_to_num(ev["crlb"], nan=5.0, posinf=5.0)
        feats = np.column_stack([
            np.sign(ev["z"]) * np.log1p(np.abs(ev["z"])),
            np.log1p(np.maximum(fz_raw, 0)),
            member[:, 1], member[:, 0], member[:, 2], shift,
            amp / max(med, 1e-12), np.minimum(cr, 5.0), ev["chi_local"], nn / spacing,
            n_neigh, np.minimum(border, 10.0), hr,
            np.full(n, raw_out["noise_global"]), np.full(n, ev["width"]),
            np.log1p(np.maximum(ez, 0)),
            sample(heat, xy) if heat is not None else np.zeros(n),
            sample(heat_std, xy) if heat_std is not None else np.zeros(n),
        ])
    return {
        "xy": xy,
        "features": feats,
        "member": member,
        "index": index,
        "raw_out": raw_out,
        "enh_out": enh_out,
        "perm_out": perm_out,
        "evidence": ev,
        "spacing": spacing,
    }
