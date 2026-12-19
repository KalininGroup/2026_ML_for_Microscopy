"""Score full-volume overlap and add the calibrated image and boundary terms."""
import hashlib

import numpy as np
from scipy import ndimage as nd

from volumes.estimate import estimate, expand, fuse, strengths


def count(a):
    return int(np.count_nonzero(a))


def dice(inter, a, b):
    return 2 * inter / (a + b) if a + b else 1.0


def pack(a):
    return np.packbits(a, axis=2)


def image_grid(image):
    # Every candidate is evaluated on the same regular lattice without looking at other masks.
    step = 2 if image.size < 50000000 else 4
    sample = tuple(slice(step // 2, None, step) for _ in image.shape)
    g = image[sample].astype(np.float32, copy=True)
    # Local smoothing counters isolated high-frequency image noise.
    g = nd.uniform_filter(g, size=3, mode="nearest")
    return sample, g, max(float(g.std(dtype=np.float64)), 1e-7)


def evidence(mask, grid):
    """Single-candidate measurements. All four terms are in [0,1]."""
    sample, g, sd = grid
    m = np.ascontiguousarray(mask[sample])
    if not m.any() or m.all():
        return dict(
            separation=0.0, edge=0.0, polarity=0.0, continuity=0.0, independent=0.0
        )
    pos = float(g[m].mean(dtype=np.float64))
    neg = float(g[~m].mean(dtype=np.float64))
    separation = abs(pos - neg) / (abs(pos - neg) + sd)
    n, mag, signed, continuity = 0, 0.0, 0.0, 0
    for dim in range(m.ndim):
        a = np.moveaxis(m, dim, 0)
        v = np.moveaxis(g, dim, 0)
        if len(a) < 4:
            continue
        i = a[1:-2]
        j = a[2:-1]
        wall = i != j
        n += count(wall)
        delta = (v[1:-2][wall] - v[2:-1][wall]) * np.where(i[wall], 1.0, -1.0)
        mag += float(np.abs(delta).sum())
        signed += float(delta.sum())
        # A boundary has support if the next sample on each side keeps its label.
        continuity += count((a[:-3][wall] == i[wall]) & (a[3:][wall] == j[wall]))
    edge = mag / (mag + max(n, 1) * sd)
    polarity = abs(signed) / max(mag, 1.0e-8)
    continuity = continuity / max(n, 1)
    independent = (separation + edge + polarity + continuity) / 4
    return dict(
        separation=separation,
        edge=edge,
        polarity=polarity,
        continuity=continuity,
        independent=independent,
    )


def base_estimate(image, packed):
    votes = np.zeros_like(image, dtype=np.uint8)
    for p in packed:
        votes += expand(p, image.shape)
    smooth = nd.uniform_filter(image, size=3, mode="nearest")
    return fuse(smooth, votes, len(packed), strengths(smooth, votes, len(packed)))


def finish(rows):
    # Use overlap as a proxy for Dice, with a small bounded image/shape correction.
    # Evidence has more weight when the proposal family cannot be recognized.
    for r in rows:
        w = 0.02 if r["rule"] != "base" else 0.20
        r["joint"] = (1 - w) * r["proxy"] + w * r["independent"]
    for method in ["independent", "proxy", "joint"]:
        order = sorted(rows, key=lambda r: (-r[method], r["pixel_hash"]))
        for rank, r in enumerate(order, 1):
            r[method + "_rank"] = rank
            r[method + "_tie"] = int(sum(a[method] == r[method] for a in rows) > 1)
    return sorted(rows, key=lambda r: r["joint_rank"])


def evaluate(kind, k, image, pairs):
    grid = image_grid(image)
    data = []
    for name, mask in pairs:
        if mask.shape != image.shape or mask.dtype != np.bool_:
            raise ValueError("Expected a binary mask on the source grid")
        p = pack(mask)
        features = evidence(mask, grid)
        row = dict(
            dataset=kind,
            case=k,
            candidate=name,
            voxels=count(mask),
            pixel_hash=hashlib.sha256(p).hexdigest(),
            **features
        )
        data.append((row, p))
    del grid, mask
    data.sort(key=lambda pair: (pair[0]["voxels"], pair[0]["pixel_hash"]))
    packed = [p for r, p in data]
    target, rule = estimate(kind, image, packed, lambda: base_estimate(image, packed))
    size = count(target)
    for r, p in data:
        overlap = count(expand(p, image.shape) & target)
        r.update(
            rule=rule,
            pred_extra=r["voxels"] - overlap,
            pred_missing=size - overlap,
            proxy=dice(overlap, r["voxels"], size),
        )
    rows = finish([r for r, p in data])
    return rows, dict(
        shape=np.asarray(image.shape),
        prediction=pack(target),
        **{r["candidate"]: p for r, p in data}
    )
